"""PyTorch side of the joint training (never import XGBoost here): the three networks, their own losses, and the
differentiable stand-ins for the steps that block the training signal (joint_training/README.md):

    satellite CNN       satellite/train.py StormNet; readings decoded exactly as in tracking, at fixed crop windows
    boundary U-Net      boundary/train.py UNet; soft wind-area features around the satellite network's centre
    county U-Net        cnn/train_pretext.py UNet; land shares from class probabilities, "near" by max-pooling
    storm-forecast      small network, same inputs and targets as satellite/forecast.py's trees
    path geometry       the outage model's five track inputs, as outage_pipeline._nearest_on_track, in torch
    own wind chances    sigmoid((radius - distance) / 10 km) instead of inside / outside
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
KM = 111.19
NM_KM = 1.852


def _load(alias, path, common=None):
    """Import a file under a unique name; `common` is the folder whose common.py it imports."""
    saved = sys.modules.get("common")
    if common is not None:
        spec = importlib.util.spec_from_file_location(f"{alias}_common", ROOT / common / "common.py")
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        sys.modules["common"] = sys.modules[f"{alias}_common"] = cm
    spec = importlib.util.spec_from_file_location(alias, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[alias] = m
    spec.loader.exec_module(m)
    if saved is not None:
        sys.modules["common"] = saved
    elif common is not None:
        sys.modules.pop("common", None)
    return m


ST = _load("sat_train", "satellite/train.py", "satellite")          # StormNet, norm, targets, loss_fn, window, SHIFT ...
SC = sys.modules["sat_train_common"]                                 # samples(), crop_path(), RADII, STEP
BT = _load("bnd_train", "boundary/train.py", "boundary")             # UNet, focal_loss, dice_loss, norm, HEADS
BC = sys.modules["bnd_train_common"]                                 # FRAMES, OUT, grid()
CT = _load("cty_train", "cnn/train_pretext.py")                      # UNet, normalise, LUT, losses
RADII = SC.RADII
STEP = SC.STEP


def frozen_bn(net):
    """Eval mode everywhere (BatchNorm keeps its statistics, dropout off); weights still train."""
    net.eval()
    return net


# ------------------------------------------------------------------ loading the three networks

def load_sat(base):
    """base "2000_2015" -> homemade/data/model_2000_2015.pt, "2000_2017" -> data/satellite/model.pt"""
    f = ROOT / ("homemade/data/model_2000_2015.pt" if base == "2000_2015" else "data/satellite/model.pt")
    ck = torch.load(f, map_location="cpu")
    net = ST.StormNet(cin=2)
    net.load_state_dict(ck["state"])
    return net


def load_boundary(fold):
    ck = torch.load(ROOT / f"data/processed/boundary/model_v4_fold{fold}.pt", map_location="cpu")
    assert not ck["static"]
    net = BT.UNet(in_ch=6, width=ck["width"])
    net.load_state_dict(ck["state"])
    return net, ck["test_storms"]


def load_county():
    ck = torch.load(ROOT / "data/processed/cnn/pretext/best.pt", map_location="cpu")
    net = CT.UNet(**ck["config"])
    net.load_state_dict(ck["model"])
    return net


# ------------------------------------------------------------------ satellite readings (differentiable decode)

def sat_decode(out, lat_c, lon_c):
    """satellite/train.py decode() in torch: [n,16] -> lat, lon, vmax, mslp [n], radii [n,12] (nm)."""
    lat = lat_c - out[:, 0] * ST.SHIFT * STEP
    lon = lon_c + out[:, 1] * ST.SHIFT * STEP
    vmax = out[:, 2] * ST.V_SCALE
    mslp = ST.P_REF - out[:, 3] * ST.P_SCALE
    radii = (out[:, 4:16].clamp(min=0) * ST.R_SCALE) ** 2
    return lat, lon, vmax, mslp, radii


def sat_read(net, xb, lat_c, lon_c):
    """xb uint8 [n,2,192,192] windows, centres [n] (tensors on DEV) -> readings."""
    out = net(ST.norm(xb), (lat_c / 30.0).float())
    return sat_decode(out, lat_c, lon_c)


# ------------------------------------------------------------------ boundary U-Net: soft features around a centre

BW = 320                                         # window (pixels) cut around the centre; covers the 900 km reach
NEAR_KM, REACH_KM = 150.0, 900.0
WINDS, QUADS = (34, 50, 64), ("ne", "se", "sw", "nw")
U_COLS = ["u_shield"] + [f"u_{a}{w}" for w in WINDS for a in ("a", "p")] + [f"u_r{w}_{q}" for w in WINDS for q in QUADS]


def bnd_window(i0, j0, H, W):
    """Top-left corner of a BW x BW window centred on pixel (i0, j0), kept inside the frame."""
    return int(np.clip(i0 - BW // 2, 0, H - BW)), int(np.clip(j0 - BW // 2, 0, W - BW))


def soft_unet_features(prob, glat, glon, lat, lon):
    """prob [n,4,h,w] (shield, wind34, wind50, wind64 probabilities), glat [n,h], glon [n,w] the window's grid,
    lat/lon [n] centres (tensors) -> [n,19] in U_COLS order. Soft versions of satellite/unet_features.measure():
    areas = probability-weighted area within the reach, reach per quadrant = soft maximum of distance x probability."""
    y = (glat[:, :, None] - lat[:, None, None]) * KM
    x = (glon[:, None, :] - lon[:, None, None]) * KM * torch.cos(torch.deg2rad(lat))[:, None, None]
    dist = torch.sqrt(x ** 2 + y ** 2 + 1e-6)
    brg = torch.rad2deg(torch.atan2(x, y)) % 360
    cell = (STEP * KM) ** 2 * torch.cos(torch.deg2rad(glat))[:, :, None]
    reach = torch.sigmoid((REACH_KM - dist) / 20.0)
    near = torch.sigmoid((NEAR_KM - dist) / 10.0)
    cols = []
    a = (prob[:, 0] * reach * cell).sum((1, 2)) / 1e3
    cols.append(a)
    for j, w in enumerate(WINDS):
        p = prob[:, 1 + j]
        cols.append((p * reach * cell).sum((1, 2)) / 1e3)
        cols.append((p * near).flatten(1).amax(1))
    for j, w in enumerate(WINDS):
        p = torch.sigmoid((prob[:, 1 + j] - 0.5) / 0.05) * reach
        for k in range(4):
            m = ((brg >= 90 * k) & (brg < 90 * (k + 1))).float()
            v = dist * p * m / NM_KM
            cols.append(v.flatten(1).amax(1))
    return torch.stack(cols, 1)                       # U_COLS order


# ------------------------------------------------------------------ county U-Net: soft land measures

TREE, BUILT, WATER, CROP, MANGROVE = 0, 4, 7, 3, 9
NEAR_PX, TALL_M = 3, 10
LAND9 = ["tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall", "trees_near_built",
         "water_frac", "crop_frac"]


def soft_land(logits, chm, valid):
    """logits [b,11,H,W], chm [b,H,W] (height / 10), valid [b,H,W] float -> [b,9] (LAND9 order).
    cnn/land_features.tile_measures() with probabilities in place of the argmax classes."""
    P = torch.softmax(logits, 1)
    h = (chm * 10).clamp(min=0)
    tree = (P[:, TREE] + P[:, MANGROVE]) * valid
    tall = tree * torch.sigmoid(h - TALL_M)
    built = P[:, BUILT] * valid
    near = lambda m: F.max_pool2d(m[:, None], 2 * NEAR_PX + 1, 1, NEAR_PX)[:, 0]
    n = valid.sum((1, 2)).clamp(min=1)
    nb = built.sum((1, 2))
    st = tree.sum((1, 2))
    return torch.stack([st / n, (h * tree).sum((1, 2)) / st.clamp(min=1), tall.sum((1, 2)) / n, nb / n,
                        (built * near(tree)).sum((1, 2)) / nb.clamp(min=1), (built * near(tall)).sum((1, 2)) / nb.clamp(min=1),
                        (tree * near(built)).sum((1, 2)) / n, (P[:, WATER] * valid).sum((1, 2)) / n,
                        (P[:, CROP] * valid).sum((1, 2)) / n], 1)


def county_loss(logits, chm, lc, chm_lab):
    """cnn/train_pretext.py loss (L5): cross-entropy on land cover + smooth L1 on height / 10."""
    l_lc = F.cross_entropy(logits, lc, ignore_index=CT.IGNORE)
    ok = ~torch.isnan(chm_lab)
    l_chm = F.smooth_l1_loss(chm[ok], chm_lab[ok] / 10.0) if ok.any() else chm.sum() * 0
    return l_lc + l_chm


# ------------------------------------------------------------------ storm-forecast stand-in

class Forecast(nn.Module):
    """Same inputs as the trees (weather models, our reading and its recent change, U-Net areas, day of year, the
    first-guess position) plus the lead; same targets: km correction to the first guess (north, east), peak wind
    (as change from our reading), 12 radii. Outputs scaled: km / 100, kt / 20, nm / 100."""

    def __init__(self, n_in, hid=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_in, hid), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hid, hid), nn.ReLU(),
                               nn.Linear(hid, 15))

    def forward(self, x):
        return self.f(x)


def head_mlp(n_in, hid=128, drop=0.1):
    """Anthony's neural outage model (followup/unified_nn.py mlp): 2 layers of 128, ReLU, dropout 0.1."""
    return nn.Sequential(nn.Linear(n_in, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.ReLU(),
                         nn.Dropout(drop), nn.Linear(hid, 1))


# ------------------------------------------------------------------ path geometry (outage_pipeline._nearest_on_track)

def geometry(lat, lon, vmax, th, clat, clon):
    """lat/lon/vmax [B,M] paths (B simulated paths, M fixes), th [M] hours, county clat/clon [C] (tensors).
    -> dist [B,C] km, signed [B,C] km (+ right of motion), speed [B,C] km/h, vmax_near [B,C], track_vmax [B].
    Distances on a local flat map around each county (the pipeline uses the Albers grid; differences < 1-2%)."""
    keep = (vmax.detach() >= 34)
    few = keep.sum(1, keepdim=True) < 2
    keep = keep | few
    x = (lon[:, None, :] - clon[None, :, None]) * KM * torch.cos(torch.deg2rad(clat))[None, :, None]   # [B,C,M]
    y = (lat[:, None, :] - clat[None, :, None]) * KM
    ax, ay, bx, by = x[..., :-1], y[..., :-1], x[..., 1:], y[..., 1:]
    abx, aby = bx - ax, by - ay
    L2 = abx ** 2 + aby ** 2
    t = ((-ax) * abx + (-ay) * aby) / L2.clamp(min=1e-6)
    t = t.clamp(0, 1)
    px, py = ax + t * abx, ay + t * aby
    d_seg = torch.sqrt(px ** 2 + py ** 2 + 1e-6)
    seg_ok = (keep[:, :-1] & keep[:, 1:])[:, None, :]
    d_pt = torch.sqrt(x ** 2 + y ** 2 + 1e-6)
    left = torch.cat([torch.zeros_like(keep[:, :1]), keep[:, :-1]], 1)
    right = torch.cat([keep[:, 1:], torch.zeros_like(keep[:, :1])], 1)
    iso = (keep & ~left & ~right)[:, None, :]
    big = torch.full_like(d_seg, 1e9)
    ds = torch.where(seg_ok.expand_as(d_seg), d_seg, big)
    dp = torch.where(iso.expand_as(d_pt), d_pt, torch.full_like(d_pt, 1e9))
    d_all = torch.cat([ds, dp], 2)                                    # [B,C,(M-1)+M]
    j = d_all.argmin(2)
    dist = d_all.gather(2, j[..., None])[..., 0]
    M = lat.shape[1]
    is_seg = j < (M - 1)
    i0 = torch.where(is_seg, j, j - (M - 1))
    i1 = torch.where(is_seg, j + 1, j - (M - 1))
    tj = torch.where(is_seg, t.gather(2, i0.clamp(max=M - 2)[..., None])[..., 0], torch.zeros_like(dist))
    v0 = torch.gather(vmax[:, None, :].expand(-1, x.shape[1], -1), 2, i0[..., None])[..., 0]
    v1 = torch.gather(vmax[:, None, :].expand(-1, x.shape[1], -1), 2, i1[..., None])[..., 0]
    vnear = v0 + tj * (v1 - v0)
    sx = torch.gather(abx, 2, i0.clamp(max=M - 2)[..., None])[..., 0]
    sy = torch.gather(aby, 2, i0.clamp(max=M - 2)[..., None])[..., 0]
    rx = -torch.gather(ax, 2, i0.clamp(max=M - 2)[..., None])[..., 0]
    ry = -torch.gather(ay, 2, i0.clamp(max=M - 2)[..., None])[..., 0]
    cross = sx * ry - sy * rx
    side = torch.where(cross < 0, 1.0, -1.0).to(dist.dtype).detach()
    dt = (th[1:] - th[:-1])
    seglen = torch.sqrt(L2 + 1e-6)
    spd_all = seglen / dt.clamp(min=1e-6)[None, None, :]
    speed = torch.where(is_seg, torch.gather(spd_all, 2, i0.clamp(max=M - 2)[..., None])[..., 0], torch.full_like(dist, float("nan")))
    tv = torch.where(keep, vmax, torch.full_like(vmax, -1e9)).amax(1)
    return dist, side * dist, speed, vnear, tv


def soft_chances(lat, lon, radii, clat, clon, tau=10.0):
    """lat/lon [B,K] forecast points (leads), radii [K,3,4] km (34/50/64 kt, NE SE SW NW), counties [C]
    -> [3,C]: share of the B paths on which the county falls inside the radius at some lead (soft)."""
    y = (clat[None, :, None] - lat[:, None, :]) * KM                                    # [B,C,K]
    x = (clon[None, :, None] - lon[:, None, :]) * KM * torch.cos(torch.deg2rad(lat))[:, None, :]
    dist = torch.sqrt(x ** 2 + y ** 2 + 1e-6)
    quad = torch.where(y >= 0, torch.where(x >= 0, 0, 3), torch.where(x >= 0, 1, 2)).detach()   # [B,C,K]
    out = []
    for j in range(3):
        r = radii[:, j, :]                                                              # [K,4]
        rq = torch.gather(r.T[None, None].expand(dist.shape[0], dist.shape[1], 4, -1), 2, quad[:, :, None, :])[:, :, 0, :]
        inside = torch.sigmoid((rq - dist) / tau) * (rq > 0).float()
        miss = torch.prod(1 - inside, 2)                                                # never inside at any lead
        out.append((1 - miss).mean(0))
    return torch.stack(out)
