"""Joint training of the three networks with the outage model (joint_training/README.md). PyTorch only.

One run = one configuration x one lead x one storm group (joint_training/groups.csv). The group's storms are never
used in the run; their network outputs come from it afterwards (leave-group-out), as the README's leakage rule asks.

    configs   control  no training: the group's starting networks, outputs exported for the reference refit
              county   county U-Net + neural outage model                       (README order 1)
              sat      satellite CNN + storm-forecast stand-in + outage model   (README order 2, without the county U-Net)
              satbnd   ... + boundary U-Net                                     (README order 3, without the county U-Net)
              all      all three networks + stand-in + outage model             (README order 3, complete)

Loss = outage loss + l1*L1 (satellite CNN's own loss) + l2*L2 (boundary U-Net's) + l3*L3 (track: stand-in vs HURDAT2)
       + l5*L5 (county U-Net's); each l fixed before training so its term starts equal to the outage term.
Every network starts from its trained weights, BatchNorm statistics stay fixed, and it is fine-tuned for ITERS steps.

    .venv/bin/python joint_training/joint.py CONFIG GROUP [--lead 12] [--iters 1200]
        -> joint_training/data/runs/<config>_L<lead>_g<group>/  weights, outputs for the refit, log.json
Inputs from the reference pipeline of the same group (pipeline side, refit.py control): runs/control_L<lead>_g<group>/.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nets as N  # noqa: E402
from groups import load as load_groups  # noqa: E402

HERE, ROOT, DEV = N.HERE, N.ROOT, N.DEV
RUNS = HERE / "data/runs"
EPS = 1e-3
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
GEO = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax"]
STORM2 = GEO + ["o_vmax_now", "o_mslp_now", "o_p34", "o_p50", "o_p64", "o_spread_km"]
LAND = ["land_u_" + c for c in N.LAND9]
GLOBAL = ("AVNO", "AEMN", "CMC", "EGRR", "UEMN", "EMX", "NVGM")
LEADS = (6, 12, 18, 24, 36, 48, 60, 72)
RADII = N.RADII
SFEAT = ["s_lat", "s_lon", "s_vmax", "s_mslp"] + ["s_" + r for r in RADII] + ["s_dn6", "s_de6", "s_dv6", "s_dn12", "s_de12", "s_dv12"]
GFEAT = [f"{m}_{k}" for m in GLOBAL for k in ("lat0", "lon0", "lat1", "lon1", "dn", "de", "v0", "v1")] + [f"AVNO_{r}" for r in RADII]
FEAT = ["doy"] + GFEAT + SFEAT + N.U_COLS
CONFIGS = {"control": set(), "county": {"county"}, "sat": {"sat"}, "satbnd": {"sat", "bnd"}, "all": {"county", "sat", "bnd"}}
H3 = pd.Timedelta(hours=3)
# fixed in advance, not tuned
LR_NET, LR_TOP, WD, CLIP = 3e-5, 3e-4, 1e-4, 1.0
STORMS_PER_STEP, TILES_PER_STEP, L1_BATCH, L3_BATCH = 2, 8, 32, 512     # 8 tiles: GPU memory of an 8 GB laptop
fwd = lambda y: np.log((y + EPS) / (1 - y + EPS))
torch.set_num_threads(4)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def t(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEV)


# ================================================================== data shared by every run

class Sat:
    """Satellite samples and pictures: the crop of any sample on demand (uint8 [2,256,256])."""

    def __init__(self):
        self.s = N.SC.samples()
        self.k = {(a, b): i for i, (a, b) in enumerate(zip(self.s.storm_id, self.s.time))}
        self._c = {}

    def crop(self, k):
        if k not in self._c:
            z = np.load(N.SC.crop_path(self.s.storm_id.iat[k], self.s.time.iat[k]))
            self._c[k] = np.stack([z["ir"], z["wv"]])
        return self._c[k]

    def window(self, k, di, dj):
        P = N.ST.PAD
        return self.crop(k)[:, P + di:P + di + N.ST.SIZE, P + dj:P + dj + N.ST.SIZE]

    def px(self, k, lat, lon):
        return N.ST.px(self.s, k, lat, lon)[:2]


class Frames:
    """Boundary frames (2 bands) and labels on demand; the frame grid."""

    def __init__(self):
        self.lat, self.lon, _ = N.BC.grid()
        self._f = {}

    def has(self, tm):
        return all((N.BC.FRAMES / f"{(tm - j * H3):%Y%m%d%H}.npz").exists() for j in range(3))

    def frame(self, tm):
        if tm not in self._f:
            z = np.load(N.BC.FRAMES / f"{tm:%Y%m%d%H}.npz")
            self._f[tm] = np.stack([z["ir"], z["wv"]])
            if len(self._f) > 64:
                self._f.pop(next(iter(self._f)))
        return self._f[tm]

    def stack(self, tm, i0, j0, size=N.BW):
        return np.concatenate([self.frame(tm - j * H3)[:, i0:i0 + size, j0:j0 + size] for j in range(3)], 0)

    def ij(self, lat, lon):
        return int(np.rint((self.lat[0] - lat) / N.STEP)), int(np.rint((lon - self.lon[0]) / N.STEP))

    def corner(self, lat, lon, size=N.BW):
        i, j = self.ij(lat, lon)
        H, W = len(self.lat), len(self.lon)
        return int(np.clip(i - size // 2, 0, H - size)), int(np.clip(j - size // 2, 0, W - size))


class Tiles:
    """County tiles (Sentinel-2) and their labels on demand."""

    def __init__(self):
        self.idx = pd.read_parquet(ROOT / "data/processed/cnn/tiles/index.parquet").sort_values(["fips", "k"]).reset_index(drop=True)
        self.lab = np.array([(ROOT / f"data/processed/cnn/labels/{f}_{k}.npz").exists() for f, k in zip(self.idx.fips, self.idx.k)])
        self.val = np.array([zlib.crc32(f.encode()) % 100 < 15 for f in self.idx.fips])        # train_pretext.py split

    def load(self, ii, labels=False):
        xs, valid, lcs, chms = [], [], [], []
        for i in ii:
            f, k = self.idx.fips.iat[i], self.idx.k.iat[i]
            z = np.load(ROOT / f"data/processed/cnn/tiles/{f}_{k}.npz")
            xs.append(z["x"].astype(np.float32))
            valid.append(~np.isin(z["scl"], [0, 1, 3, 8, 9, 10]))
            if labels:
                with np.load(ROOT / f"data/processed/cnn/labels/{f}_{k}.npz") as lab:
                    lcs.append(N.CT.LUT[lab["lc"]].astype(np.int64))
                    c = lab["chm"].astype(np.float32)
                    c[lab["chm"] == 255] = np.nan
                    chms.append(c)
        out = [t(np.stack(xs)), t(np.stack(valid), torch.float32)]
        if labels:
            out += [torch.as_tensor(np.stack(lcs), device=DEV), t(np.stack(chms))]
        return out

    def labels(self, ii):
        lcs, chms = [], []
        for i in ii:
            f, k = self.idx.fips.iat[i], self.idx.k.iat[i]
            with np.load(ROOT / f"data/processed/cnn/labels/{f}_{k}.npz") as lab:
                lcs.append(N.CT.LUT[lab["lc"]].astype(np.int64))
                c = lab["chm"].astype(np.float32)
                c[lab["chm"] == 255] = np.nan
                chms.append(c)
        return torch.as_tensor(np.stack(lcs), device=DEV), t(np.stack(chms))


# ================================================================== network outputs (no gradient) used for export

@torch.no_grad()
def track(net, sat, storms):
    """satellite/train.py track() for the samples of `storms`, also recording the second-pass window of each reading
    (so joint training can re-read the same windows with gradients)."""
    net.eval()
    s, rows = sat.s, []
    one = lambda k, di, dj: N.sat_read(net, t(sat.window(k, di, dj)[None], torch.uint8),
                                       t([s.lat.iat[k] - di * N.STEP]), t([s.lon.iat[k] + dj * N.STEP]))
    for sid in storms:
        ks = list(s.index[s.storm_id == sid].to_numpy()[np.argsort(s.time[s.storm_id == sid].to_numpy())])
        est = []
        for n, k in enumerate(ks):
            tm = s.time.iat[k]
            fresh = n == 0 or tm - s.time.iat[ks[n - 1]] > pd.Timedelta(hours=6)
            if fresh:
                est, guess = [], (s.lat.iat[k], s.lon.iat[k])
            elif len(est) >= 2:
                guess = (2 * est[-1][1] - est[-2][1], 2 * est[-1][2] - est[-2][2])
            else:
                guess = est[-1][1:]
            di, dj, lost = N.ST.px(s, k, *guess)
            a = one(k, di, dj)
            di2, dj2, _ = N.ST.px(s, k, float(a[0][0]), float(a[1][0]))
            lat, lon, vmax, mslp, radii = (v.cpu().numpy() for v in one(k, di2, dj2))
            est.append((tm, float(lat[0]), float(lon[0])))
            rows.append({"storm_id": sid, "time": tm, "seeded": fresh, "lost": lost, "lat": float(lat[0]), "lon": float(lon[0]),
                         "vmax_kt": float(vmax[0]), "mslp_mb": float(mslp[0]), **{c: float(radii[0][q]) for q, c in enumerate(RADII)},
                         "k": int(k), "di": int(di2), "dj": int(dj2)})
    return pd.DataFrame(rows)


@torch.no_grad()
def boundary_outputs(net, fr, readings, storms):
    """For each reading of `storms` whose three frames exist: the U-Net on a window around the reading, measured the
    pipeline's way (satellite/unet_features.measure on the window placed in an empty frame) and the soft way."""
    sys.path.insert(0, str(ROOT / "satellite"))
    import importlib
    uf = importlib.import_module("unet_features") if "unet_features" not in sys.modules else sys.modules["unet_features"]
    net.eval()
    H, W = len(fr.lat), len(fr.lon)
    hard, soft = [], []
    r = readings[readings.storm_id.isin(storms)]
    for row in r.itertuples():
        tm = pd.Timestamp(row.time)
        if not fr.has(tm):
            continue
        i0, j0 = fr.corner(row.lat, row.lon)
        x = t(fr.stack(tm, i0, j0)[None], torch.uint8)
        p = torch.sigmoid(net(N.BT.norm(x)))[:, :4]
        q = (p[0] * 255).round().byte().cpu().numpy()
        full = {hd: np.zeros((H, W), np.uint8) for hd in N.BT.HEADS}
        for j, hd in enumerate(N.BT.HEADS):
            full[hd][i0:i0 + N.BW, j0:j0 + N.BW] = q[j]
        hard.append({"storm_id": row.storm_id, "time": tm, **uf.measure(full, row.lat, row.lon)})
        glat, glon = t(fr.lat[i0:i0 + N.BW][None]), t(fr.lon[j0:j0 + N.BW][None])
        sf = N.soft_unet_features(p, glat, glon, t([row.lat]), t([row.lon]))[0].cpu().numpy()
        soft.append({"storm_id": row.storm_id, "time": tm, "i0": i0, "j0": j0, **dict(zip(N.U_COLS, sf))})
    return pd.DataFrame(hard), pd.DataFrame(soft)


@torch.no_grad()
def land_outputs(net, tiles, ii=None, batch=16):
    """cnn/land_features.py stage 1 (argmax classes) and the soft measures, per tile."""
    sys.path.insert(0, str(ROOT / "cnn"))
    import importlib
    lf = importlib.import_module("land_features")
    net.eval()
    ii = np.arange(len(tiles.idx)) if ii is None else np.asarray(ii)
    hard, soft = [], []
    for b in range(0, len(ii), batch):
        jj = ii[b:b + batch]
        x, valid = tiles.load(jj)
        logits, chm = net(N.CT.normalise(x))
        u = lf.tile_measures(logits.argmax(1).cpu(), (chm.float().cpu() * 10).clamp(min=0), valid.bool().cpu(), F)
        sm = N.soft_land(logits, chm, valid).cpu().numpy()
        for n, i in enumerate(jj):
            hard.append({"fips": tiles.idx.fips.iat[i], "k": int(tiles.idx.k.iat[i]), **{f"u_{c}": u[c][n] for c in u}})
            soft.append(sm[n])
        if (b // batch) % 100 == 0:
            log(f"  land: {b + len(jj)}/{len(ii)} tiles")
    return pd.DataFrame(hard), np.array(soft, np.float32)


@torch.no_grad()
def county_accuracy(net, tiles, n=600):
    """Pixel accuracy, mean IoU and canopy-height error on the pretext validation tiles (never trained on)."""
    net.eval()
    ii = np.flatnonzero(tiles.val & tiles.lab)
    ii = np.random.default_rng(0).choice(ii, min(n, len(ii)), replace=False)
    K = len(N.CT.LC_CODES)
    conf = torch.zeros(K, K, dtype=torch.long)
    ae, npx = 0.0, 0
    for b in range(0, len(ii), 16):
        x, valid, lc, chm = tiles.load(ii[b:b + 16], labels=True)
        logits, h = net(N.CT.normalise(x))
        m = lc != N.CT.IGNORE
        conf += torch.bincount((lc[m] * K + logits.argmax(1)[m]).cpu(), minlength=K * K).view(K, K)
        ok = ~torch.isnan(chm)
        ae += (h[ok] * 10 - chm[ok]).abs().sum().item()
        npx += int(ok.sum())
    tp = conf.diag().float()
    iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
    return {"pixel_acc": float(tp.sum() / conf.sum()), "miou": float(iou[conf.sum(1) > 0].mean()), "canopy_mae_m": ae / max(npx, 1)}


@torch.no_grad()
def boundary_accuracy(net, fr, storms, labels):
    """IoU of the four areas on the held-out storms' frames (windows around the best-track centre)."""
    net.eval()
    st = N.BC.storm_times(N.BC.best_tracks())
    inter, union = np.zeros(4), np.zeros(4)
    for sid in storms:
        for tm in st.get(sid, [])[::2]:
            f = N.BC.OUT / f"labels/{tm:%Y%m%d%H}.npz"
            lab = labels[(labels.storm_id == sid) & (labels.time == tm)]
            if not f.exists() or lab.empty or not fr.has(tm):
                continue
            i0, j0 = fr.corner(lab.lat.iat[0], lab.lon.iat[0])
            p = torch.sigmoid(net(N.BT.norm(t(fr.stack(tm, i0, j0)[None], torch.uint8))))[0, :4].cpu().numpy()
            z = np.load(f)
            for j, hd in enumerate(N.BT.HEADS):
                y = z[hd][i0:i0 + N.BW, j0:j0 + N.BW]
                ok = y != 255
                a, b = (p[j] >= 0.5) & ok, (y == 1) & ok
                inter[j] += (a & b).sum()
                union[j] += (a | b).sum()
    return {f"iou_{hd}": float(inter[j] / max(union[j], 1)) for j, hd in enumerate(N.BT.HEADS)}


def sat_accuracy(readings, sat, storms):
    m = readings[readings.storm_id.isin(storms)].merge(sat.s[["storm_id", "time", "lat", "lon", "vmax_kt", "mslp_mb"]],
                                                       on=["storm_id", "time"], suffixes=("", "_true"))
    km = np.hypot((m.lat - m.lat_true) * N.KM, (m.lon - m.lon_true) * N.KM * np.cos(np.radians(m.lat_true)))
    return {"position_km": float(km.mean()), "wind_kt": float((m.vmax_kt - m.vmax_kt_true).abs().mean()),
            "pressure_mb": float((m.mslp_mb - m.mslp_mb_true).abs().mean()), "n": int(len(m))}


def export(run, cfg, nets, held, sat, fr, tiles, control=None):
    """Write the run's network outputs for the refit and the networks' own accuracy on the held-out storms."""
    out = {}
    s = sat.s
    sids = sorted(s.storm_id[s.time.dt.year >= 2016].unique())
    if "sat" in cfg or control is None:
        log("export: tracking every 2016-2025 storm")
        rd = track(nets["sat"], sat, sids)
    else:
        rd = pd.read_parquet(control / "readings.parquet")
    rd.to_parquet(run / "readings.parquet", index=False)
    out["sat"] = sat_accuracy(rd, sat, held)
    outage = pd.read_csv(ROOT / "boundary/storms.csv").storm_id
    late = sorted(set(outage) & set(rd.storm_id[pd.to_datetime(rd.time).dt.year >= 2018]))
    if cfg & {"sat", "bnd"} or control is None:
        log("export: boundary U-Net around the readings")
        uh, us = boundary_outputs(nets["bnd"], fr, rd, late)
    else:
        uh, us = pd.read_parquet(control / "ufeat_hard.parquet"), pd.read_parquet(control / "ufeat_soft.parquet")
    uh.to_parquet(run / "ufeat_hard.parquet", index=False)
    us.to_parquet(run / "ufeat_soft.parquet", index=False)
    labels = pd.read_parquet(N.BC.OUT / "labels.parquet")
    out["boundary"] = boundary_accuracy(nets["bnd"], fr, held, labels)
    if "county" in cfg and tiles is not None:
        log("export: county U-Net on every tile")
        lh, lsoft = land_outputs(nets["county"], tiles)
        lh.to_parquet(run / "land_tiles.parquet", index=False)
        np.save(run / "land_soft.npy", lsoft)
        out["county"] = county_accuracy(nets["county"], tiles)
    return out


# ================================================================== the joint run

class Run:
    def __init__(self, config, group, lead, iters, seed=0):
        self.cfg, self.g, self.lead, self.iters = CONFIGS[config], group, lead, iters
        self.name = f"{config}_L{lead}_g{group}"
        self.dir = RUNS / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ctl = RUNS / f"control_L{lead}_g{group}"
        G = load_groups()
        self.held = sorted(G.storm_id[G.group == group])
        gi = G[G.group == group].iloc[0]
        self.sat_base, self.bfold = gi.sat_base, int(gi.fold)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------ setup

    def load(self):
        cfg = self.cfg
        self.sat, self.fr = Sat(), Frames()
        self.tiles = Tiles() if "county" in cfg else None
        self.nets = {"sat": N.load_sat(self.sat_base).to(DEV), "bnd": N.load_boundary(self.bfold)[0].to(DEV)}
        if "county" in cfg:
            self.nets["county"] = N.load_county().to(DEV)
        for n in self.nets.values():
            N.frozen_bn(n)
        if not self.cfg:
            return
        # the reference pipeline of this group: outage table, path points, forecast cases, readings and their windows
        d = pd.read_parquet(self.ctl / "table.parquet")
        self.Z = (self.ctl / "Z.txt").read_text().split()
        self.d = d
        self.train_storms = sorted(set(d.storm_id) - set(self.held))
        self.pts = pd.read_pickle(self.ctl / "points.pkl")
        self.rd = pd.read_parquet(self.ctl / "readings.parquet").assign(time=lambda x: pd.to_datetime(x.time))
        self.us = pd.read_parquet(self.ctl / "ufeat_soft.parquet").assign(time=lambda x: pd.to_datetime(x.time))
        mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy"])
        assert (mt.storm_id.values == d.storm_id.values).all() and (mt.fips.values == d.fips.values).all()
        lon, lat = Transformer.from_crs("EPSG:5070", 4326, always_xy=True).transform(mt.cx.to_numpy(), mt.cy.to_numpy())
        self.clat, self.clon = t(lat), t(lon)
        self.rows = {s: np.flatnonzero(d.storm_id.to_numpy() == s) for s in d.storm_id.unique()}
        self.target = t(fwd(d.y.to_numpy()))

    def head_design(self):
        """Fixed part of the outage model's inputs (weather + county), standardised on the training storms."""
        d = self.d
        self.tab = [c for c in self.Z if c not in NHC]
        x = d[self.tab].to_numpy(np.float32)
        tr = np.isin(d.storm_id, self.train_storms)
        miss = np.isnan(x)
        m, s = np.nanmean(x[tr], 0), np.nanstd(x[tr], 0) + 1e-6
        self.X_tab = t(np.c_[np.nan_to_num(np.clip((x - m) / s, -6, 6)), miss[:, miss.any(0)].astype(np.float32)])

    def dyn_stats(self, land, storm2):
        tr = t(np.isin(self.d.storm_id, self.train_storms), torch.bool)
        v = torch.cat([land, storm2], 1)[tr]
        self.dm, self.ds = torch.nanmean(v, 0), torch.sqrt(torch.nanmean((v - torch.nanmean(v, 0)) ** 2, 0)) + 1e-6

    def head_x(self, rows, land, storm2):
        v = (torch.cat([land, storm2], 1) - self.dm) / self.ds
        return torch.cat([self.X_tab[rows], torch.nan_to_num(v.clamp(-6, 6))], 1)

    # ------------------------------------------------------------ county part

    def county_setup(self):
        tl = self.tiles
        fips_all = self.d.fips.unique()
        self.cfips = np.array(sorted(fips_all))
        cix = {f: i for i, f in enumerate(self.cfips)}
        self.row_c = t([cix[f] for f in self.d.fips], torch.long)
        keep = np.isin(tl.idx.fips, self.cfips)
        self.tii = np.flatnonzero(keep)                                  # tiles used here
        self.tile_c = t([cix[f] for f in tl.idx.fips.iloc[self.tii]], torch.long)
        base_soft = HERE / "data/land_soft_base.npy"
        if base_soft.exists():
            soft = np.load(base_soft)
        else:
            log("county: soft measures of every tile with the starting network (once)")
            _, soft = land_outputs(self.nets["county"], tl)
            np.save(base_soft, soft)
        self.tcache = t(soft[self.tii])
        vh = pd.read_parquet(RUNS / "land_base/land_tiles.parquet")
        assert (vh.fips.values == tl.idx.fips.values).all() and (vh.k.values == tl.idx.k.values).all()
        self.tvalid = t(vh.u_valid.to_numpy()[self.tii] > 0.5)
        tr_f = set(self.d.fips[np.isin(self.d.storm_id, self.train_storms)])
        self.train_tiles = np.flatnonzero(np.isin(tl.idx.fips.iloc[self.tii], list(tr_f)))
        self.l5_ok = (tl.lab & ~tl.val)[self.tii]

    def county_land(self, fresh_i=None, fresh_v=None):
        """[n_counties, 9] mean over each county's cloud-free tiles; fresh_i (positions in self.tii) replaced by fresh_v."""
        v = self.tcache
        if fresh_i is not None:
            v = v.index_put((t(fresh_i, torch.long),), fresh_v)
        w = self.tvalid.float()
        s = torch.zeros(len(self.cfips), 9, device=DEV).index_add(0, self.tile_c, v * w[:, None])
        n = torch.zeros(len(self.cfips), device=DEV).index_add(0, self.tile_c, w)
        return s / n.clamp(min=1)[:, None]

    # ------------------------------------------------------------ storm part: readings, U-Net areas, stand-in, path

    def storm_setup(self):
        """For every outage storm: the sample windows to re-read, the boundary window at t0, the forecast cases at t0."""
        s, rd = self.sat.s, self.rd.set_index(["storm_id", "time"])
        self.need = {}
        for sid, p in self.pts.items():
            t0 = pd.Timestamp(p["t0"])
            times = sorted(set(pd.to_datetime(p["past_time"])) | {t0, t0 - pd.Timedelta(hours=6), t0 - pd.Timedelta(hours=12)})
            times = [x for x in times if (sid, x) in rd.index]
            r = rd.loc[[(sid, x) for x in times]]
            self.need[sid] = dict(times=times, k=r.k.to_numpy(), di=r.di.to_numpy(), dj=r.dj.to_numpy())
        # stand-in cases: every (storm, time, lead) of the reference forecast cases, soft U-Net areas merged
        c = pd.read_parquet(self.ctl / "cases.parquet")
        c = c.merge(self.us.drop(columns=["i0", "j0"]), on=["storm_id", "time"], how="left")
        for col in FEAT:
            if col not in c:
                c[col] = np.nan
        self.cases = c.reset_index(drop=True)
        held = set(self.held)
        ok = ~c.storm_id.isin(held)
        x = c[FEAT].to_numpy(np.float32)
        self.fm, self.fs = np.nanmean(x[ok], 0), np.nanstd(x[ok], 0) + 1e-6
        self.fm[np.isnan(self.fm)], self.fs[np.isnan(self.fs)] = 0.0, 1.0
        self.fk = np.array([zlib.crc32(x.encode()) % 5 for x in c.storm_id])      # cross-fitting subsets of storms
        self.fc_ok = ok.to_numpy()

    def fc_input(self, v, lead):
        """v [n, len(FEAT)] tensor (NaN = missing), lead [n] ints -> network input, first-guess lat/lon."""
        m = t(self.fm)
        s = t(self.fs)
        x = torch.nan_to_num(((v - m) / s).clamp(-6, 6))
        flags = torch.isnan(v[:, 1:]).float()
        onehot = F.one_hot(t([LEADS.index(int(L)) for L in lead], torch.long), len(LEADS)).float()
        # first guess: mean of the global models' positions at t + lead; without them our motion carried on
        lat1 = torch.stack([v[:, FEAT.index(f"{m_}_lat1")] for m_ in GLOBAL], 1)
        lon1 = torch.stack([v[:, FEAT.index(f"{m_}_lon1")] for m_ in GLOBAL], 1)
        have = ~torch.isnan(lat1)
        n = have.sum(1)
        g_lat = torch.where(have, lat1, torch.zeros_like(lat1)).sum(1) / n.clamp(min=1)
        g_lon = torch.where(have, lon1, torch.zeros_like(lon1)).sum(1) / n.clamp(min=1)
        col = lambda name: v[:, FEAT.index(name)]
        Lf = t(np.asarray(lead, np.float32)) / 12.0
        dn = torch.where(torch.isnan(col("s_dn12")), torch.where(torch.isnan(col("s_dn6")), torch.zeros_like(Lf), 2 * col("s_dn6")), col("s_dn12")) * Lf
        de = torch.where(torch.isnan(col("s_de12")), torch.where(torch.isnan(col("s_de6")), torch.zeros_like(Lf), 2 * col("s_de6")), col("s_de12")) * Lf
        m_lat = col("s_lat") + dn / N.KM
        m_lon = col("s_lon") + de / (N.KM * torch.cos(torch.deg2rad(col("s_lat"))))
        g_lat = torch.where(n > 0, g_lat, m_lat)
        g_lon = torch.where(n > 0, g_lon, m_lon)
        gz = torch.stack([(g_lat - 25.0) / 8.0, (g_lon + 75.0) / 15.0], 1)
        return torch.cat([x, flags, onehot, gz], 1), g_lat, g_lon

    def fc_out(self, o, g_lat, g_lon, s_vmax):
        lat = g_lat + o[:, 0] * 100 / N.KM
        lon = g_lon + o[:, 1] * 100 / (N.KM * torch.cos(torch.deg2rad(g_lat)))
        vmax = s_vmax + 20 * o[:, 2]
        radii = F.relu(o[:, 3:15]) * 100
        return lat, lon, vmax, radii

    def fc_loss(self, o, g_lat, g_lon, s_vmax, y):
        """L3: smooth L1 on the scaled answers (HURDAT2 position, wind, radii); y [n,15] raw (NaN = none)."""
        yt = torch.stack([(y[:, 0] - g_lat) * N.KM / 100, (y[:, 1] - g_lon) * N.KM * torch.cos(torch.deg2rad(g_lat)) / 100,
                          (y[:, 2] - s_vmax) / 20], 1)
        yt = torch.cat([yt, y[:, 3:] / 100], 1)
        ok = ~torch.isnan(yt)
        e = F.smooth_l1_loss(o, torch.nan_to_num(yt), reduction="none", beta=0.2) * ok
        return e.sum() / ok.sum().clamp(min=1)

    def case_tensors(self, ii):
        c = self.cases.iloc[ii]
        v = t(c[FEAT].to_numpy(np.float32))
        y = t(c[["y_lat", "y_lon", "y_vmax"] + ["y_" + r for r in RADII]].to_numpy(np.float32))
        return v, y, c.lead.to_numpy()

    def pretrain_forecast(self, epochs=40):
        n_in = len(FEAT) + (len(FEAT) - 1) + len(LEADS) + 2
        self.fc = [N.Forecast(n_in).to(DEV) for _ in range(5)]
        for k, net in enumerate(self.fc):
            ii = np.flatnonzero(self.fc_ok & (self.fk != k))
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            v, y, lead = self.case_tensors(ii)
            x, g_lat, g_lon = self.fc_input(v, lead)
            s_vmax = v[:, FEAT.index("s_vmax")]
            for ep in range(epochs):
                net.train()
                for b in torch.randperm(len(ii), device=DEV).split(512):
                    loss = self.fc_loss(net(x[b]), g_lat[b], g_lon[b], s_vmax[b], y[b])
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
        # out-of-subset position error of the stand-in (cases of the training storms)
        err = {}
        with torch.no_grad():
            for L in (12, 24, 48):
                e = []
                for k, net in enumerate(self.fc):
                    ii = np.flatnonzero(self.fc_ok & (self.fk == k) & (self.cases.lead.to_numpy() == L) & self.cases.y_lat.notna().to_numpy())
                    v, y, lead = self.case_tensors(ii)
                    x, g_lat, g_lon = self.fc_input(v, lead)
                    lat, lon, _, _ = self.fc_out(net(x), g_lat, g_lon, v[:, FEAT.index("s_vmax")])
                    e.append(torch.sqrt(((lat - y[:, 0]) * N.KM) ** 2 + ((lon - y[:, 1]) * N.KM * torch.cos(torch.deg2rad(y[:, 0]))) ** 2).cpu().numpy())
                err[L] = float(np.concatenate(e).mean())
        log(f"stand-in forecast position error (km, other storms): {err}")
        return err

    def readings(self, sid, grad):
        """Fresh readings at the storm's needed times: dict time -> index, and tensors lat, lon, vmax, mslp, radii."""
        nd = self.need[sid]
        x = t(np.stack([self.sat.window(k, a, b) for k, a, b in zip(nd["k"], nd["di"], nd["dj"])]), torch.uint8)
        s = self.sat.s
        lat_c = t([s.lat.iat[k] - a * N.STEP for k, a in zip(nd["k"], nd["di"])])
        lon_c = t([s.lon.iat[k] + b * N.STEP for k, b in zip(nd["k"], nd["dj"])])
        with torch.set_grad_enabled(grad):
            r = N.sat_read(self.nets["sat"], x, lat_c, lon_c)
        return {tm: i for i, tm in enumerate(nd["times"])}, r

    def unet_t0(self, sid, lat, lon, grad):
        """Soft U-Net areas at t0 around the (fresh) centre; None where the pipeline has none (2016-17, no frames)."""
        p = self.pts[sid]
        t0 = pd.Timestamp(p["t0"])
        u = self.us[(self.us.storm_id == sid) & (self.us.time == t0)]
        if u.empty:
            return None
        if "bnd" not in self.cfg:
            return t(u[N.U_COLS].to_numpy(np.float32)[0])
        i0, j0 = int(u.i0.iat[0]), int(u.j0.iat[0])
        with torch.set_grad_enabled(grad):
            prob = torch.sigmoid(self.nets["bnd"](N.BT.norm(t(self.fr.stack(t0, i0, j0)[None], torch.uint8))))[:, :4]
            glat, glon = t(self.fr.lat[i0:i0 + N.BW][None]), t(self.fr.lon[j0:j0 + N.BW][None])
            return N.soft_unet_features(prob, glat, glon, lat[None], lon[None])[0]

    def storm_inputs(self, sid, grad=True):
        """The outage model's 11 storm inputs for every county of storm sid, rebuilt with gradients:
        readings -> stand-in forecast -> path -> geometry; 200 paths with the reference run's fixed error draws ->
        soft wind chances and spread."""
        p = self.pts[sid]
        t0 = pd.Timestamp(p["t0"])
        ix, (la, lo, vm, ms, rr) = self.readings(sid, grad)
        i0 = ix[t0]
        sv = {"s_lat": la[i0], "s_lon": lo[i0], "s_vmax": vm[i0], "s_mslp": ms[i0]}
        for q, c in enumerate(RADII):
            sv["s_" + c] = rr[i0, q]
        nan = torch.tensor(float("nan"), device=DEV)
        for back in (6, 12):
            tb = t0 - pd.Timedelta(hours=back)
            if tb in ix:
                j = ix[tb]
                sv[f"s_dn{back}"] = (la[i0] - la[j]) * N.KM
                sv[f"s_de{back}"] = (lo[i0] - lo[j]) * N.KM * torch.cos(torch.deg2rad(la[i0]))
                sv[f"s_dv{back}"] = vm[i0] - vm[j]
            else:
                sv[f"s_dn{back}"] = sv[f"s_de{back}"] = sv[f"s_dv{back}"] = nan
        u = self.unet_t0(sid, la[i0], lo[i0], grad)
        leads = [int(L) for L in p["leads"]]
        c = self.cases[(self.cases.storm_id == sid) & (self.cases.time == t0)].set_index("lead").loc[leads]
        fixed = t(c[["doy"] + GFEAT].to_numpy(np.float32))
        svec = torch.stack([sv[x] for x in SFEAT]).expand(len(leads), -1)
        uvec = (u if u is not None else torch.full((len(N.U_COLS),), float("nan"), device=DEV)).expand(len(leads), -1)
        v = torch.cat([fixed, svec, uvec], 1)
        x, g_lat, g_lon = self.fc_input(v, leads)
        net = self.fc[zlib.crc32(sid.encode()) % 5]
        with torch.set_grad_enabled(grad):
            flat, flon, fvm, frad = self.fc_out(net(x), g_lat, g_lon, v[:, FEAT.index("s_vmax")])
            past = [ix[pd.Timestamp(x_)] for x_ in pd.to_datetime(p["past_time"])]
            pi = t(past, torch.long)
            lat = torch.cat([la[pi], la[i0:i0 + 1], flat])
            lon = torch.cat([lo[pi], lo[i0:i0 + 1], flon])
            vmax = torch.cat([vm[pi], vm[i0:i0 + 1], fvm])
            th = t(np.r_[[(pd.Timestamp(x_) - t0) / pd.Timedelta(hours=1) for x_ in pd.to_datetime(p["past_time"])], 0.0, leads])
            rows = self.rows[sid]
            clat, clon = self.clat[rows], self.clon[rows]
            dist, signed, speed, vnear, tv = N.geometry(lat[None], lon[None], vmax[None], th, clat, clon)
            # 200 simulated paths: the reference run's error draws (along, across, wind) at t0 and each lead
            D = t(p["donors"])                                             # [200, 1 + leads, 3]
            hn, he = float(p["hn"]), float(p["he"])
            dn, de = D[..., 0] * hn - D[..., 1] * he, D[..., 0] * he + D[..., 1] * hn
            fl = torch.cat([la[i0:i0 + 1], flat])
            fo = torch.cat([lo[i0:i0 + 1], flon])
            mlat = fl[None] + dn / N.KM
            mlon = fo[None] + de / (N.KM * torch.cos(torch.deg2rad(fl))[None])
            mvm = torch.clamp(torch.cat([vm[i0:i0 + 1], fvm])[None] + D[..., 2], min=15.0)
            B = len(D)
            Plat = torch.cat([la[pi][None].expand(B, -1), mlat], 1)
            Plon = torch.cat([lo[pi][None].expand(B, -1), mlon], 1)
            Pvm = torch.cat([vm[pi][None].expand(B, -1), mvm], 1)
            mdist = N.geometry(Plat, Plon, Pvm, th, clat, clon)[0]
            radii = (frad.view(len(leads), 3, 4) * N.NM_KM)
            ch = N.soft_chances(mlat[:, 1:], mlon[:, 1:], radii, clat, clon)
            spread = torch.std(mdist, 0, correction=0)
            n = len(rows)
            st = torch.stack([dist[0], signed[0], torch.nan_to_num(speed[0], nan=float(np.nanmean(self.d.own_speed_kmh))), vnear[0],
                              tv.expand(n), vm[i0].expand(n), ms[i0].expand(n), ch[0], ch[1], ch[2], spread], 1)
        return st

    # ------------------------------------------------------------ outage model (stand-in) pretraining

    def fit_head(self, land, storm2, epochs=None, max_epochs=80):
        """Anthony's nn_twostage head, trained on the training storms (epochs chosen on every 5th training storm)."""
        rows = np.concatenate([self.rows[s] for s in self.train_storms])
        rr = t(rows, torch.long)
        X = self.head_x(rr, land[rr], storm2[rr]).detach()
        T = self.target[rows]
        sid = self.d.storm_id.to_numpy()[rows]
        inner = set(self.train_storms[::5])
        iv, it = np.flatnonzero(np.isin(sid, list(inner))), np.flatnonzero(~np.isin(sid, list(inner)))

        def fit(train, ep_n, val=None):
            torch.manual_seed(0)
            rng = np.random.default_rng(0)
            net = N.head_mlp(X.shape[1]).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
            curve = []
            for ep in range(ep_n):
                net.train()
                o = rng.permutation(train)
                for b in range(0, len(o), 1024):
                    k = t(o[b:b + 1024], torch.long)
                    loss = F.mse_loss(net(X[k])[:, 0], T[k])
                    opt.zero_grad(); loss.backward(); opt.step()
                if val is not None:
                    net.eval()
                    with torch.no_grad():
                        curve.append(F.mse_loss(net(X[t(val, torch.long)])[:, 0], T[t(val, torch.long)]).item())
            return net, curve
        if epochs is None:
            _, curve = fit(it, max_epochs, iv)
            c = np.convolve(np.r_[curve[0], curve, curve[-1]], np.ones(3) / 3, "valid")
            epochs = int(np.argmin(c)) + 1
        net, _ = fit(np.arange(len(rows)), epochs)
        self.head = net
        log(f"outage head: {epochs} epochs, {len(rows)} training rows")
        return epochs

    # ------------------------------------------------------------ the loop

    def static_inputs(self):
        """Land and storm inputs of every row with the starting networks (no gradient)."""
        d = self.d
        if "county" in self.cfg:
            land = self.county_land()[self.row_c]
        else:
            land = t(d[LAND].to_numpy(np.float32))
        if "sat" in self.cfg:
            st = torch.zeros(len(d), len(STORM2), device=DEV)
            with torch.no_grad():
                for sid in d.storm_id.unique():
                    st[self.rows[sid]] = self.storm_inputs(sid, grad=False)
        else:
            st = t(d[STORM2].to_numpy(np.float32))
        return land, st

    def losses(self, storms, land_all, st_all, grad=True):
        """One step's loss terms for a batch of training storms."""
        cfg, L = self.cfg, {}
        rows = np.concatenate([self.rows[s] for s in storms])
        land = land_all
        if "county" in cfg:
            fr = set(self.d.fips.to_numpy()[rows])
            cand = self.train_tiles[np.isin(self.tiles.idx.fips.iloc[self.tii[self.train_tiles]], list(fr))]
            pick = self.rng.choice(cand, min(TILES_PER_STEP, len(cand)), replace=False)
            lab_ok = self.l5_ok[pick]
            x, valid, *_ = self.tiles.load(self.tii[pick])
            with torch.set_grad_enabled(grad):
                logits, chm = self.nets["county"](N.CT.normalise(x))
                fresh = N.soft_land(logits, chm, valid)
                land = self.county_land(pick, fresh)[self.row_c]
                if lab_ok.any():
                    lc, chl = self.tiles.labels(self.tii[pick[lab_ok]])
                    L["l5"] = N.county_loss(logits[t(np.flatnonzero(lab_ok), torch.long)], chm[t(np.flatnonzero(lab_ok), torch.long)], lc, chl)
            self._fresh = (pick, fresh.detach())
        st = st_all
        if "sat" in cfg:
            parts = [self.storm_inputs(s, grad) for s in storms]
            st = st_all.clone()
            st[t(rows, torch.long)] = torch.cat(parts)
        with torch.set_grad_enabled(grad):
            rr = t(rows, torch.long)
            x = self.head_x(rr, land[rr], st[rr])
            L["out"] = F.mse_loss(self.head(x)[:, 0], self.target[rr])
            if "sat" in cfg:
                # L1: the satellite network's own loss on its training pictures (random offsets, as in training)
                ks = self.rng.choice(self.l1_pool, L1_BATCH, replace=False)
                S = N.ST.SHIFT
                di, dj = self.rng.integers(-S, S + 1, L1_BATCH), self.rng.integers(-S, S + 1, L1_BATCH)
                xb = t(np.stack([self.sat.window(k, a, b) for k, a, b in zip(ks, di, dj)]), torch.uint8)
                lat = t((self.sat.s.lat.to_numpy()[ks] - di * N.STEP) / 30.0)
                off = t(np.c_[-di, -dj] / S)
                L["l1"] = N.ST.loss_fn(self.nets["sat"](N.ST.norm(xb), lat), off, t(self.l1_y[ks]))[0]
                # L3: the stand-ins' own loss on HURDAT2 tracks (the reference readings as inputs)
                l3 = []
                for k, net in enumerate(self.fc):
                    ii = self.rng.choice(np.flatnonzero(self.fc_ok & (self.fk != k)), L3_BATCH // 5)
                    v, y, lead = self.case_tensors(ii)
                    xx, g_lat, g_lon = self.fc_input(v, lead)
                    l3.append(self.fc_loss(net(xx), g_lat, g_lon, v[:, FEAT.index("s_vmax")], y))
                L["l3"] = sum(l3) / len(l3)
            if "bnd" in cfg:
                L["l2"] = self.l2_loss()
        return L

    def l2_setup(self):
        """Training frames of the boundary U-Net's own loss: the frames of storms its fold trained on."""
        lab = pd.read_parquet(N.BC.OUT / "labels.parquet")
        test = set(N.load_boundary(self.bfold)[1])
        st = N.BC.storm_times(N.BC.best_tracks())
        self.l2_times = [tm for s, ts in st.items() if s not in test for tm in ts
                         if (N.BC.OUT / f"labels/{tm:%Y%m%d%H}.npz").exists() and self.fr.has(tm)]
        self.l2_cent = {tm: g[["lat", "lon"]].to_numpy() for tm, g in lab.groupby("time")}

    def l2_loss(self, batch=2):
        xs, ys = [], []
        for tm in self.rng.choice(len(self.l2_times), batch):
            tm = self.l2_times[tm]
            c = self.l2_cent.get(tm)
            lat, lon = c[self.rng.integers(len(c))] if c is not None and len(c) else (25.0, -75.0)
            i0, j0 = self.fr.corner(lat + self.rng.uniform(-5, 5), lon + self.rng.uniform(-5, 5), 256)
            xs.append(self.fr.stack(tm, i0, j0, 256))
            z = np.load(N.BC.OUT / f"labels/{tm:%Y%m%d%H}.npz")
            y = np.stack([z[h][i0:i0 + 256, j0:j0 + 256] for h in N.BT.HEADS])
            ys.append(y)
        x = N.BT.norm(t(np.stack(xs), torch.uint8))
        y = t(np.stack(ys), torch.uint8)
        out = self.nets["bnd"](x)
        n = len(N.BT.HEADS)
        return 10 * sum(N.BT.focal_loss(out[:, j], y[:, j]) for j in range(n)) + N.BT.dice_loss(out[:, :n], y[:, :n])

    def train(self):
        cfg = self.cfg
        t_start = time.time()
        self.head_design()
        if "county" in cfg:
            self.county_setup()
        if "sat" in cfg:
            self.storm_setup()
            self.fc_err0 = self.pretrain_forecast()
            yrs = self.sat.s.time.dt.year.to_numpy()
            self.l1_pool = np.flatnonzero(yrs <= (2015 if self.sat_base == "2000_2015" else 2017))
            self.l1_pool = np.array([k for k in self.l1_pool if N.SC.crop_path(self.sat.s.storm_id.iat[k], self.sat.s.time.iat[k]).exists()])
            self.l1_y = N.ST.targets(self.sat.s)
        if "bnd" in cfg:
            self.l2_setup()
        land, st = self.static_inputs()
        self.dyn_stats(land, st)
        self.head_epochs = self.fit_head(land, st)
        # lambda: each network's own loss scaled to start equal to the outage loss (8 batches, no update)
        acc = {}
        for _ in range(8):
            b = list(self.rng.choice(self.train_storms, STORMS_PER_STEP, replace=False))
            for k, v in self.losses(b, land, st, grad=False).items():
                acc.setdefault(k, []).append(v.item())
        m = {k: float(np.mean(v)) for k, v in acc.items()}
        self.lam = {k: m["out"] / max(v, 1e-8) for k, v in m.items() if k != "out"}
        log(f"start losses {m}; lambdas {self.lam}")
        params_net = [p for k in ("sat", "bnd", "county") if k in cfg for p in self.nets[k].parameters()]
        params_top = list(self.head.parameters()) + ([p for n in self.fc for p in n.parameters()] if "sat" in cfg else [])
        opt = torch.optim.AdamW([{"params": params_net, "lr": LR_NET}, {"params": params_top, "lr": LR_TOP}], weight_decay=WD)
        self.head.train()
        hist = []
        for it in range(self.iters):
            b = list(self.rng.choice(self.train_storms, STORMS_PER_STEP, replace=False))
            L = self.losses(b, land, st, grad=True)
            loss = L["out"] + sum(self.lam[k] * v for k, v in L.items() if k != "out")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params_net + params_top, CLIP)
            opt.step()
            if "county" in cfg:
                pick, fresh = self._fresh
                self.tcache[t(pick, torch.long)] = fresh
                land = self.county_land()[self.row_c]
            hist.append({k: v.item() for k, v in L.items()})
            if (it + 1) % 50 == 0:
                h = pd.DataFrame(hist[-50:]).mean().to_dict()
                el = (time.time() - t_start) / 60
                log(f"{self.name} step {it + 1}/{self.iters} " + " ".join(f"{k} {v:.4f}" for k, v in h.items()) + f"  ({el:.1f} min)")
        self.head.eval()
        land_end, st_end = self.static_inputs()
        with torch.no_grad():
            rows = t(np.concatenate([self.rows[s] for s in self.train_storms]), torch.long)
            out_train = F.mse_loss(self.head(self.head_x(rows, land_end[rows], st_end[rows]))[:, 0], self.target[rows]).item()
        return pd.DataFrame(hist), out_train


def land_base():
    """The retrained county U-Net's land measures for every tile (hard: the pipeline's; soft: joint training's start)."""
    out = RUNS / "land_base"
    out.mkdir(parents=True, exist_ok=True)
    tiles = Tiles()
    net = N.frozen_bn(N.load_county().to(DEV))
    lh, ls = land_outputs(net, tiles)
    lh.to_parquet(out / "land_tiles.parquet", index=False)
    np.save(HERE / "data/land_soft_base.npy", ls)
    acc = county_accuracy(net, tiles)
    (out / "log.json").write_text(json.dumps({"accuracy_val_tiles": acc}, indent=1))
    log(f"land_base: {len(lh)} tiles, {acc}")


def main(config, group, lead=12, iters=1200):
    if config == "landbase":
        return land_base()
    r = Run(config, group, lead, iters)
    r.load()
    info = {"config": config, "group": group, "lead": lead, "held": r.held, "sat_base": r.sat_base, "boundary_fold": r.bfold}
    t0 = time.time()
    if config == "control" and lead != 12 and (RUNS / f"control_L12_g{group}/log.json").exists():
        import shutil                                   # the networks' outputs do not depend on the lead
        for f in ("readings.parquet", "ufeat_hard.parquet", "ufeat_soft.parquet", "cases.parquet", "paths.parquet"):
            shutil.copy(RUNS / f"control_L12_g{group}" / f, r.dir / f)
        out = json.loads((RUNS / f"control_L12_g{group}/log.json").read_text())["accuracy_held_out"]
    elif config == "control":
        out = export(r.dir, set(), r.nets, r.held, r.sat, r.fr, None)
    else:
        hist, out_train = r.train()
        hist.to_csv(r.dir / "train_history.csv", index=False)
        info.update(lambdas=r.lam, head_epochs=r.head_epochs, train_outage_loss_end=out_train,
                    minutes_training=(time.time() - t0) / 60, iters=iters)
        if "sat" in r.cfg:
            info["standin_err0_km"] = r.fc_err0
        for k in r.cfg:
            torch.save(r.nets[k].state_dict(), r.dir / f"{k}.pt")
        out = export(r.dir, r.cfg, r.nets, r.held, r.sat, r.fr, r.tiles, control=r.ctl)
    info["accuracy_held_out"] = out
    info["minutes_total"] = (time.time() - t0) / 60
    (r.dir / "log.json").write_text(json.dumps(info, indent=1, default=str))
    log(f"{r.name} done in {info['minutes_total']:.1f} min: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", choices=list(CONFIGS) + ["landbase"])
    ap.add_argument("group", type=int)
    ap.add_argument("--lead", type=int, default=12)
    ap.add_argument("--iters", type=int, default=1200)
    a = ap.parse_args()
    main(a.config, a.group, a.lead, a.iters)
