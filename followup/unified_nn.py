"""Item 1, neural half: one network from the satellite picture straight to the county outage (no storm-path step).

Every model is trained leave-one-storm-out on the 46 outage storms with the outage model's own loss: squared error
on logit(y) (eps 1e-3), predictions mapped back with (1 + 2 eps) * sigmoid(t) - eps and clipped to [0, 1].

    nn_weather          MLP on the weather + county + land inputs only (the neural floor)
    nn_twostage         MLP on the same inputs + the two-stage pipeline's 11 storm inputs (control: the current pipeline
                        with a neural outage model)
    nn_unified_frozen   picture -> frozen satellite encoder (2000-2015 weights) -> global embedding + the feature map
                        sampled at the county's place in the picture + the county's position relative to the picture
                        centre + the tabular inputs -> MLP
    nn_unified_e2e      the same network with the encoder trained end to end through the outage loss
    nn_unified_scratch  the same, encoder randomly initialised

Number of epochs: chosen inside each fold on an inner split of the 45 training storms (every 5th training storm held
out), then the model is refitted on all 45. The end-to-end models reuse the frozen model's epoch count for that fold.
Nothing is chosen with the held-out storm.

    .venv/bin/python followup/unified_nn.py MODEL [seeds]   -> followup/results/nn/MODEL.parquet (resumable per fold)
    .venv/bin/python followup/unified_nn.py score           -> results/pred_unified_nn.parquet, unified_nn_scores.csv
PyTorch only (XGBoost is never imported here).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyproj import Transformer

import nnlib as N

HERE = Path(__file__).resolve().parent
OUT = HERE / "results/nn"
OUT.mkdir(parents=True, exist_ok=True)
EPS = 1e-3
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
STORM2 = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax", "o_vmax_now", "o_mslp_now",
          "o_p34", "o_p50", "o_p64", "o_spread_km"]
MODELS = ["nn_weather", "nn_twostage", "nn_unified_frozen", "nn_unified_e2e", "nn_unified_scratch"]
# fixed in advance (not tuned): network size, dropout, learning rates, batch sizes, maximum epochs
HID, DROP, LR, LR_ENC, WD = 128, 0.1, 1e-3, 1e-4, 1e-4
TAB_BATCH, TAB_MAX = 1024, 80
FRAME_BATCH, UNI_MAX = 8, 20
torch.set_num_threads(2)

fwd = lambda y: np.log((y + EPS) / (1 - y + EPS))
inv = lambda t: np.clip((1 + 2 * EPS) / (1 + np.exp(-t)) - EPS, 0, 1)


# ------------------------------------------------------------------ data

def data():
    d = pd.read_parquet(HERE / "data/table.parquet")
    Z = (HERE / "data/Z.txt").read_text().split()
    tab = [c for c in Z if c not in NHC] + [c for c in d if c.startswith("land_u_")]
    mt = pd.read_parquet(N.ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy"])
    assert (mt.storm_id.values == d.storm_id.values).all() and (mt.fips.values == d.fips.values).all()
    lon, lat = Transformer.from_crs("EPSG:5070", 4326, always_xy=True).transform(mt.cx.to_numpy(), mt.cy.to_numpy())
    return d, tab, lat, lon


def design(d, cols):
    """Raw values with a missing flag per column that has gaps."""
    x = d[cols].to_numpy(np.float32)
    miss = np.isnan(x)
    return x, miss[:, miss.any(0)].astype(np.float32)


def standardise(x, train):
    m, s = np.nanmean(x[train], 0), np.nanstd(x[train], 0) + 1e-6
    return np.nan_to_num(np.clip((x - m) / s, -6, 6), nan=0.0).astype(np.float32)


def position(lat, lon, lat_c, lon_c):
    """County relative to the picture centre -> [east, north, distance, 2 nearness terms], picture coordinates, inside flag."""
    e = (lon - lon_c) * N.KM * np.cos(np.radians(lat_c))
    n = (lat - lat_c) * N.KM
    dist = np.hypot(e, n)
    gx, gy = (lon - lon_c) / N.HALF_DEG, (lat_c - lat) / N.HALF_DEG          # rows run north to south in the picture
    inside = (np.abs(gx) <= 1) & (np.abs(gy) <= 1)
    pos = np.c_[e / 500, n / 500, dist / 500, np.exp(-dist / 150), np.exp(-dist / 400)]
    return pos.astype(np.float32), np.c_[gx, gy].astype(np.float32), inside.astype(np.float32)


# ------------------------------------------------------------------ models

def mlp(n_in):
    return nn.Sequential(nn.Linear(n_in, HID), nn.ReLU(), nn.Dropout(DROP), nn.Linear(HID, HID), nn.ReLU(), nn.Dropout(DROP), nn.Linear(HID, 1))


class Unified(nn.Module):
    """Picture features (global + at the county's place) + position + tabular -> logit of the outage share."""

    def __init__(self, n_tab, enc=None):
        super().__init__()
        self.enc = enc                                    # None = frozen (features are precomputed)
        self.g = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.5), nn.Linear(768, 16), nn.ReLU())
        self.l = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 16), nn.ReLU())
        self.mlp = mlp(n_tab + 5 + 1 + 16 + 16)

    def features(self, xb, latc):
        f, pooled, h, _ = N.encode(self.enc, xb, latc)
        return f, torch.cat([pooled, h], 1)

    def forward(self, gvec, fi, loc, tab, pos, inside):
        """gvec [b,768] for the b pictures of the batch; fi = picture index of each row; loc [rows,256] = the feature
        map at each county's place."""
        loc = self.l(loc) * inside[:, None]
        return self.mlp(torch.cat([tab, pos, inside[:, None], self.g(gvec)[fi], loc], 1))[:, 0]


def sample(fmap, gpad, mpad):
    """fmap [b,256,12,12], gpad [b,n,2] picture coordinates (padded), mpad [b,n] real rows -> [rows,256] in picture order."""
    o = F.grid_sample(fmap, gpad[:, None], align_corners=False)[:, :, 0].permute(0, 2, 1)
    return o[mpad]


# ------------------------------------------------------------------ tabular models (weather, two-stage)

def fit_tab(x, t, train, seed, epochs, val=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = mlp(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    X, T = torch.from_numpy(x), torch.from_numpy(t)
    curve = []
    for ep in range(epochs):
        net.train()
        o = rng.permutation(train)
        for b in range(0, len(o), TAB_BATCH):
            k = o[b:b + TAB_BATCH]
            loss = F.mse_loss(net(X[k])[:, 0], T[k])
            opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            net.eval()
            with torch.no_grad():
                curve.append(F.mse_loss(net(X[val])[:, 0], T[val]).item())
    net.eval()
    return net, curve


def run_tab(name, seeds):
    d, tab, _, _ = data()
    cols = tab + (STORM2 if name == "nn_twostage" else [])
    raw, flags = design(d, cols)
    t = fwd(d.y.to_numpy()).astype(np.float32)
    storms = sorted(d.storm_id.unique())
    sid = d.storm_id.to_numpy()
    done = load_done(name)
    for h in storms:
        if h in done:
            continue
        t0 = time.time()
        tr_s = [s for s in storms if s != h]
        inner_val = set(tr_s[::5])
        train, test = np.flatnonzero(sid != h), np.flatnonzero(sid == h)
        iv = np.flatnonzero(np.isin(sid, list(inner_val)))
        it = np.setdiff1d(train, iv)
        x = np.c_[standardise(raw, it), flags]
        _, curve = fit_tab(x, t, it, 0, TAB_MAX, iv)
        ep = int(np.argmin(smooth(curve))) + 1
        x = np.c_[standardise(raw, train), flags]
        p = []
        for s in range(seeds):
            net, _ = fit_tab(x, t, train, s, ep)
            with torch.no_grad():
                p.append(inv(net(torch.from_numpy(x[test]))[:, 0].numpy()))
        save_fold(name, h, d.fips.to_numpy()[test], np.mean(p, 0), ep, min(curve))
        print(f"{name} {h}: epochs {ep}, inner loss {min(curve):.3f}, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ unified models

def smooth(c):
    c = np.asarray(c)
    return np.convolve(np.r_[c[0], c, c[-1]], np.ones(3) / 3, "valid")


class UniData:
    """All (picture, county) rows as flat tensors on the device."""

    def __init__(self, dev=N.DEV):
        self.dev = dev
        self.d, tab, lat, lon = data()
        self.raw, self.flags = design(self.d, tab)
        self.t = fwd(self.d.y.to_numpy()).astype(np.float32)
        self.sid = self.d.storm_id.to_numpy()
        self.fr, X = N.frames()
        self.X = torch.from_numpy(X).to(dev)
        rows = {s: np.flatnonzero(self.sid == s) for s in sorted(set(self.sid))}
        nmax = max(len(v) for v in rows.values())
        nf = len(self.fr)
        gpad, mpad = np.zeros((nf, nmax, 2), np.float32), np.zeros((nf, nmax), bool)
        row, pos, inside, self.sl = [], [], [], []
        k = 0
        for j, r in enumerate(self.fr.itertuples()):
            ii = rows[r.storm_id]
            p, g, ins = position(lat[ii], lon[ii], r.lat_c, r.lon_c)
            gpad[j, :len(ii)], mpad[j, :len(ii)] = g, True
            row.append(ii); pos.append(p); inside.append(ins)
            self.sl.append(torch.arange(k, k + len(ii), device=dev))
            k += len(ii)
        self.rows = [torch.from_numpy(r).to(dev) for r in row]
        self.row_np = row
        self.pos, self.inside = torch.from_numpy(np.concatenate(pos)).to(dev), torch.from_numpy(np.concatenate(inside)).to(dev)
        self.gpad, self.mpad = torch.from_numpy(gpad).to(dev), torch.from_numpy(mpad).to(dev)
        self.latc = torch.tensor((self.fr.lat_c.to_numpy() / 30).astype(np.float32)).to(dev)
        self.T = torch.from_numpy(self.t).to(dev)
        lag0 = self.fr.lag.to_numpy() == 0
        print(f"{nf} pictures of {self.fr.storm_id.nunique()} storms; share of pairs inside the forecast-time picture: "
              f"{np.mean(np.concatenate([i for i, l in zip(inside, lag0) if l])):.2f}", flush=True)


def fit_uni(U, x, frames_tr, seed, epochs, mode, pre=None, val=None):
    """mode: frozen (pre = precomputed (gvec per picture, loc per row)), e2e (encoder trained, 2000-2015 start), scratch."""
    dev = U.dev
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = None if mode == "frozen" else N.encoder(pretrained=mode == "e2e")
    net = Unified(x.shape[1], enc).to(dev)
    head = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    groups = [{"params": head, "lr": LR}]
    if enc is not None:
        groups.append({"params": net.enc.parameters(), "lr": LR_ENC if mode == "e2e" else LR})
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    xt = torch.from_numpy(x).to(dev)

    def forward(fs):
        ft = torch.as_tensor(fs, device=dev)
        k = torch.cat([U.sl[f] for f in fs])
        r = torch.cat([U.rows[f] for f in fs])
        fi = torch.cat([torch.full((len(U.sl[f]),), j, device=dev) for j, f in enumerate(fs)])
        if enc is None:
            gvec, loc = pre[0][ft], pre[1][k]
        else:
            fmap, gvec = net.features(N.norm(U.X[ft]), U.latc[ft])
            loc = sample(fmap, U.gpad[ft], U.mpad[ft])
        return net(gvec, fi, loc, xt[r], U.pos[k], U.inside[k]), r

    def predict(fs):
        net.eval()
        with torch.no_grad():
            return np.concatenate([forward(fs[b:b + 16])[0].cpu().numpy() for b in range(0, len(fs), 16)])

    curve = []
    for ep in range(epochs):
        net.train()
        if mode == "e2e":
            net.enc.eval()                                # pretrained BatchNorm statistics stay fixed (batches are 8 pictures)
        o = rng.permutation(frames_tr)
        for b in range(0, len(o), FRAME_BATCH):
            out, r = forward(o[b:b + FRAME_BATCH])
            loss = F.mse_loss(out, U.T[r])
            opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            ii = np.concatenate([U.row_np[f] for f in val])
            curve.append(float(np.mean((predict(val) - U.t[ii]) ** 2)))
    return predict, curve


def precompute(U):
    enc = N.encoder().to(N.DEV).eval()
    with torch.no_grad():
        gv, loc = [], []
        for b in range(0, len(U.X), 32):
            f, pooled, h, _ = N.encode(enc, N.norm(U.X[b:b + 32].to(N.DEV)), U.latc[b:b + 32].to(N.DEV))
            gv.append(torch.cat([pooled, h], 1).to(U.dev)); loc.append(sample(f.to(U.dev), U.gpad[b:b + 32], U.mpad[b:b + 32]))
    return torch.cat(gv), torch.cat(loc)


def run_uni(name, seeds):
    mode = name.replace("nn_unified_", "")
    U = UniData("cpu" if mode == "frozen" else N.DEV)       # frozen: features are precomputed, the rest is a small MLP
    pre = precompute(U) if mode == "frozen" else None
    storms = sorted(set(U.sid))
    fsid, lag = U.fr.storm_id.to_numpy(), U.fr.lag.to_numpy()
    done = load_done(name)
    eps = {} if mode == "frozen" else json.loads((OUT / "nn_unified_frozen_epochs.json").read_text())
    for h in storms:
        if h in done:
            continue
        t0 = time.time()
        tr_s = [s for s in storms if s != h]
        inner_val = set(tr_s[::5])
        f_all = np.flatnonzero(fsid != h)
        f_test = np.flatnonzero((fsid == h) & (lag == 0))
        train = np.flatnonzero(U.sid != h)
        best = np.nan
        if mode == "frozen":
            f_iv = np.flatnonzero(np.isin(fsid, list(inner_val)) & (lag == 0))
            f_it = np.flatnonzero((fsid != h) & ~np.isin(fsid, list(inner_val)))
            it = np.flatnonzero((U.sid != h) & ~np.isin(U.sid, list(inner_val)))
            x = np.c_[standardise(U.raw, it), U.flags]
            _, curve = fit_uni(U, x, f_it, 0, UNI_MAX, mode, pre, f_iv)
            ep, best = int(np.argmin(smooth(curve))) + 1, min(curve)
        else:
            ep = eps[h] if mode == "e2e" else min(2 * eps[h], UNI_MAX)      # from scratch: twice as long (fixed in advance)
        x = np.c_[standardise(U.raw, train), U.flags]
        p = []
        for s in range(seeds):
            predict, _ = fit_uni(U, x, f_all, s, ep, mode, pre)
            p.append(inv(predict(f_test)))
        save_fold(name, h, U.d.fips.to_numpy()[U.row_np[f_test[0]]], np.mean(p, 0), ep, best)
        print(f"{name} {h}: epochs {ep}, inner loss {best:.3f}, {time.time() - t0:.0f} s", flush=True)
    if mode == "frozen":
        r = pd.read_parquet(OUT / f"{name}.parquet").drop_duplicates("storm_id")
        (OUT / "nn_unified_frozen_epochs.json").write_text(json.dumps(dict(zip(r.storm_id, r.epochs.astype(int).tolist()))))


# ------------------------------------------------------------------ bookkeeping, scoring

def load_done(name):
    f = OUT / f"{name}.parquet"
    return set(pd.read_parquet(f).storm_id) if f.exists() else set()


def save_fold(name, h, fips, p, ep, inner):
    f = OUT / f"{name}.parquet"
    new = pd.DataFrame({"storm_id": h, "fips": fips, "pred": p, "epochs": ep, "inner_loss": inner})
    pd.concat([pd.read_parquet(f), new] if f.exists() else [new], ignore_index=True).to_parquet(f, index=False)


def point(y, p, naive, w):
    k = int((y > 0.2).sum())
    o = np.argsort(-p, kind="stable")[:k]
    s = y[o] > 0.2
    return np.array([100 * (1 - np.sum(w * np.abs(p - y)) / np.sum(w * np.abs(naive - y))), 100 * w[o][s].sum() / w[o].sum()])


def score():
    d = pd.read_parquet(HERE / "data/table.parquet", columns=["storm_id", "fips", "y", "w", "naive"])
    hp = pd.read_parquet(HERE / "data/headline_pred.parquet")
    assert (hp.storm_id.values == d.storm_id.values).all() and (hp.fips.values == d.fips.values).all()
    y, w, nv = d.y.to_numpy(), d.w.to_numpy(float), d.naive.to_numpy()
    P = {"XGBoost weather only (poster)": hp.weather.to_numpy(), "XGBoost two-stage = StormSight (poster)": hp.stormsight.to_numpy()}
    out = d[["storm_id", "fips"]].copy()
    info = {}
    for m in MODELS:
        f = OUT / f"{m}.parquet"
        if not f.exists():
            continue
        r = pd.read_parquet(f)
        q = d[["storm_id", "fips"]].merge(r, on=["storm_id", "fips"], how="left", validate="one_to_one")
        if q.pred.isna().any():
            print(f"{m}: {q[q.pred.isna()].storm_id.nunique()} storms not finished, skipped")
            continue
        out[m] = P[m] = q.pred.to_numpy()
        info[m] = (r.drop_duplicates("storm_id").epochs.median(), )
    out.to_parquet(HERE / "results/pred_unified_nn.parquet", index=False)
    sid = d.storm_id.to_numpy()
    idx = [np.flatnonzero(sid == s) for s in sorted(set(sid))]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))]) for _ in range(1000)]
    ref_s, ref_w = P["XGBoost two-stage = StormSight (poster)"], P["XGBoost weather only (poster)"]
    rows = []
    for m, p in P.items():
        a = point(y, p, nv, w)
        r = dict(model=m, error_removed=a[0], hit_rate=a[1], mae_per_100=100 * np.average(np.abs(p - y), weights=w))
        for tag, ref in (("stormsight", ref_s), ("weather", ref_w)):
            dd = np.array([point(y[i], p[i], nv[i], w[i]) - point(y[i], ref[i], nv[i], w[i]) for i in draws])
            lo, hi = np.percentile(dd, [2.5, 97.5], axis=0)
            b = a - point(y, ref, nv, w)
            r.update({f"removed_vs_{tag}": b[0], f"removed_vs_{tag}_lo": lo[0], f"removed_vs_{tag}_hi": hi[0],
                      f"hit_vs_{tag}": b[1], f"hit_vs_{tag}_lo": lo[1], f"hit_vs_{tag}_hi": hi[1]})
        mae = lambda q, i: np.average(np.abs(q[i] - y[i]), weights=w[i])
        r["storms_better_than_stormsight"] = int(sum(mae(p, i) < mae(ref_s, i) for i in idx))
        r["storms_better_than_weather"] = int(sum(mae(p, i) < mae(ref_w, i) for i in idx))
        r["median_epochs"] = info.get(m, (np.nan,))[0]
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(HERE / "results/unified_nn_scores.csv", index=False)
    pd.set_option("display.width", 250)
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    what = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    if what == "score":
        score()
    elif what in ("nn_weather", "nn_twostage"):
        run_tab(what, n)
    else:
        run_uni(what, n)
