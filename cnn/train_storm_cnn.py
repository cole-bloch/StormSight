"""A CNN that predicts each county's peak outage share from a map of the storm around it.

Two modes:
    --mode forecast  HONEST. The map is what the National Hurricane Center published about 36 h
                     before landfall (cnn/forecast_features.py): chances of >= 34 / 50 / 64 kt
                     winds, distance to the forecast track and the forecast peak wind; the tabular
                     vector is the honest feature set F (forecast track, NHC, county, soil).
    --mode hrrr      AFTER THE FACT (an upper bound). The map is the HRRR weather that actually
                     happened, and the tabular vector includes best-track features.

Input for one county-storm pair:
    an image: a 48 x 48 window of the HRRR grid (3 km cells, so about 144 km across) centred on the
        county, with six channels: peak gust, peak 10 m wind, total rain, hours with gusts >= 20 m/s,
        hours with gusts >= 30 m/s, and a mask marking which cells are inside the county;
    a vector of the county's tabular features (storm-track features A, the extra county and
        county-storm features, and image-embedding principal components if given).
The image goes through a small convolutional network; its output is joined with the tabular
vector and a small fully connected head predicts log10(peak_frac + 0.001), trained with L1 loss.

Evaluation is leave-one-storm-out, exactly like the XGBoost comparison: for each of the 46 storms
the network is trained from scratch on the other 45 and scored on the held-out storm. Feature
scaling uses training-fold statistics only. Three seeds are averaged per fold.

Outputs in data/processed/cnn/storm_cnn/: predictions.parquet (every pair, out-of-fold),
per_storm.parquet, patches.npz (cached inputs), and model_<storm>.pt for a few storms used in
the figures.

    .venv/bin/python cnn/train_storm_cnn.py [--epochs 25] [--seeds 3] [--emb pretext]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from build_table import FEAT_A
from evaluate import (add_pcs, county_embeddings, hrrr_pixels, load_extras, EXPOSURE, EXTRA_COUNTY,
                      EXTRA_STORM, HRRR_FEATS)
from forecast_features import FC_FEATS, FC_NHC

CNN = op.PROC / "cnn"
OUT = CNN / "storm_cnn"
P = 48
MODES = {"hrrr": (CNN / "hrrr", ["max_gust", "max_wind10", "rain_total", "hours_gust20", "hours_gust30"],
                  np.array([40.0, 30.0, 300.0, 48.0, 24.0], np.float32)),
         "forecast": (CNN / "fcmaps", ["p34", "p50", "p64", "track_km", "vmax_kt"],
                      np.array([100.0, 100.0, 100.0, 500.0, 120.0], np.float32))}
MODE = "hrrr"
CHANNELS = MODES[MODE][1]
EPS = 1e-3
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
SAVE_MODELS_FOR = {"AL092022", "AL092024", "AL092021", "AL142018"}     # Ian, Helene, Ida, Michael


def build_patches(d):
    src, channels, scale = MODES[MODE]
    path = OUT / f"patches_{MODE}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=True)
        if len(z["key"]) == len(d):
            return z["x"]
    grid = np.load(CNN / "hrrr/grid.npz")
    ny, nx = grid["lat"].shape
    pix = hrrr_pixels(d)
    x = np.zeros((len(d), len(channels) + 1, P, P), np.float16)
    for sid, g in d.groupby("storm_id"):
        z = np.load(src / f"{sid}.npz")
        maps = np.stack([np.nan_to_num(z[c].astype(np.float32)) / s for c, s in zip(channels, scale)])
        if MODE == "forecast":                          # distance: far = 1, then flip so near = high
            maps[3] = 1 - np.clip(maps[3], 0, 1)
        maps = np.pad(maps, ((0, 0), (P, P), (P, P)))
        for i, f in zip(g.index, g.fips):
            iy, ix = np.unravel_index(pix[f], (ny, nx))
            cy, cx = int(np.median(iy)), int(np.median(ix))
            win = maps[:, cy + P - P // 2: cy + P + P // 2, cx + P - P // 2: cx + P + P // 2]
            mask = np.zeros((P, P), np.float32)
            yy, xx = iy - cy + P // 2, ix - cx + P // 2
            ok = (yy >= 0) & (yy < P) & (xx >= 0) & (xx < P)
            mask[yy[ok], xx[ok]] = 1
            x[i] = np.concatenate([win, mask[None]])
    np.savez_compressed(path, x=x, key=(d.storm_id + "_" + d.fips).values)
    return x


class StormCNN(nn.Module):
    def __init__(self, n_tab, in_ch=len(CHANNELS) + 1, width=32):
        super().__init__()

        def conv(ci, co):
            return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(inplace=True))
        self.features = nn.Sequential(conv(in_ch, width), conv(width, width), nn.MaxPool2d(2),      # 24
                                      conv(width, 2 * width), conv(2 * width, 2 * width), nn.MaxPool2d(2),  # 12
                                      conv(2 * width, 4 * width), nn.MaxPool2d(2),                  # 6
                                      conv(4 * width, 4 * width))
        self.tab = nn.Sequential(nn.Linear(n_tab, 64), nn.ReLU(inplace=True), nn.Dropout(0.1))
        self.head = nn.Sequential(nn.Linear(4 * width + 64, 64), nn.ReLU(inplace=True), nn.Dropout(0.2),
                                  nn.Linear(64, 1))

    def forward(self, img, tab):
        f = self.features(img).mean((2, 3))
        return self.head(torch.cat([f, self.tab(tab)], 1)).squeeze(1)


def fit_one(xi_tr, xt_tr, y_tr, xi_te, xt_te, epochs, seed, batch=128, lr=2e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = StormCNN(xt_tr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    steps = epochs * int(np.ceil(len(y_tr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    Xi, Xt, Y = (torch.from_numpy(a).to(DEV) for a in (xi_tr.astype(np.float32), xt_tr, y_tr))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Y), device=DEV)
        for s in range(0, len(Y), batch):
            b = perm[s:s + batch]
            img = Xi[b]
            if np.random.rand() < 0.5:                      # storms can come from any side: flip
                img = img.flip(3)
            loss = F.l1_loss(net(img, Xt[b]), Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
    net.eval()
    with torch.no_grad():
        p = net(torch.from_numpy(xi_te.astype(np.float32)).to(DEV), torch.from_numpy(xt_te).to(DEV))
    return p.cpu().numpy(), net


def tab_matrix(train, test, cols):
    med = train[cols].median()
    a, b = train[cols].fillna(med), test[cols].fillna(med)
    mu, sd = a.mean(), a.std().replace(0, 1)
    return ((a - mu) / sd).to_numpy(np.float32), ((b - mu) / sd).to_numpy(np.float32)


def main(epochs, seeds, emb_name, tag):
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra_cols = load_extras(d)
    d = d.reset_index(drop=True)
    embs = {emb_name: county_embeddings(emb_name)} if emb_name else {}
    if emb_name:
        d = d[d.fips.isin(embs[emb_name].index)].reset_index(drop=True)
    x_img = build_patches(d) if not emb_name else None
    if x_img is None:
        full = pd.read_parquet(op.PROC / "modeling_table.parquet")
        full, _ = load_extras(full)
        full = full.reset_index(drop=True)
        xi_all = build_patches(full)
        pos = pd.Series(np.arange(len(full)), index=full.storm_id + "_" + full.fips)
        x_img = xi_all[pos.loc[d.storm_id + "_" + d.fips].to_numpy()]
    y = np.log10(d.y.to_numpy() + EPS).astype(np.float32)
    if MODE == "forecast":
        cols = FC_FEATS + EXPOSURE + FC_NHC + ["fc_soil_moisture"] + EXTRA_COUNTY
    else:
        cols = FEAT_A + HRRR_FEATS + EXTRA_COUNTY + EXTRA_STORM
    print(f"{len(d):,} pairs, {d.storm_id.nunique()} storms, {len(cols)} tabular features"
          f"{' + ' + emb_name + ' PCs' if emb_name else ''}; device {DEV}", flush=True)
    preds = np.full(len(d), np.nan)
    rows, t0 = [], time.time()
    for n, held in enumerate(sorted(d.storm_id.unique()), 1):
        tr, te = d.index[d.storm_id != held], d.index[d.storm_id == held]
        train, test = d.loc[tr], d.loc[te]
        fcols = cols
        if emb_name:
            train, test, pcs = add_pcs(train, test, embs[emb_name], emb_name)
            fcols = cols + pcs
        xt_tr, xt_te = tab_matrix(train, test, fcols)
        ps = []
        for s in range(seeds):
            p, net = fit_one(x_img[tr], xt_tr, y[tr], x_img[te], xt_te, epochs, seed=s)
            ps.append(p)
            if s == 0 and held in SAVE_MODELS_FOR and not emb_name:
                torch.save({"model": net.state_dict(), "n_tab": xt_tr.shape[1], "cols": fcols, "mode": MODE},
                           OUT / f"model_{MODE}_{held}.pt")
        preds[te] = np.clip(10 ** np.mean(ps, 0) - EPS, 0, 1)
        yt = d.y.to_numpy()[te]
        rho = spearmanr(yt, preds[te]).statistic if len(np.unique(yt)) > 1 and len(te) >= 5 else np.nan
        rows.append({"held_out": held, "features": f"CNN{tag}", "n_test": len(te),
                     "mae": np.abs(yt - preds[te]).mean(), "spearman": rho})
        print(f"[{n}/{d.storm_id.nunique()}] {held} {d.loc[te[0], 'name']}: MAE {rows[-1]['mae']:.3f}, "
              f"rho {rho:.2f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    out = d[["storm_id", "fips", "name", "year", "y"]].assign(pred=preds)
    out.to_parquet(OUT / f"predictions{tag}.parquet", index=False)
    per = pd.DataFrame(rows)
    per.to_parquet(OUT / f"per_storm{tag}.parquet", index=False)
    print(f"mean over storms: MAE {per.mae.mean():.4f}, Spearman {per.spearman.mean():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--emb", choices=["ssl4eo", "pretext"], default=None)
    ap.add_argument("--mode", choices=list(MODES), default="hrrr")
    a = ap.parse_args()
    MODE = a.mode
    CHANNELS = MODES[MODE][1]
    main(a.epochs, a.seeds, a.emb, f"_{MODE}" + ("" if not a.emb else f"+{a.emb.upper()}"))
