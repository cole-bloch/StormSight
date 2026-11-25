"""A CNN that draws a light-loss map for a storm from honest forecast and land maps.

For each storm, a window of the 3 km HRRR grid around its lit cells is turned into a stack of
maps (all known before the storm):
    forecast   NHC chance of 34 / 50 / 64 kt winds, distance to the forecast track, forecast peak wind
    the place  normal night brightness and a lit-cell mask, tree cover, heavily treed roadsides,
               road density (year before the storm)
    the county ordinary-day outage history (average outage, share of days with more than 1% out) and
               population density, painted onto the lit cells of each county
A small U-Net reads the stack and draws the share of light lost in every cell. It is trained on
random 64 x 64 patches and scored only on lit cells that have a night-light measurement.

Folds keep whole storms together (five groups). To give the county model honest night-light
predictions for its training storms, each outer fold also trains four inner CNNs that never see
the held-out storms (see cnn/nightlight_model.py).

    .venv/bin/python cnn/nightlight_cnn.py [--epochs 12]
Outputs in data/processed/cnn/nightlights/: cell_pred_cnn.parquet, county_inner_cnn.parquet,
cnn_history.csv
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from nightlight_model import CELLS, GRID_W, NL, folds, to_county

CNN_DIR = op.PROC / "cnn"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PATCH, PAD = 64, 24
CH = ["p34", "p50", "p64", "track", "vmax", "lit", "log_base", "tcc", "road_dense", "road_share",
      "h_mean", "h_days_1", "log_pop_density"]


def storm_stack(sid, cells):
    """(channels, H, W) inputs, target, weight and the window's cell indices for one storm."""
    r, c = cells.cell.values // GRID_W, cells.cell.values % GRID_W
    r0, r1 = max(r.min() - PAD, 0), min(r.max() + PAD + 1, 1059)
    c0, c1 = max(c.min() - PAD, 0), min(c.max() + PAD + 1, GRID_W)
    H, W = r1 - r0, c1 - c0
    x = np.zeros((len(CH), H, W), np.float32)
    with np.load(CNN_DIR / f"fcmaps/{sid}.npz") as z:
        x[0] = np.nan_to_num(z["p34"][r0:r1, c0:c1]) / 100
        x[1] = np.nan_to_num(z["p50"][r0:r1, c0:c1]) / 100
        x[2] = np.nan_to_num(z["p64"][r0:r1, c0:c1]) / 100
        x[3] = np.clip(np.nan_to_num(z["track_km"][r0:r1, c0:c1], nan=1000) / 500, 0, 2)
        x[4] = np.nan_to_num(z["vmax_kt"][r0:r1, c0:c1]) / 100
    rr, cc = r - r0, c - c0
    x[5, rr, cc] = 1
    x[6, rr, cc] = (cells.log_base.values - 1) / 1.5
    x[7, rr, cc] = np.nan_to_num(cells.tcc.values) / 100
    x[8, rr, cc] = np.nan_to_num(cells.road_dense.values)
    x[9, rr, cc] = np.clip(np.nan_to_num(cells.road_share.values) * 3, 0, 1)
    x[10, rr, cc] = np.log10(np.nan_to_num(cells.h_mean.values) + 1e-3) / 3 + 1
    x[11, rr, cc] = np.nan_to_num(cells.h_days_1.values) * 5
    x[12, rr, cc] = np.nan_to_num(cells.log_pop_density.values) / 3
    y = np.zeros((H, W), np.float32)
    w = np.zeros((H, W), np.float32)
    y[rr, cc] = cells.loss.values
    w[rr, cc] = np.sqrt(cells.base.values)
    return {"x": x, "y": y, "w": w, "rr": rr, "cc": cc}


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    def __init__(self, cin=len(CH), w=24):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, w), block(w, 2 * w), block(2 * w, 4 * w)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * w, 2 * w, 2, 2), block(4 * w, 2 * w)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * w, w, 2, 2), block(2 * w, w)
        self.out = nn.Conv2d(w, 1, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % 4, (-W) % 4
        x = F.pad(x, (0, pw, 0, ph))
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        y = self.d2(torch.cat([self.u2(c), b], 1))
        y = self.d1(torch.cat([self.u1(y), a], 1))
        return self.out(y)[:, 0, :H, :W]


def patches(stacks, n, rng):
    """n random 64 x 64 patches, each containing lit cells."""
    xs, ys, ws = [], [], []
    keys = list(stacks)
    while len(xs) < n:
        s = stacks[keys[rng.integers(len(keys))]]
        H, W = s["y"].shape
        i = rng.integers(len(s["rr"]))
        r = int(np.clip(s["rr"][i] - rng.integers(PATCH), 0, max(H - PATCH, 0)))
        c = int(np.clip(s["cc"][i] - rng.integers(PATCH), 0, max(W - PATCH, 0)))
        x = s["x"][:, r:r + PATCH, c:c + PATCH]
        if x.shape[1] < PATCH or x.shape[2] < PATCH:
            continue
        xs.append(x); ys.append(s["y"][r:r + PATCH, c:c + PATCH]); ws.append(s["w"][r:r + PATCH, c:c + PATCH])
    t = lambda a: torch.from_numpy(np.stack(a)).to(DEV)
    return t(xs), t(ys), t(ws)


def train(stacks, epochs, seed=0, steps=150, batch=16):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SmallUNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * steps)
    hist = []
    for ep in range(epochs):
        net.train()
        tot = 0.0
        for _ in range(steps):
            x, y, w = patches(stacks, batch, rng)
            if rng.random() < 0.5:
                x, y, w = x.flip(-1), y.flip(-1), w.flip(-1)
            p = torch.sigmoid(net(x))
            loss = (w * (p - y) ** 2).sum() / w.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item()
        hist.append(tot / steps)
    return net.eval(), hist


@torch.no_grad()
def predict(net, s):
    p = torch.sigmoid(net(torch.from_numpy(s["x"][None]).to(DEV)))[0].cpu().numpy()
    return p[s["rr"], s["cc"]]


def main(epochs, train_on="all"):
    from nightlight_model import trusted_storms
    t = pd.read_parquet(CELLS)
    storms = sorted(t.storm_id.unique())
    keep = trusted_storms(train_on, storms)
    tag = "cnn" if train_on == "all" else f"cnn_{train_on}"
    print(f"training on {len(keep)} of {len(storms)} storms ({train_on})", flush=True)
    print(f"building map stacks for {len(storms)} storms", flush=True)
    cells = {s: g.reset_index(drop=True) for s, g in t.groupby("storm_id")}
    stacks = {s: storm_stack(s, cells[s]) for s in storms}
    outer = folds(storms, salt="outer")
    preds, inner, hist = [], [], []
    for k in range(5):
        t0 = time.time()
        test = [s for s in storms if outer[s] == k]
        train_s = [s for s in storms if outer[s] != k]
        net, h = train({s: stacks[s] for s in train_s if s in keep}, epochs, seed=k)
        hist += [{"fold": k, "inner": -1, "epoch": e, "loss": v} for e, v in enumerate(h)]
        for s in test:
            c = cells[s]
            preds.append(c[["storm_id", "fips", "cell", "base", "loss"]].assign(pred=predict(net, stacks[s])))
        # inner CNNs: predictions for the training storms made without the held-out fold
        inn = folds(train_s, k=4, salt=f"inner{k}")
        inner_rows = []
        for j in range(4):
            fit_s = [s for s in train_s if inn[s] != j and s in keep]
            net_j, h = train({s: stacks[s] for s in fit_s}, epochs, seed=100 + 10 * k + j)
            hist += [{"fold": k, "inner": j, "epoch": e, "loss": v} for e, v in enumerate(h)]
            for s in train_s:
                if inn[s] == j:
                    c = cells[s]
                    inner_rows.append(to_county(c, predict(net_j, stacks[s])))
        ic = pd.concat(inner_rows)
        for s in test:
            inner.append(ic.assign(held_out=s))
        print(f"fold {k}: {len(test)} test storms, {time.time() - t0:.0f} s", flush=True)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(NL / f"cell_pred_{tag}.parquet", index=False)
    pd.concat(inner, ignore_index=True).to_parquet(NL / f"county_inner_{tag}.parquet", index=False)
    pd.DataFrame(hist).to_csv(NL / f"{tag}_history.csv", index=False)
    from scipy.stats import spearmanr
    rho = [spearmanr(g.loss, g.pred).statistic for _, g in pred.groupby("storm_id") if len(g) > 50]
    print(f"cell level: mean within-storm Spearman {np.nanmean(rho):.3f} over {len(rho)} storms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--train-on", choices=["all", "agree", "hurricane"], default="all")
    a = ap.parse_args()
    main(a.epochs, a.train_on)
