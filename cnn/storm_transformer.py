"""A transformer that reads a whole storm at once: every county is a token, and counties attend
to each other.

XGBoost predicts each county on its own. A storm, though, is one connected event, and what happens
in a county may depend on its neighbours and on the storm as a whole: whether the strongest forecast
winds are just next door, how many tree-heavy, fragile counties lie in the path together, or how
large the threatened area is. A transformer's self-attention lets every county look at every other
county in the same storm before making its prediction.

Each county token is built from
    the honest county features of model F plus the ordinary-day outage history (standardised on the
    training storms; missing values become 0 with a "missing" flag),
    its position relative to the storm's centre of threat (Fourier features of east/north distance),
    optionally the 16 principal components of a ViT's Sentinel-2 descriptions (fitted on training
    storms only), and
    optionally a small CNN's description of the forecast wind maps in a 96 km window around it.
Tokens pass through 3 transformer layers (4 attention heads, width 64) and a head predicts
log10(share out + 0.001), the same target as XGBoost.

Training is leave-one-storm-out like everything else. Inside each fold, 5 of the 45 training
storms are held aside to decide when to stop training, so the held-out storm never influences
anything. Each prediction averages 3 seeds. Variants:
    attn       the full model
    noattn     the same model with attention switched off (each county alone): shows whether
               looking at the other counties is what helps
    attn+map   the full model plus the forecast-map CNN
    attn+vit   the full model plus ViT satellite descriptions

    .venv/bin/python cnn/storm_transformer.py --stage data          (no PyTorch)
    .venv/bin/python cnn/storm_transformer.py --stage train --variant attn
    .venv/bin/python cnn/storm_transformer.py --stage score          (no PyTorch)
Outputs in data/processed/cnn/transformer/
"""
import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

CNN = op.PROC / "cnn"
OUT = CNN / "transformer"
EPS = 1e-3
WIN = 32                                     # 32 HRRR cells, about 96 km
MAP_CH = ["p34", "p50", "p64", "track_km", "vmax_kt"]


# ------------------------------------------------------------------ data (no PyTorch)

def stage_data():
    from evaluate import feature_sets, load_extras
    from history_features import HIST
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    d = d.merge(pd.read_parquet(CNN / "history_storm_county.parquet")[["storm_id", "fips"] + HIST],
                on=["storm_id", "fips"], how="left")
    feats = feature_sets(extra, {})["F"]["feats"] + HIST
    cty = op.load_counties().to_crs(4326)
    pts = cty.geometry.representative_point()
    d = d.merge(pd.DataFrame({"fips": cty.fips, "lat": pts.y.values, "lon": pts.x.values}), on="fips")
    d["target"] = np.log10(d.y + EPS)
    d[["storm_id", "fips", "y", "target", "lat", "lon"] + feats].to_parquet(OUT / "table.parquet", index=False)
    (OUT / "feats.txt").write_text("\n".join(feats))
    # forecast-map windows around every county, from the honest forecast maps
    from scipy.spatial import cKDTree
    g = np.load(CNN / "hrrr/grid.npz")
    glat, glon = g["lat"], g["lon"]
    glon = np.where(glon > 180, glon - 360, glon)
    c = np.cos(np.radians(32))
    _, idx = cKDTree(np.c_[glat.ravel(), glon.ravel() * c]).query(np.c_[d.lat, d.lon * c])
    r, cc = np.unravel_index(idx, glat.shape)
    maps = np.zeros((len(d), len(MAP_CH), WIN, WIN), np.float16)
    for sid, rows in d.groupby("storm_id").indices.items():
        with np.load(CNN / f"fcmaps/{sid}.npz") as z:
            stack = np.stack([np.nan_to_num(z[k], nan=(1000 if k == "track_km" else 0)) for k in MAP_CH])
        stack = np.pad(stack, ((0, 0), (WIN, WIN), (WIN, WIN)), mode="edge")
        for i in rows:
            r0, c0 = r[i] + WIN - WIN // 2, cc[i] + WIN - WIN // 2
            maps[i] = stack[:, r0:r0 + WIN, c0:c0 + WIN]
    scale = np.array([100, 100, 100, 500, 100], np.float32)[None, :, None, None]
    maps = np.clip(maps.astype(np.float32) / scale, 0, 2).astype(np.float16)
    np.save(OUT / "maps.npy", maps)
    print(f"{len(d):,} county tokens in {d.storm_id.nunique()} storms, {len(feats)} features; maps {maps.shape}")


# ------------------------------------------------------------------ model (PyTorch)

def build_model(n_in, use_map, n_vit, attention):
    import torch
    import torch.nn as nn

    class MapEncoder(nn.Module):
        def __init__(self, cin=len(MAP_CH), w=16, out=64):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                                     nn.Conv2d(w, 2 * w, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
                                     nn.Conv2d(2 * w, 2 * w, 3, padding=1), nn.GELU(),
                                     nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2 * w, out))

        def forward(self, x):
            return self.net(x)

    class StormTransformer(nn.Module):
        def __init__(self, dim=64, layers=3, heads=4):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(n_in + n_vit + 16, dim), nn.GELU(), nn.Linear(dim, dim))
            self.map = MapEncoder(out=dim) if use_map else None
            self.attention = attention
            layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers)
            self.mlp = nn.Sequential(*[nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU())
                                       for _ in range(layers)])
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

        def forward(self, x, pos, maps=None):          # x: (1, n, f), pos: (1, n, 16), maps: (n, c, W, W)
            h = self.inp(torch.cat([x, pos], -1))
            if self.map is not None:
                h = h + self.map(maps)[None]
            h = self.enc(h) if self.attention else h + self.mlp(h)
            return self.head(h)[..., 0]
    return StormTransformer()


def fourier_pos(lat, lon, w):
    """Position relative to the storm's centre of threat (weighted by forecast 34 kt chance), in
    Fourier features of east / north distance at several scales."""
    w = w + 1e-3
    clat, clon = np.average(lat, weights=w), np.average(lon, weights=w)
    e = (lon - clon) * 111 * np.cos(np.radians(clat)) / 100
    n = (lat - clat) * 111 / 100
    f = []
    for s in (0.5, 1, 2, 4):
        f += [np.sin(e / s), np.cos(e / s), np.sin(n / s), np.cos(n / s)]
    return np.stack(f, 1).astype(np.float32)


def prepare(t, feats, train_storms):
    """Standardise features on the training storms; returns per-storm arrays."""
    X = t[feats].to_numpy(np.float64)
    tr = t.storm_id.isin(train_storms).to_numpy()
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-6
    Z = (X - mu) / sd
    miss = np.isnan(Z)
    Z = np.clip(np.nan_to_num(Z), -5, 5)
    keep_miss = miss[tr].any(0)
    Z = np.concatenate([Z, miss[:, keep_miss]], 1).astype(np.float32)
    out = {}
    for sid, rows in t.groupby("storm_id").indices.items():
        g = t.iloc[rows]
        out[sid] = {"rows": rows, "x": Z[rows], "pos": fourier_pos(g.lat.values, g.lon.values, np.nan_to_num(g.fc_p34.values)),
                    "y": g.target.to_numpy(np.float32)}
    return out, Z.shape[1]


def train_fold(data, n_in, train_storms, val_storms, variant, seed, maps, epochs=60, dev="cpu"):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    use_map, attention = "map" in variant, variant != "noattn"
    net = build_model(n_in, use_map, 0, attention).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    T = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(dev)

    def run(sid, train):
        s = data[sid]
        x, pos, y = s["x"], s["pos"], s["y"]
        m = maps[s["rows"]].astype(np.float32) if use_map else None
        if train:                                          # drop 15% of the counties, add a little noise
            keep = rng.random(len(y)) > 0.15
            x, pos, y = x[keep], pos[keep], y[keep]
            m = m[keep] if m is not None else None
            x = x + rng.normal(0, 0.05, x.shape).astype(np.float32)
        p = net(T(x)[None], T(pos)[None], T(m) if m is not None else None)[0]
        return p, T(y)

    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        for sid in rng.permutation(train_storms):
            p, y = run(sid, True)
            loss = torch.nn.functional.smooth_l1_loss(p, y, beta=0.5)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = np.mean([torch.nn.functional.smooth_l1_loss(*run(s, False), beta=0.5).item() for s in val_storms])
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t_.detach().clone() for k, t_ in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, run


def stage_train(variant, seeds=3, vit_model=None, seed_offset=0):
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.read_parquet(OUT / "table.parquet")
    feats = (OUT / "feats.txt").read_text().split("\n")
    maps = np.load(OUT / "maps.npy") if "map" in variant else None
    vit = None
    if "vit" in variant:                                   # county mean of the ViT tile descriptions
        e = np.load(CNN / f"emb_{vit_model}.npz", allow_pickle=True)
        df = pd.DataFrame(e["emb"]).assign(fips=e["fips"]).groupby("fips").mean()
        vit = df.reindex(t.fips.values).fillna(0).to_numpy(np.float32)
    storms = sorted(t.storm_id.unique())
    tag = variant if "vit" not in variant else f"{variant}_{vit_model}"
    if seed_offset:
        tag += f"_rep{seed_offset}"
    rows = []
    t0 = time.time()
    for i, h in enumerate(storms):
        rest = [s for s in storms if s != h]
        val = [s for s in rest if zlib.crc32((h + s).encode()) % 9 == 0][:5] or rest[:5]
        fit = [s for s in rest if s not in val]
        data, n_in = prepare_with_vit(t, feats, fit, vit) if vit is not None else prepare(t, feats, fit)
        preds = []
        for sd in range(seeds):
            net, run = train_fold(data, n_in, fit, val, variant, 1000 * i + sd + seed_offset, maps)
            with torch.no_grad():
                preds.append(run(h, False)[0].numpy())
        p = np.mean(preds, 0)
        s = data[h]
        rows.append(pd.DataFrame({"storm_id": h, "fips": t.fips.values[s["rows"]], "y": t.y.values[s["rows"]],
                                  "pred": np.clip(10 ** p - EPS, 0, 1)}))
        print(f"{i + 1}/{len(storms)} {h}: {time.time() - t0:.0f} s", flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(OUT / f"pred_{tag}.parquet", index=False)


def prepare_with_vit(t, feats, train_storms, vit):
    """prepare() with 16 ViT principal components added (PCA fitted on training-storm counties)."""
    from sklearn.decomposition import PCA
    data, n_in = prepare(t, feats, train_storms)
    tr = t.storm_id.isin(train_storms).to_numpy()
    pca = PCA(16, random_state=0).fit(np.unique(vit[tr], axis=0))
    P = pca.transform(vit)
    P = ((P - P[tr].mean(0)) / (P[tr].std(0) + 1e-6)).astype(np.float32)
    for sid, s in data.items():
        s["x"] = np.concatenate([s["x"], P[s["rows"]]], 1)
    return data, n_in + 16


# ------------------------------------------------------------------ scoring (no PyTorch)

def stage_score():
    from scipy.stats import spearmanr
    xgb = pd.read_parquet(CNN / "history_eval_predictions.parquet").query("features == 'F+ORDINARY'")
    xgb = xgb[["storm_id", "fips", "pred"]].rename(columns={"pred": "xgb"})
    rows, per = [], []
    for f in sorted(OUT.glob("pred_*.parquet")):
        tag = f.stem[5:]
        p = pd.read_parquet(f).merge(xgb, on=["storm_id", "fips"])
        p["blend"] = 10 ** ((np.log10(p.pred + EPS) + np.log10(p.xgb + EPS)) / 2) - EPS
        for name, col in ((tag, "pred"), (f"{tag} + XGBoost average", "blend"), ("XGBoost F+history", "xgb")):
            for sid, g in p.groupby("storm_id"):
                per.append({"model": name, "storm_id": sid, "spearman": spearmanr(g.y, g[col]).statistic,
                            "mae": (g.y - g[col]).abs().mean()})
    per = pd.DataFrame(per).drop_duplicates(["model", "storm_id"])
    ref = per[per.model == "XGBoost F+history"].set_index("storm_id")
    rng = np.random.default_rng(0)
    for m, g in per.groupby("model"):
        g = g.set_index("storm_id")
        row = {"model": m, "spearman": g.spearman.mean(), "mae": g.mae.mean()}
        if m != "XGBoost F+history":
            for k in ("spearman", "mae"):
                diff = (g[k] - ref[k].reindex(g.index)).dropna().to_numpy()
                bs = rng.choice(diff, (4000, len(diff))).mean(1)
                row[f"{k}_diff"], row[f"{k}_lo"], row[f"{k}_hi"] = diff.mean(), *np.percentile(bs, [2.5, 97.5])
            row["storms_better"] = int((g.spearman - ref.spearman.reindex(g.index) > 0).sum())
        rows.append(row)
    s = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    s.to_csv(OUT / "summary.csv", index=False)
    per.to_parquet(OUT / "per_storm.parquet", index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["data", "train", "score"], required=True)
    ap.add_argument("--variant", default="attn", choices=["attn", "noattn", "attn+map", "attn+vit"])
    ap.add_argument("--vit", default="vit_dino")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=0, help="new random seeds, to check a result replicates")
    ap.add_argument("--dir", default=None, help="another folder under data/processed/cnn with its own table.parquet and "
                                                "feats.txt (e.g. the per-county-lead table of the overnight experiments)")
    a = ap.parse_args()
    if a.dir:
        OUT = CNN / a.dir
    if a.stage == "data":
        stage_data()
    elif a.stage == "train":
        stage_train(a.variant, a.seeds, a.vit, a.seed_offset)
    else:
        stage_score()
