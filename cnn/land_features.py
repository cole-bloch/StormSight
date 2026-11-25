"""Plain land measures from the U-Net, and whether they explain outages the forecast model misses.

Three questions, all honest (forecast-time information only):

  2. plain measures   Instead of the 16 abstract image summaries, turn each tile's predicted land
                      cover and tree height into a few numbers a person can read: share of trees,
                      tree height, share of tall trees, share of buildings, and above all how much of
                      the built-up area (where overhead lines run) sits within 30 m of trees.
  3. interactions     Trees only cause outages in strong wind, so multiply the tree measures by the
                      forecast chance of 50 / 64 kt winds, both for the county as a whole and tile by
                      tile (each tile weighted by the forecast probability at its own location).
  4. residual check   Do counties with more trees near buildings lose power more than the honest
                      model F predicted? Measured within each storm, then averaged over storms.

Land measures come from two sources:
    u_  the U-Net's own predictions on the Sentinel-2 tiles, which were all photographed before
        that county's first storm: the honest version
    m_  the ESA WorldCover 2021 / Meta canopy-height maps the U-Net was trained on. These were made
        after some of the storms (Michael 2018 flattened Panhandle forests), so they can leak
        storm damage backwards in time; they are kept only for comparison.

    .venv/bin/python cnn/land_features.py --stage tiles    (PyTorch: U-Net predictions per tile)
    .venv/bin/python cnn/land_features.py --stage eval     (XGBoost: residual check and LOSO tests)
The two stages run as separate processes because PyTorch and XGBoost crash when loaded together.

Outputs in data/processed/cnn/: land_tiles.parquet, land_county.parquet, land_storm_county.parquet,
land_residuals.csv, land_eval_summary.csv, land_eval_per_storm.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

CNN = op.PROC / "cnn"
TILES = CNN / "tiles"
NEAR_PX = 3                          # 3 pixels at 10 m = 30 m: a tree this close can reach a line
TALL_M = 10                          # trees at least 10 m tall
BAD_SCL = [0, 1, 3, 8, 9, 10]        # no data, saturated, cloud shadow, cloud (medium, high), cirrus
TREE, BUILT, WATER, CROP = 0, 4, 7, 3   # class indices in train_pretext.LC_CODES order (mangrove = 9)
LAND = ["tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall", "trees_near_built",
        "water_frac", "crop_frac"]


# ------------------------------------------------------------------ stage 1: per-tile measures

def tile_measures(lc, h, valid, F):
    """lc: (b,H,W) class index, h: (b,H,W) tree height in m, valid: (b,H,W) bool -> dict of (b,) arrays."""
    tree = ((lc == TREE) | (lc == 9)) & valid
    tall = tree & (h >= TALL_M)
    built = (lc == BUILT) & valid
    near = lambda m: F.max_pool2d(m.float()[:, None], 2 * NEAR_PX + 1, 1, NEAR_PX)[:, 0] > 0
    n = valid.sum((1, 2)).clamp(min=1).float()
    nb = built.sum((1, 2)).float()
    out = {
        "tree_frac": tree.sum((1, 2)) / n,
        "tree_h": (h * tree).sum((1, 2)) / tree.sum((1, 2)).clamp(min=1),
        "tall_frac": tall.sum((1, 2)) / n,
        "built_frac": nb / n,
        # share of built-up pixels with a tree within 30 m (0 when there are no buildings)
        "built_near_tree": (built & near(tree)).sum((1, 2)) / nb.clamp(min=1),
        "built_near_tall": (built & near(tall)).sum((1, 2)) / nb.clamp(min=1),
        # tree pixels within 30 m of buildings, as a share of the whole tile: trees that can hit lines
        "trees_near_built": (tree & near(built)).sum((1, 2)) / n,
        "water_frac": ((lc == WATER) & valid).sum((1, 2)) / n,
        "crop_frac": ((lc == CROP) & valid).sum((1, 2)) / n,
        "valid": valid.float().mean((1, 2)),
    }
    return {k: v.float().cpu().numpy() for k, v in out.items()}


def stage_tiles(batch=24):
    import torch
    import torch.nn.functional as F
    from train_pretext import DEV, LUT, UNet, normalise
    ck = torch.load(CNN / "pretext/best.pt", map_location="cpu")
    net = UNet(**ck["config"])
    net.load_state_dict(ck["model"])
    net = net.eval().to(DEV)
    lut = torch.from_numpy(LUT.astype(np.int64))
    idx = pd.read_parquet(TILES / "index.parquet").sort_values(["fips", "k"]).reset_index(drop=True)
    rows = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            r = idx.iloc[s:s + batch]
            zs = [np.load(TILES / f"{f}_{k}.npz") for f, k in zip(r.fips, r.k)]
            x = torch.from_numpy(np.stack([z["x"] for z in zs]).astype(np.float32)).to(DEV)
            scl = torch.from_numpy(np.stack([z["scl"] for z in zs]).astype(np.int64))
            valid = ~torch.isin(scl, torch.tensor(BAD_SCL))
            logits, chm = net(normalise(x))
            u = tile_measures(logits.argmax(1).cpu(), (chm.float().cpu() * 10).clamp(min=0), valid, F)
            # the map labels the U-Net learned from (not honest for storms before 2021; comparison only)
            lc_m, h_m = [], []
            for f, k in zip(r.fips, r.k):
                lf = CNN / f"labels/{f}_{k}.npz"
                if lf.exists():
                    with np.load(lf) as z:
                        lc_m.append(LUT[z["lc"]]); h_m.append(z["chm"])
                else:
                    lc_m.append(np.full((256, 256), 255, np.uint8)); h_m.append(np.zeros((256, 256), np.uint8))
            lc_m = torch.from_numpy(np.stack(lc_m).astype(np.int64))
            m = tile_measures(lc_m, torch.from_numpy(np.stack(h_m).astype(np.float32)), lc_m != 255, F)
            for i in range(len(r)):
                rows.append({"fips": r.fips.iloc[i], "k": int(r.k.iloc[i]), "lon": r.lon.iloc[i], "lat": r.lat.iloc[i],
                             **{f"u_{c}": u[c][i] for c in u}, **{f"m_{c}": m[c][i] for c in m}})
            if (s // batch) % 50 == 0:
                print(f"{s + len(r)}/{len(idx)} tiles", flush=True)
    t = pd.DataFrame(rows)
    t.to_parquet(CNN / "land_tiles.parquet", index=False)
    print(f"{len(t)} tiles -> {CNN / 'land_tiles.parquet'}")


# ------------------------------------------------------------------ stage 2: county features, tests

def county_land(t):
    """County means over tiles; tiles mostly hidden by cloud are left out of the U-Net version."""
    out = []
    for src in ("u", "m"):
        ok = t[t[f"{src}_valid"] > 0.5]
        out.append(ok.groupby("fips")[[f"{src}_{c}" for c in LAND]].mean())
    return pd.concat(out, axis=1).reset_index()


def wind_at_tiles(t, storms):
    """Forecast p50 / p64 (0-1) at every tile for every storm, from the honest forecast maps."""
    from scipy.spatial import cKDTree
    g = np.load(CNN / "hrrr/grid.npz")
    lat, lon = g["lat"].ravel(), g["lon"].ravel()
    lon = np.where(lon > 180, lon - 360, lon)
    c = np.cos(np.radians(32))
    _, ix = cKDTree(np.c_[lat, lon * c]).query(np.c_[t.lat, t.lon * c])
    rows = []
    for sid in storms:
        f = CNN / f"fcmaps/{sid}.npz"
        if not f.exists():
            continue
        with np.load(f) as z:
            p50, p64 = z["p50"].ravel()[ix] / 100, z["p64"].ravel()[ix] / 100
        rows.append(pd.DataFrame({"storm_id": sid, "fips": t.fips.values, "p50": np.nan_to_num(p50),
                                  "p64": np.nan_to_num(p64)}))
    return pd.concat(rows, ignore_index=True)


INTER_COUNTY = ["x_bnt_p64", "x_bnt_p50", "x_tnb_p64", "x_tall_p64"]          # county measure x county forecast
INTER_TILE = ["w_bnt_p64", "w_bnt_p50", "w_tnb_p64", "w_tall_p64"]            # tile by tile, then averaged


def storm_county_land(t, d):
    """Interaction features for every storm-county pair, from the honest U-Net measures."""
    ok = t[t.u_valid > 0.5].reset_index(drop=True)
    w = wind_at_tiles(ok, sorted(d.storm_id.unique()))
    n = len(ok)
    w["bnt"] = np.tile(ok.u_built_near_tree.values, len(w) // n)
    w["tnb"] = np.tile(ok.u_trees_near_built.values, len(w) // n)
    w["tall"] = np.tile(ok.u_tall_frac.values, len(w) // n)
    w = w.assign(w_bnt_p64=w.bnt * w.p64, w_bnt_p50=w.bnt * w.p50, w_tnb_p64=w.tnb * w.p64, w_tall_p64=w.tall * w.p64)
    sc = w.groupby(["storm_id", "fips"])[INTER_TILE].mean().reset_index()
    x = d[["storm_id", "fips", "fc_p50", "fc_p64", "u_built_near_tree", "u_trees_near_built", "u_tall_frac"]].copy()
    x["x_bnt_p64"] = x.u_built_near_tree * x.fc_p64 / 100
    x["x_bnt_p50"] = x.u_built_near_tree * x.fc_p50 / 100
    x["x_tnb_p64"] = x.u_trees_near_built * x.fc_p64 / 100
    x["x_tall_p64"] = x.u_tall_frac * x.fc_p64 / 100
    return x[["storm_id", "fips"] + INTER_COUNTY].merge(sc, on=["storm_id", "fips"], how="left")


def residual_check(d):
    """Within each storm: Spearman correlation between F's error (log scale; positive = worse than
    predicted) and each land measure, overall and among counties forecast to get strong wind."""
    from scipy.stats import spearmanr
    p = pd.read_parquet(CNN / "eval_predictions.parquet").query("features == 'F'")[["storm_id", "fips", "pred"]]
    r = d.merge(p, on=["storm_id", "fips"])
    r["resid"] = np.log10(r.y + 1e-3) - np.log10(r.pred + 1e-3)
    windy = r.fc_p50 >= r.fc_p50.quantile(0.75)
    rows = []
    rng = np.random.default_rng(0)
    for subset, rr in (("all counties", r), ("windiest quarter (forecast p50)", r[windy])):
        for src in ("u", "m"):
            for c in LAND:
                col = f"{src}_{c}"
                per = [spearmanr(g.resid, g[col]).statistic for _, g in rr.groupby("storm_id")
                       if len(g) >= 10 and g[col].nunique() > 1]
                per = np.array([v for v in per if np.isfinite(v)])
                bs = rng.choice(per, (2000, len(per))).mean(1)
                rows.append({"subset": subset, "source": "U-Net" if src == "u" else "maps", "measure": c,
                             "rho_mean": per.mean(), "ci_lo": np.percentile(bs, 2.5), "ci_hi": np.percentile(bs, 97.5),
                             "storms": len(per), "storms_positive": int((per > 0).sum())})
    out = pd.DataFrame(rows)
    out.to_csv(CNN / "land_residuals.csv", index=False)
    r[["storm_id", "fips", "y", "pred", "resid", "fc_p50", "fc_p64"] + [f"u_{c}" for c in LAND]].to_parquet(
        CNN / "land_residual_rows.parquet", index=False)
    return out


def stage_eval():
    from joblib import Parallel, delayed
    from evaluate import boot_diff, feature_sets, load_extras, run_fold
    t = pd.read_parquet(CNN / "land_tiles.parquet")
    cl = county_land(t)
    cl.to_parquet(CNN / "land_county.parquet", index=False)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    d = d.merge(cl, on="fips", how="left")
    sc = storm_county_land(t, d)
    sc.to_parquet(CNN / "land_storm_county.parquet", index=False)
    d = d.merge(sc, on=["storm_id", "fips"], how="left")
    print(f"{d.u_tree_frac.notna().mean():.1%} of pairs have U-Net land measures", flush=True)

    res = residual_check(d)
    print(res.round(3).to_string(), flush=True)

    F = feature_sets(extra, {})["F"]["feats"]
    U = [f"u_{c}" for c in LAND]
    M = [f"m_{c}" for c in LAND]
    sets = {"F": F, "F+LAND": F + U, "F+INTERACT": F + INTER_COUNTY + INTER_TILE,
            "F+LAND+INTERACT": F + U + INTER_COUNTY + INTER_TILE, "F+LAND [2021 maps]": F + M}
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=8)(delayed(run_fold)(d, h, n, {"feats": f}, {}) for n, f in sets.items() for h in storms)
    per = pd.DataFrame([r[0] for r in res])
    per.to_parquet(CNN / "land_eval_per_storm.parquet", index=False)
    pd.concat([r[1] for r in res]).to_parquet(CNN / "land_eval_predictions.parquet", index=False)
    rows = []
    for n in sets:
        g = per[per.features == n]
        row = {"features": n, "spearman": g.spearman.mean(), "mae": g.mae.mean(),
               "severe_pred_over_actual": (g.mean_pred_severe / g.mean_y_severe).mean()}
        if n != "F":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, n, "F", m)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(CNN / "land_eval_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tiles", "eval"], required=True)
    a = ap.parse_args()
    stage_tiles() if a.stage == "tiles" else stage_eval()
