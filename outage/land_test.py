"""Do the county U-Net's land measures improve the best outage model (best_xgboost.py)?

The U-Net (cnn/train_pretext.py) reads pre-storm Sentinel-2 tiles and gives, per county, the share of trees, tree
height, share of tall trees, share of buildings and how much built-up land sits within 30 m of trees
(cnn/land_features.py --stage tiles -> data/processed/cnn/land_tiles.parquet). Here those measures are added to the
best model's inputs and scored the same way, leaving one storm out:

    BEST                 the best model as exported
    BEST+LAND            + the nine U-Net land measures
    BEST+INTERACT        + tree measures x NHC chance of 50 / 64 kt wind (trees only matter in strong wind)
    BEST+LAND+INTERACT   both
    BEST+LAND [maps]     + the same measures from the 2021 maps the U-Net was trained on (can leak storm damage
                         backwards in time; for comparison only)

Differences from BEST are means over storms with a 95% interval from resampling storms. Also reported: within each
storm, the rank correlation between BEST's error (positive = worse outage than predicted) and each land measure.

    .venv/bin/python outage/land_test.py   -> outage/land_test.csv, outage/land_test_residuals.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from best_xgboost import fold

LAND = ["tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall", "trees_near_built",
        "water_frac", "crop_frac"]
U, M = [f"u_{c}" for c in LAND], [f"m_{c}" for c in LAND]
INTER = ["x_bnt_p64", "x_bnt_p50", "x_tnb_p64", "x_tall_p64"]


def county_land():
    t = pd.read_parquet(HERE.parent / "data/processed/cnn/land_tiles.parquet")
    out = [t[t[f"{s}_valid"] > 0.5].groupby("fips")[[f"{s}_{c}" for c in LAND]].mean() for s in ("u", "m")]
    return pd.concat(out, axis=1).reset_index()


def per_storm(pred):
    rows = []
    for sid, g in pred.groupby("storm_id"):
        rho = spearmanr(g.y, g.pred).statistic if g.y.nunique() > 1 and len(g) >= 5 else np.nan
        rows.append({"storm_id": sid, "spearman": rho, "mae": np.abs(g.y - g.pred).mean()})
    return pd.DataFrame(rows).set_index("storm_id")


def boot(diff, rng):
    diff = diff.dropna().to_numpy()
    bs = rng.choice(diff, (2000, len(diff))).mean(1)
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    d = pd.read_parquet(HERE / "table.parquet")
    d = d.merge(county_land(), on="fips", how="left")
    print(f"{d.u_tree_frac.notna().mean():.1%} of storm-county pairs have U-Net land measures")
    d["x_bnt_p64"] = d.u_built_near_tree * d.rc_p64 / 100
    d["x_bnt_p50"] = d.u_built_near_tree * d.rc_p50 / 100
    d["x_tnb_p64"] = d.u_trees_near_built * d.rc_p64 / 100
    d["x_tall_p64"] = d.u_tall_frac * d.rc_p64 / 100
    Z = (HERE / "features.txt").read_text().split()
    z = np.load(HERE / "simulated_tracks.npz")
    tracks = {k: z[k] for k in z.files}
    sets = {"BEST": Z, "BEST+LAND": Z + U, "BEST+INTERACT": Z + INTER, "BEST+LAND+INTERACT": Z + U + INTER,
            "BEST+LAND [maps]": Z + M}
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=8)(delayed(fold)(d, f, tracks, h) for f in sets.values() for h in storms)
    preds = {n: pd.concat(res[i * len(storms):(i + 1) * len(storms)], ignore_index=True) for i, n in enumerate(sets)}
    per = {n: per_storm(p) for n, p in preds.items()}

    rng = np.random.default_rng(0)
    rows = []
    for n in sets:
        row = {"inputs": n, "spearman": per[n].spearman.mean(), "mae": per[n].mae.mean()}
        if n != "BEST":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot(per[n][m] - per["BEST"][m], rng)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(HERE / "land_test.csv", index=False)
    print(s.round(4).to_string(index=False))

    r = d.merge(preds["BEST"][["storm_id", "fips", "pred"]], on=["storm_id", "fips"])
    r["resid"] = np.log10(r.y + 1e-3) - np.log10(r.pred + 1e-3)
    windy = r.rc_p50 >= r.rc_p50.quantile(0.75)
    rows = []
    for subset, rr in (("all counties", r), ("windiest quarter (NHC chance of 50 kt)", r[windy])):
        for c in U:
            v = [spearmanr(g.resid, g[c]).statistic for _, g in rr.dropna(subset=[c]).groupby("storm_id")
                 if len(g) >= 10 and g[c].nunique() > 1 and g.resid.nunique() > 1]
            v = pd.Series(v)
            mean, lo, hi = boot(v, rng)
            rows.append({"subset": subset, "measure": c[2:], "rho_mean": mean, "lo": lo, "hi": hi,
                         "storms": int(v.notna().sum()), "storms_positive": int((v > 0).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "land_test_residuals.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
