"""Control for the transformer + XGBoost average: does averaging XGBoost with *any* second model help?

The storm transformer averaged with XGBoost (F + history) ranks counties better than XGBoost alone.
Averaging two different models often helps by itself, so here XGBoost is averaged, in exactly the
same way (log average, 50/50), with second models that are not transformers and see the same
features, all leave-one-storm-out:
    xgb_seeds   XGBoost with four other random seeds, averaged   (same model, different luck)
    xgb_deep    XGBoost with deeper trees and more of them        (a different tree model)
    extratrees  extremely randomised trees on the log target      (a different kind of tree model)
Then every blend, and the transformer blends from cnn/storm_transformer.py, is scored against
XGBoost alone and against each other.

    .venv/bin/python cnn/blend_controls.py
Outputs in data/processed/cnn/transformer/: pred_ctrl_*.parquet, controls_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from evaluate import EPS, XGB_PARAMS, feature_sets, load_extras
from history_features import HIST

CNN = op.PROC / "cnn"
OUT = CNN / "transformer"


def fit_predict(kind, train, test, feats):
    y = np.log10(train.y + EPS)
    if kind == "xgb_seeds":
        p = np.mean([xgb.XGBRegressor(**XGB_PARAMS, random_state=s).fit(train[feats], y).predict(test[feats])
                     for s in (1, 2, 3, 4)], 0)
    elif kind == "xgb_deep":
        par = {**XGB_PARAMS, "max_depth": 7, "n_estimators": 600, "learning_rate": 0.03}
        p = xgb.XGBRegressor(**par, random_state=0).fit(train[feats], y).predict(test[feats])
    else:
        from sklearn.ensemble import ExtraTreesRegressor
        med = train[feats].median()
        et = ExtraTreesRegressor(400, min_samples_leaf=5, max_features=0.5, n_jobs=1, random_state=0)
        p = et.fit(train[feats].fillna(med), y).predict(test[feats].fillna(med))
    return np.clip(10 ** p - EPS, 0, 1)


def run(d, feats, kind, held):
    train, test = d[d.storm_id != held], d[d.storm_id == held]
    return pd.DataFrame({"storm_id": held, "fips": test.fips.values, "y": test.y.values,
                         "pred": fit_predict(kind, train, test, feats)})


def per_storm(p, col):
    return pd.Series({sid: spearmanr(g.y, g[col]).statistic for sid, g in p.groupby("storm_id")}), \
        p.assign(e=(p.y - p[col]).abs()).groupby("storm_id").e.mean()


def boot(a, b, rng):
    diff = (a - b.reindex(a.index)).dropna().to_numpy()
    bs = rng.choice(diff, (4000, len(diff))).mean(1)
    return diff.mean(), *np.percentile(bs, [2.5, 97.5])


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    d = d.merge(pd.read_parquet(CNN / "history_storm_county.parquet"), on=["storm_id", "fips"], how="left")
    feats = feature_sets(extra, {})["F"]["feats"] + HIST
    storms = sorted(d.storm_id.unique())
    for kind in ("xgb_seeds", "xgb_deep", "extratrees"):
        f = OUT / f"pred_ctrl_{kind}.parquet"
        if not f.exists():
            res = Parallel(n_jobs=8)(delayed(run)(d, feats, kind, s) for s in storms)
            pd.concat(res, ignore_index=True).to_parquet(f, index=False)
            print(f"{kind} done", flush=True)

    base = pd.read_parquet(CNN / "history_eval_predictions.parquet").query("features == 'F+ORDINARY'")
    base = base[["storm_id", "fips", "y", "pred"]].rename(columns={"pred": "xgb"})
    rho0, mae0 = per_storm(base, "xgb")
    blends = {}
    for f in sorted(OUT.glob("pred_*.parquet")):
        tag = f.stem[5:]
        p = base.merge(pd.read_parquet(f)[["storm_id", "fips", "pred"]], on=["storm_id", "fips"])
        p["blend"] = 10 ** ((np.log10(p.pred + EPS) + np.log10(p.xgb + EPS)) / 2) - EPS
        blends[tag] = (per_storm(p, "pred"), per_storm(p, "blend"))
    rng = np.random.default_rng(0)
    rows = []
    for tag, ((r1, m1), (rb, mb)) in blends.items():
        for name, r, m in ((tag, r1, m1), (f"{tag} + XGBoost average", rb, mb)):
            row = {"model": name, "spearman": r.mean(), "mae": m.mean()}
            row["d_rho"], row["d_rho_lo"], row["d_rho_hi"] = boot(r, rho0, rng)
            row["d_mae"], row["d_mae_lo"], row["d_mae_hi"] = boot(m, mae0, rng)
            row["storms_better"] = int((r - rho0.reindex(r.index) > 0).sum())
            rows.append(row)
    s = pd.DataFrame(rows).sort_values("spearman", ascending=False)
    s.to_csv(OUT / "controls_summary.csv", index=False)
    print(s.round(4).to_string(index=False))
    # transformer blends against the best control blend, storm by storm
    ctrl = max((t for t in blends if t.startswith("ctrl_")), key=lambda t: blends[t][1][0].mean())
    print(f"\nagainst the best control blend ({ctrl}):")
    for tag in blends:
        if not tag.startswith("ctrl_"):
            dm, lo, hi = boot(blends[tag][1][0], blends[ctrl][1][0], rng)
            print(f"  {tag} + XGBoost average: {dm:+.4f} ({lo:+.4f} to {hi:+.4f})")


if __name__ == "__main__":
    main()
