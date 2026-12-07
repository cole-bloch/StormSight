"""Doubly robust (AIPW) estimate of the wind-zone effect, for the real outages and for the models' forecasts.

For each threshold k (34 / 50 / 64 kt):  treated = county inside the >= k kt zone, control = never inside the 34 kt zone.
Two nuisance models, both fitted on the OTHER storms (cross-fitting by storm, so no pair is scored by a model that saw
its storm):   e(X) = chance that a county like this is in the zone,   m1(X), m0(X) = expected outcome in / out of it.
    AIPW effect = mean[ m1 - m0 + T (Y - m1) / e - (1 - T) (Y - m0) / (1 - e) ]        (density-weighted mean)
It is right if either the chance model or the outcome model is right, which the plain difference of means is not.
Two sets of X:
    county     the county's own characteristics (customers, utility, vulnerability, grid, coast, elevation, history)
    + storm    the same plus what else the storm brought: forecast rain-soaked soil, lead time, storm intensity
               (current maximum wind and pressure). This asks: among counties with the same storm strength and soil,
               what does being inside the zone add?
Propensities are clipped to [0.02, 0.98]; the share of pairs clipped is reported (overlap check).
95% ranges resample storms (1,000 draws) on the per-pair AIPW terms.
    .venv/bin/python cate/dr.py     -> cate/results/cate_dr.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as cs  # noqa: E402

ROOT = HERE.parent
KEY = cs.KEY
CLIP = 0.02
STORM_X = ["fc_soil_moisture", "rc_lead_h", "rc_vmax_now_kt", "rc_pmin_now_mb"]
PRED = {"12 h headline": ("best_model/results/pred_final_L12_pc.parquet", "headline"),
        "12 h recommended (average of four)": ("best_model/results/pred_final_L12_pc.parquet", "mean of four"),
        "12 h combined (NOAA + U-Net)": ("best_model/results/pred_combined_L12_pc.parquet", "COMBINED: NOAA + U-Net outlines (11)")}
CP = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
          tree_method="hist", n_jobs=1, random_state=0)


def fold(d, X, T, outs, held):
    tr, te = d[(d.storm_id != held).to_numpy()], d[(d.storm_id == held).to_numpy()]
    ttr = T[(d.storm_id != held).to_numpy()]
    res = {"e": xgb.XGBClassifier(**CP).fit(tr[X], ttr).predict_proba(te[X])[:, 1]}
    for o in outs:
        res[f"m1_{o}"] = xgb.XGBRegressor(**CP).fit(tr[X][ttr == 1], tr[o][ttr == 1]).predict(te[X])
        res[f"m0_{o}"] = xgb.XGBRegressor(**CP).fit(tr[X][ttr == 0], tr[o][ttr == 0]).predict(te[X])
    return pd.DataFrame(res, index=te.index)


def main():
    d, Xc, _ = cs.frame()
    base = pd.read_parquet(ROOT / "outage/table.parquet", columns=KEY + STORM_X)
    d = d.merge(base, on=KEY, validate="one_to_one")
    outs = ["y"]
    for label, (f, col) in PRED.items():
        if (ROOT / f).exists():
            p = pd.read_parquet(ROOT / f)[KEY + [col]].rename(columns={col: label})
            d = d.merge(p, on=KEY, how="left", validate="one_to_one")
            assert d[label].notna().all()
            outs.append(label)
    storms = sorted(d.storm_id.unique())
    sid = d.storm_id.astype("category").cat.codes.to_numpy()
    boot = cs.boot_counts(len(storms))
    control = ~d.noaa_k34.to_numpy()
    rows = []
    for xname, X in (("county", Xc), ("county + storm", Xc + STORM_X)):
        for kt in cs.KTS:
            keep = d[f"noaa_k{kt}"].to_numpy() | control
            g = d[keep].reset_index(drop=True)
            T = g[f"noaa_k{kt}"].to_numpy().astype(int)
            n = pd.concat(Parallel(n_jobs=12)(delayed(fold)(g, X, T, outs, h) for h in storms if (g.storm_id == h).any())).sort_index()
            raw = n.e.to_numpy()
            e = np.clip(raw, CLIP, 1 - CLIP)
            w, s = g.pop_density_per_km2.to_numpy(float), sid[keep]
            psi = {}
            for o in outs:
                y, m1, m0 = g[o].to_numpy(), n[f"m1_{o}"].to_numpy(), n[f"m0_{o}"].to_numpy()
                psi[o] = m1 - m0 + T * (y - m1) / e - (1 - T) * (y - m0) / (1 - e)
            sw = np.bincount(s, weights=w, minlength=len(storms))
            sp = {o: np.bincount(s, weights=w * psi[o], minlength=len(storms)) for o in outs}
            est = lambda o, k: (k @ sp[o]) / (k @ sw)
            one = np.ones(len(storms))
            real, rd = 100 * est("y", one), np.array([100 * est("y", k) for k in boot])
            naive = 100 * (np.average(g.y[T == 1], weights=w[T == 1]) - np.average(g.y[T == 0], weights=w[T == 0]))
            for o in outs:
                v, vd = 100 * est(o, one), np.array([100 * est(o, k) for k in boot])
                rows.append(dict(adjust=xname, kt=kt, outcome="real outages" if o == "y" else o, treated=int(T.sum()),
                                 control=int((1 - T).sum()), plain_difference_real=naive, effect=v,
                                 lo=np.percentile(vd, 2.5), hi=np.percentile(vd, 97.5),
                                 recovered=100 * v / real, rec_lo=np.percentile(100 * vd / rd, 2.5),
                                 rec_hi=np.percentile(100 * vd / rd, 97.5),
                                 clipped_pct=100 * np.mean((raw < CLIP) | (raw > 1 - CLIP)),
                                 treated_low_overlap_pct=100 * np.mean(raw[T == 1] > 1 - CLIP)))
                r = rows[-1]
                print(f"{xname:15s} {kt} kt  {r['outcome']:36s} effect {v:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]  "
                      f"recovered {r['recovered']:.0f}% [{r['rec_lo']:.0f}, {r['rec_hi']:.0f}]  plain difference (real) {naive:+.1f}  "
                      f"clipped {r['clipped_pct']:.0f}%", flush=True)
            pd.DataFrame(rows).to_csv(HERE / "results/cate_dr.csv", index=False)


if __name__ == "__main__":
    main()
