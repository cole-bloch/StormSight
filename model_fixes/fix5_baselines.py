"""Fix 5: compare against existing methods (PLAN.md section 6, fix 5).

Every baseline goes through the same leave-one-storm-out and scoring, with the same honest (forecast-time) inputs, at
A 36 h, A 3 h and B 3 h. Baselines see the single forecast (no 200-track Monte Carlo), as a utility would.

B1  NHC wind probabilities: rank counties by rc_p64, ties by rc_p50, then rc_p34 (score = p64 + p50/1e3 + p34/1e6).
    For error removed the score is mapped to an outage share by isotonic regression fitted on the other storms.
B2  wind fragility curve: logistic curve of outage share vs forecast peak gust (ge_gust_max, m/s), fitted on the
    other storms by minimising the binomial deviance of the share; counties without a GEFS gust use a second curve
    on the forecast peak wind at closest approach (rc_vmax_near_kt); none of either -> training mean.
B3  SGHOPM-style random forest (Guikema et al. 2014, IEEE Access 2:1364-1373; inputs as described by Arora &
    Ceferino 2023, NHESS 23:1665: 3 s gust, strong-wind duration, customers served -- the original paper could not be
    fetched, so settings are not verified): sklearn RandomForestRegressor(500 trees, defaults, random_state=0) on
    ge_gust_max, ge_h20 (hours with gusts >= 20 m/s), log_customers; target = outage share. Missing gusts are
    handled natively by sklearn's trees. The two-stage zero-inflated form of McRoberts et al. 2018 is not used.
B4  our model without outage history and GEFS: the best XGBoost with the h_*, h2_* and ge_* columns dropped.

    .venv/bin/python model_fixes/fix5_baselines.py      -> results/fix5.csv, results/pred_fix5_*.parquet
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.isotonic import IsotonicRegression

from common import HERE, KEY, S, evaluate, features, load, loso_splits, ref, run_split, save_rows, show

EPS = 1e-6


def b1(tr, te):
    sc = lambda d: d.rc_p64.fillna(0) + d.rc_p50.fillna(0) / 1e3 + d.rc_p34.fillna(0) / 1e6
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(sc(tr), tr.y)
    s = sc(te).to_numpy()
    # isotonic steps create ties; keep the NHC ranking inside a step by adding a tiny rank term
    return iso.predict(s) + 1e-9 * s


def _logit_fit(x, y):
    f = lambda t: -np.mean(y * (t[0] + t[1] * x) - np.logaddexp(0, t[0] + t[1] * x))
    t = minimize(f, x0=[-3.0, 0.1], method="BFGS").x
    return lambda z: 1 / (1 + np.exp(-(t[0] + t[1] * z)))


def b2(tr, te):
    g = tr.ge_gust_max.notna()
    fg = _logit_fit(tr.ge_gust_max[g].to_numpy(), tr.y[g].to_numpy())
    v = tr.rc_vmax_near_kt.notna()
    fv = _logit_fit(tr.rc_vmax_near_kt[v].to_numpy() / 10, tr.y[v].to_numpy())
    out = np.full(len(te), tr.y.mean())
    gv, vv = te.ge_gust_max.notna().to_numpy(), te.rc_vmax_near_kt.notna().to_numpy()
    out[vv] = fv(te.rc_vmax_near_kt.to_numpy()[vv] / 10)
    out[gv] = fg(te.ge_gust_max.to_numpy()[gv])
    return out


B3_X = ["ge_gust_max", "ge_h20", "log_customers"]


def b3(tr, te):
    m = RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=1).fit(tr[B3_X], tr.y)
    return m.predict(te[B3_X])


def _fold(fn, d, h):
    tr, te = d[d.storm_id != h], d[d.storm_id == h]
    return pd.DataFrame({"storm_id": h, "fips": te.fips.values, "y": te.y.values, "pred": np.clip(fn(tr, te), 0, 1)})


def loso(fn, d):
    storms = sorted(d.storm_id.unique())
    return pd.concat(Parallel(n_jobs=8)(delayed(_fold)(fn, d, h) for h in storms), ignore_index=True)


def main():
    rows = []
    for v, L, nm in (("A", 36, "L36"), ("A", 3, "L3"), ("B", 3, "L3_pc")):
        d, tracks = load(nm)
        ours = ref(v, L)
        Z4 = [c for c in features(v == "B") if not c.startswith(("h_", "h2_", "ge_"))]
        preds = {"B1 NHC wind probabilities": loso(b1, d), "B2 wind fragility curve": loso(b2, d),
                 "B3 SGHOPM-style random forest": loso(b3, d),
                 "B4 our model without outage history and GEFS": run_split(d, Z4, tracks, loso_splits(d.storm_id.unique()))}
        for bn, p in preds.items():
            p.to_parquet(HERE / f"results/pred_fix5_{v}{L}_{bn.split()[0]}.parquet", index=False)
            r = evaluate(ours, p, f"{v} {L} h: our model vs {bn}")       # differences = ours - baseline
            r.update(point=f"{v}{L}", baseline=bn, base_hit_w=r["ref_hit_w"], base_removed_w=r["ref_removed_w"],
                     base_hit_u=r["ref_hit_u"], base_rho=r["ref_rho"], base_auc=r["ref_auc"])
            rows.append(r)
            print(show(r), flush=True)
            save_rows(rows, "fix5")


if __name__ == "__main__":
    main()
