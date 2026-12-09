"""Simple, readable models beside the full one: "if the wind is above X the outcome is bad" rules (small decision
trees) and linear models with wind and tree cover. All scored leave-one-storm-out like the headline (sklearn only).

    .venv/bin/python followup/simple_models.py -> followup/results/simple_models.csv, simple_rules.txt, simple_linear_coefs.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor, export_text

import scoring as S

HERE = Path(__file__).resolve().parent
EPS = 1e-3
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
logit = lambda y: np.log((y + EPS) / (1 - y + EPS))
inv = lambda t: np.clip((1 + 2 * EPS) / (1 + np.exp(-t)) - EPS, 0, 1)

d, h = S.load()
d["gust_mph"] = d.ge_gust_max9 * 2.23694                  # gust forecast of the weather model (m/s -> mph)
d["wind_near_mph"] = d.own_vmax_near * 1.15078            # storm's peak wind when closest, on the StormSight path (kt -> mph)
d["dist_km"] = d.own_dist_km
d["tree_share"] = d.land_u_tree_frac
d["tall_tree_share"] = d.land_u_tall_frac
d["gust_x_trees"] = d.gust_mph * d.tree_share
d["chance_39mph"], d["chance_58mph"], d["chance_74mph"] = d.o_p34, d.o_p50, d.o_p64
Z = [c for c in (HERE / "data/Z.txt").read_text().split() if c not in NHC]
ALL = Z + ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax", "o_vmax_now", "o_mslp_now", "o_p34", "o_p50", "o_p64",
           "o_spread_km"] + [c for c in d if c.startswith("land_u_")]
WINDTREE = ["gust_mph", "wind_near_mph", "dist_km", "chance_58mph", "tree_share", "log_pop_density"]
storms = sorted(d.storm_id.unique())
t = logit(d.y.to_numpy())


def loso(make, cols, standardise=False):
    p = np.zeros(len(d))
    X = d[cols].astype(float)
    for s in storms:
        te = (d.storm_id == s).to_numpy()
        med = X[~te].median()
        a, b = X[~te].fillna(med), X[te].fillna(med)
        if standardise:
            mu, sd = a.mean(), a.std().replace(0, 1)
            a, b = (a - mu) / sd, (b - mu) / sd
        p[te] = inv(make().fit(a, t[~te]).predict(b))
    return p


tree = lambda depth: (lambda: DecisionTreeRegressor(max_depth=depth, min_samples_leaf=50, random_state=0))
MODELS = {
    "Rule on the gust forecast alone (1 split)": (tree(1), ["gust_mph"]),
    "Rule on the gust forecast alone (2 levels)": (tree(2), ["gust_mph"]),
    "Small tree: wind and trees (2 levels)": (tree(2), WINDTREE),
    "Small tree: wind and trees (3 levels)": (tree(3), WINDTREE),
    "Tree on every input (3 levels)": (tree(3), ALL),
    "Tree on every input (5 levels)": (tree(5), ALL),
    "Linear: gust forecast": (LinearRegression, ["gust_mph"]),
    "Linear: gust forecast + tree share": (LinearRegression, ["gust_mph", "tree_share"]),
    "Linear: gust + trees + gust x trees": (LinearRegression, ["gust_mph", "tree_share", "gust_x_trees"]),
    "Linear: wind and trees (6 inputs)": (LinearRegression, WINDTREE),
    "Linear (ridge) on every input": (lambda: Ridge(alpha=10.0), ALL),
}
sc = S.Scorer(d)
ref = {"stormsight": h.stormsight.to_numpy(), "weather": h.weather.to_numpy()}
rows, preds = [], {}
for name, (mk, cols) in MODELS.items():
    p = loso(mk, cols, standardise="ridge" in name)
    preds[name] = p
    rows.append(sc.row(p, ref, model=name, inputs=len(cols)))
    print(f"{name:45s} removed {rows[-1]['error_removed']:.1f}  hit {rows[-1]['hit_rate']:.1f}", flush=True)
for name, col in (("Full model (StormSight, boosted trees)", "stormsight"), ("Weather and county data only (boosted trees)", "weather")):
    rows.append(sc.row(h[col].to_numpy(), ref, model=name, inputs=np.nan))
pd.DataFrame(rows).to_csv(HERE / "results/simple_models.csv", index=False)
pd.DataFrame({"storm_id": d.storm_id, "fips": d.fips, **preds}).to_parquet(HERE / "results/simple_pred.parquet", index=False)

# the rules themselves, fitted on all 46 storms (for reading, not for scoring); leaves shown as share without power
out = []
for name, (mk, cols) in MODELS.items():
    if "Linear" in name or "5 levels" in name:
        continue
    X = d[cols].astype(float)
    m = mk().fit(X.fillna(X.median()), t)
    txt = export_text(m, feature_names=cols, decimals=2)
    lines = []
    for ln in txt.splitlines():
        if "value:" in ln:
            v = float(ln.split("[")[1].split("]")[0])
            ln = ln.split("value:")[0] + f"predicted share without power: {100 * inv(v):.1f}%"
        lines.append(ln)
    leaves = m.apply(X.fillna(X.median()))
    stat = d.assign(leaf=leaves).groupby("leaf").agg(pairs=("y", "size"), mean_share=("y", "mean"), median_share=("y", "median"), over20=("y", lambda v: (v > 0.2).mean()))
    out.append(f"== {name} ==\n" + "\n".join(lines) + "\n\nleaves (true outcomes): pairs, mean share out, median share out, share of pairs above 20%\n" + (stat * [1, 100, 100, 100]).round(1).to_string() + "\n")
(HERE / "results/simple_rules.txt").write_text("\n".join(out))
print("\n".join(out)[:3000])

# linear coefficients with storm-bootstrap intervals (standardised inputs, logit scale)
rng = np.random.default_rng(0)
idx = [np.flatnonzero(d.storm_id.to_numpy() == s) for s in storms]
crow = []
for name in ("Linear: gust forecast + tree share", "Linear: gust + trees + gust x trees", "Linear: wind and trees (6 inputs)"):
    cols = MODELS[name][1]
    X = d[cols].astype(float)
    X = ((X - X.mean()) / X.std()).fillna(0).to_numpy()
    fit = lambda ii: LinearRegression().fit(X[ii], t[ii]).coef_
    b0 = fit(np.arange(len(d)))
    bs = np.array([fit(np.concatenate([idx[j] for j in rng.integers(0, len(idx), len(idx))])) for _ in range(1000)])
    for j, c in enumerate(cols):
        crow.append(dict(model=name, input=c, coef_per_sd_logit=b0[j], lo=np.percentile(bs[:, j], 2.5), hi=np.percentile(bs[:, j], 97.5),
                         odds_ratio_per_sd=np.exp(b0[j])))
pd.DataFrame(crow).to_csv(HERE / "results/simple_linear_coefs.csv", index=False)
print(pd.DataFrame(crow).round(3).to_string())
