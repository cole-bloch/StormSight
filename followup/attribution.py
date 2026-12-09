"""What pushes the predictions: per-input attribution of the final outage model on storms it never saw (XGBoost only).

For each of the 46 held-out storms the final model (four XGBoost versions, here 2 seeds each) is fitted on the other 45
and applied to the held-out storm's counties on the StormSight forecast path. Two measures per input:
    SHAP          TreeSHAP contribution of the input to each held-out prediction, in log-odds of the outage share
                  (the three logit-target versions; the log-target version is left out of this average). Reported as
                  the mean absolute contribution, and its direction (rank correlation of input value and contribution).
    permutation   the input's values are shuffled across all storm-county pairs (5 shuffles) and the held-out
                  predictions are scored again; the importance is the loss in error removed and in hit rate.
                  Groups of inputs are shuffled together with one shuffle.
Unlike the retraining ablation (ablation.py), these do not let the model make up for a missing input with a
correlated one, so they show what the fitted model actually leans on.

    .venv/bin/python followup/attribution.py -> results/attribution_inputs.csv, attribution_groups.csv, data/shap.parquet
"""
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

import fu as C

lab = C.lab
SEEDS, REPS = (0, 1), 5
d, tracks, Z = C.final()
EXTRA = C.NOW + C.CHANCE + C.LAND
specs = [dict(s, drop=[c for c in C.NHC if c in Z], extra=EXTRA) for s in C.FOUR]
storms = sorted(d.storm_id.unique())
sc = lab.Scorer(d)
zz = lab.inputs(Z, specs[0])
COLS = zz + C.G
Q = d[zz].join(d[lab.G_FC].set_axis(C.G, axis=1))[COLS].reset_index(drop=True)      # held-out inputs: our single path
rows_of = {s: np.flatnonzero(d.storm_id.to_numpy() == s) for s in storms}


def fit(h, k, seed):
    raw, _, target, eps = lab.fit(d[d.storm_id != h], Z, specs[k], seed, tracks)
    cell = dict(zip(raw.__code__.co_freevars, [c.cell_contents for c in raw.__closure__]))
    assert list(cell["cols"]) == COLS
    return h, k, seed, cell["m"], target, eps


t0 = time.time()
models = Parallel(n_jobs=6, prefer="threads")(delayed(fit)(h, k, s) for h in storms for k in range(len(specs)) for s in SEEDS)
print(f"{len(models)} models fitted in {time.time() - t0:.0f} s", flush=True)
by_storm = {}
for h, k, s, m, target, eps in models:
    by_storm.setdefault(h, []).append((m, target, eps))


def predict(X):
    """Average held-out prediction of all models for frame X (same rows as d)."""
    p = np.zeros(len(d))
    for h, ms in by_storm.items():
        r = rows_of[h]
        x = X.iloc[r]
        p[r] = np.mean([np.clip(lab.INV[t](m.predict(x), e), 0, 1) for m, t, e in ms], axis=0)
    return p


base = predict(Q)
b = sc.point(base)
print(f"held-out, single path: hit {b[0]:.2f}  error removed {b[1]:.2f}", flush=True)

# ---- SHAP (logit-target versions)
shap = np.zeros((len(d), len(COLS)))
bias = np.zeros(len(d))
for h, ms in by_storm.items():
    r = rows_of[h]
    dm = xgb.DMatrix(Q.iloc[r])
    cs = [m.get_booster().predict(dm, pred_contribs=True) for m, t, e in ms if t == "logit"]
    c = np.mean(cs, axis=0)
    shap[r], bias[r] = c[:, :-1], c[:, -1]
sh = pd.DataFrame(shap.astype(np.float32), columns=COLS)
sh.insert(0, "fips", d.fips.to_numpy()); sh.insert(0, "storm_id", d.storm_id.to_numpy())
sh["base_value"] = bias.astype(np.float32)
sh.to_parquet(C.HERE / "data/shap.parquet", index=False)
Q.assign(storm_id=d.storm_id.to_numpy(), fips=d.fips.to_numpy(), y=d.y.to_numpy(), pred=base).to_parquet(C.HERE / "data/shap_inputs.parquet", index=False)

# ---- permutation
rng = np.random.default_rng(0)
perms = [rng.permutation(len(d)) for _ in range(REPS)]
groups = dict(C.GROUPS)
group_of = {c: g for g, cols in groups.items() for c in cols}


def perm_loss(cols):
    out = []
    for pi in perms:
        X = Q.copy()
        X[cols] = Q[cols].to_numpy()[pi]
        out.append(b - sc.point(predict(X)))
    out = np.array(out)
    return out.mean(0), out.std(0)


def spearman(a, bb):
    a, bb = pd.Series(a), pd.Series(bb)
    return float(a.corr(bb, method="spearman")) if a.nunique() > 1 and bb.nunique() > 1 else np.nan


rows = []
tot = np.abs(shap).mean(0).sum()
for j, c in enumerate(COLS):
    mu, sd = perm_loss([c])
    rows.append(dict(input=c, group=group_of.get(c, "?"), mean_abs_shap=np.abs(shap[:, j]).mean(), shap_share=100 * np.abs(shap[:, j]).mean() / tot,
                     shap_direction=spearman(Q[c].to_numpy(), shap[:, j]), perm_removed_loss=mu[1], perm_removed_sd=sd[1], perm_hit_loss=mu[0], perm_hit_sd=sd[0]))
    print(f"{c:28s} shap {rows[-1]['shap_share']:5.1f}%  perm: removed -{mu[1]:.2f}  hit -{mu[0]:.2f}", flush=True)
pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).to_csv(C.HERE / "results/attribution_inputs.csv", index=False)
grows = []
for g, cols in groups.items():
    mu, sd = perm_loss(cols)
    jj = [COLS.index(c) for c in cols]
    grows.append(dict(group=g, inputs=len(cols), shap_share=100 * np.abs(shap[:, jj]).mean(0).sum() / tot, mean_abs_shap_of_sum=np.abs(shap[:, jj].sum(1)).mean(),
                      perm_removed_loss=mu[1], perm_removed_sd=sd[1], perm_hit_loss=mu[0], perm_hit_sd=sd[0]))
    print(f"GROUP {g:40s} shap {grows[-1]['shap_share']:5.1f}%  perm: removed -{mu[1]:.2f}  hit -{mu[0]:.2f}", flush=True)
pd.DataFrame(grows).to_csv(C.HERE / "results/attribution_groups.csv", index=False)
print(f"done in {(time.time() - t0) / 60:.1f} min")
