"""Learning curve: would more storms help? Same leave-one-storm-out test (each storm predicted by a model that never
saw it), but the model only gets a random k of the other 45 storms. If accuracy is still rising at k = 45, more storms
should help. Version A 12 h (12 h before landfall), honest (200 simulated tracks), no outages.
    nice .venv/bin/python model_fixes/learning_curve.py    -> model_fixes/results/learning_curve.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import HERE, S, features, load, xfold

L, KS, REPS, N_JOBS = "L12", [10, 20, 30, 40], 3, 4
d, tracks = load(L)
Z = features(False)
storms = sorted(d.storm_id.unique())


def one(k, rep):
    out = []
    for i, h in enumerate(storms):
        others = [s for s in storms if s != h]
        rng = np.random.default_rng(1000 * rep + i)
        tr = others if k >= len(others) else list(rng.choice(others, k, replace=False))
        out.append(xfold(d, Z, tracks, [h], tr))
    return pd.concat(out, ignore_index=True)


jobs = [(k, r) for k in KS for r in range(REPS)] + [(45, 0)]
res = Parallel(n_jobs=N_JOBS)(delayed(one)(k, r) for k, r in jobs)
rows = []
for (k, r), p in zip(jobs, res):
    m = S.metrics(S.attach(p[["storm_id", "fips", "y", "pred"]]))
    rows.append(dict(train_storms=k, rep=r, **m))
    print(f"train on {k} storms (rep {r}): {S.fmt(m)}", flush=True)
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/learning_curve.csv", index=False)
print(t.groupby("train_storms")[["hit_w", "removed_w", "hit_u", "rho"]].agg(["mean", "std"]).round(1).to_string())
