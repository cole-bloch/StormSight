"""NOT HONEST 3 h ceilings WITH observed outages: version C given the storm's REAL track (after-the-fact path) for the
held-out storm, everywhere a prediction is made (its B prediction for the surprise input, the nested predictions of
the training storms, and the final C prediction). Run with and without the fix-3 gust fill.
    .venv/bin/python model_fixes/ceiling_3h_c.py      -> model_fixes/results/ceiling_3h_c.csv
"""
import time

import pandas as pd
from joblib import Parallel, delayed

from common import HERE, N_JOBS, S, _nested_one, features, load, loso_splits, run_C, run_split

rows = []
for tag, table_dir in (("gusts filled", HERE / "data"), ("as before", None)):
    t0 = time.time()
    d, tracks = load("L3_pc", table_dir=table_dir)
    splits = loso_splits(d.storm_id.unique())
    Zb = features(True)
    B = run_split(d, Zb, tracks, splits, truetrack=True)
    mB = S.metrics(S.attach(B[["storm_id", "fips", "y", "pred"]]))
    print(f"B 3 h real track, {tag}: {S.fmt(mB)}  ({time.time() - t0:.0f} s)", flush=True)
    res = Parallel(n_jobs=N_JOBS)(delayed(_nested_one)(d, Zb, tracks, te, tr, {"truetrack": True}) for te, tr in splits)
    nested = pd.concat([r.assign(split=i) for i, r in enumerate(res)], ignore_index=True)
    print(f"nested done ({time.time() - t0:.0f} s)", flush=True)
    C, _ = run_C(3, splits, kw={"truetrack": True}, B_pred=B, nested=nested, table=(d, tracks), tag=f" ceiling {tag}")
    C.to_parquet(HERE / f"results/pred_ceiling_C3_{tag.replace(' ', '_')}.parquet", index=False)
    mC = S.metrics(S.attach(C[["storm_id", "fips", "y", "pred"]]))
    print(f"C 3 h real track, {tag}: {S.fmt(mC)}  ({time.time() - t0:.0f} s)", flush=True)
    rows += [dict(version="B 3 h", data=tag, kind="ceiling (real track)", **mB),
             dict(version="C 3 h", data=tag, kind="ceiling (real track + outages)", **mC)]
    pd.DataFrame(rows).to_csv(HERE / "results/ceiling_3h_c.csv", index=False)
