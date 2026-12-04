"""NOT HONEST ceiling: the best XGBoost given the REAL track at prediction time (as Anthony's ORACLE_track, 61.6%
unweighted), here also scored density-weighted so it can sit on the main figure. Context inputs from the 36 h table.

    .venv/bin/python short_lead/ceiling.py   -> results/pred_ceiling_track.parquet, results/ceiling.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "outage")]
import score as S  # noqa: E402
from best_xgboost import G_BT, G_FC, fold  # noqa: E402
from run_model import features  # noqa: E402

d = pd.read_parquet(HERE.parent / "outage/table.parquet")
d[G_FC] = d[G_BT].to_numpy()                 # predict with the real track (no simulated tracks)
Z = features(False)
p = pd.concat(Parallel(n_jobs=8)(delayed(fold)(d, Z, {}, h) for h in sorted(d.storm_id.unique())), ignore_index=True)
p.to_parquet(HERE / "results/pred_ceiling_track.parquet", index=False)
m = S.metrics(S.attach(p))
pd.DataFrame([dict(ceiling="real track (36 h context)", **m)]).to_csv(HERE / "results/ceiling.csv", index=False)
print("real-track ceiling:", S.fmt(m))
