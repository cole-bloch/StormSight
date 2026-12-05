"""NOT HONEST ceilings at short lead: the best XGBoost given the storm's REAL track instead of the 200 simulated
forecast tracks, with no observed outages. Same idea as short_lead/ceiling.py (36 h), here at the 3 h tables.
    .venv/bin/python model_fixes/ceiling_3h.py      -> model_fixes/results/ceiling_3h.csv
Rows: A (storm lead) and B (per-county lead) at 3 h, plus A at 36 h as a check against short_lead's 62.4%.
"""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "short_lead"), str(ROOT / "outage")]
import score as S  # noqa: E402
from best_xgboost import G_BT, G_FC, fold  # noqa: E402
from run_model import features, load_table  # noqa: E402

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
RES = ROOT / "short_lead/results"

rows = []
for table, label, honest in [("L36", "A 36 h", "pred_A_L36"), ("L3", "A 3 h", "pred_A_L3"),
                             ("L3_pc", "B 3 h", "pred_B_L3")]:
    d = load_table(table)
    d[G_FC] = d[G_BT].to_numpy()                       # predict with the real track
    Z = features("_pc" in table)
    p = pd.concat(Parallel(n_jobs=8)(delayed(fold)(d, Z, {}, h) for h in sorted(d.storm_id.unique())),
                  ignore_index=True)
    p.to_parquet(OUT / f"pred_ceiling_{table}.parquet", index=False)
    m = S.metrics(S.attach(p))
    h = S.metrics(S.attach(pd.read_parquet(RES / f"{honest}.parquet")[["storm_id", "fips", "y", "pred"]]))
    rows += [dict(version=label, kind="honest (simulated tracks)", **h),
             dict(version=label, kind="ceiling (real track)", **m)]
    print(f"{label}: honest  {S.fmt(h)}\n{label}: ceiling {S.fmt(m)}", flush=True)

c = pd.read_parquet(RES / "pred_C2_L3.parquet")[["storm_id", "fips", "y", "pred"]]
m = S.metrics(S.attach(c))
rows.append(dict(version="C 3 h", kind="honest (simulated tracks + outages)", **m))
print(f"C 3 h: honest  {S.fmt(m)}")
pd.DataFrame(rows).to_csv(OUT / "ceiling_3h.csv", index=False)
