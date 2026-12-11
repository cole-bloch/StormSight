"""Nested predictions for the track record u_track (PLAN.md section 4): for every outer storm h, each other storm s
predicted by a model that saw neither h nor s (model_fixes/common.py _nested_one, 46 x 45 fits per lead).
B12 reuses short_lead/results/nested_B_L12.parquet (same model, same table).

    .venv/bin/python utility_profile/nested.py A12 A36     -> utility_profile/data/nested_{lead}.parquet
"""
import sys
import time

import pandas as pd
from joblib import Parallel, delayed

from harness import HERE, SL, Z, load_lead, mf


def _outer(d, Zl, tracks, h, storms):
    r = mf._nested_one(d, Zl, tracks, [h], [s for s in storms if s != h], {})
    r.insert(0, "outer", h)
    return r


def nested(lead):
    if lead == "B12":
        return pd.read_parquet(SL / "results/nested_B_L12.parquet")
    f = HERE / f"data/nested_{lead}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    t0 = time.time()
    d, tracks = load_lead(lead)
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=8)(delayed(_outer)(d, Z(lead), tracks, h, storms) for h in storms)
    out = pd.concat(res, ignore_index=True)
    out.to_parquet(f, index=False)
    print(f"nested {lead}: {len(storms) * (len(storms) - 1)} fits, {(time.time() - t0) / 60:.1f} min", flush=True)
    return out


if __name__ == "__main__":
    for lead in sys.argv[1:]:
        nested(lead)
