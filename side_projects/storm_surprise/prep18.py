"""Step 3: the 18 h inputs that short_lead / model_fixes never cached (PLAN.md section 3).

    data/signals_L18.pkl        short_lead/observed.py signals(18): who has passed and the outage observed so far at
                                each issue time (reads the cached EAGLE-I replay; writes nothing outside this folder)
    data/nested_B_L18.parquet   each training storm predicted by a model that saw neither it nor the outer storm
                                (model_fixes/common.py _nested_one, 46 x 45 fits)

    .venv/bin/python storm_surprise/prep18.py
"""
import pickle
import time

from harness import HERE, mf, features
from joblib import Parallel, delayed
import pandas as pd


def _outer(d, Z, tracks, h, storms):
    r = mf._nested_one(d, Z, tracks, [h], [s for s in storms if s != h], {})
    r.insert(0, "outer", h)
    return r


if __name__ == "__main__":
    t0 = time.time()
    f = HERE / "data/signals_L18.pkl"
    if not f.exists():
        from observed import signals
        f.write_bytes(pickle.dumps(signals(18)))
        print(f"signals L18: {time.time() - t0:.0f} s", flush=True)
    g = HERE / "data/nested_B_L18.parquet"
    if not g.exists():
        d, tracks = mf.load("L18_pc")
        Z = features(True)
        storms = sorted(d.storm_id.unique())
        res = Parallel(n_jobs=8, verbose=5)(delayed(_outer)(d, Z, tracks, h, storms) for h in storms)
        pd.concat(res, ignore_index=True).to_parquet(g, index=False)
        print(f"nested B L18: {len(storms) * (len(storms) - 1)} fits, total {time.time() - t0:.0f} s", flush=True)
