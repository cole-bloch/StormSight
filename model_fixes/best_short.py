"""Best honest model at 12 h and 6 h: the best XGBoost with the only fix that helped (fix 3, missing GEFS gusts filled),
no observed outages, nothing else. Versions A (hours before landfall) and B (hours before the storm reaches each
county). Also scored on counties with < 1% out at forecast time (no outage yet), using short_lead's replay signals.
    .venv/bin/python model_fixes/best_short.py      -> model_fixes/results/best_short.csv
"""
import pickle

import numpy as np
import pandas as pd

from common import HERE, KEY, S, SL, evaluate, features, load, loso_splits, run_split

rows = []
for L in (12, 6):
    sig = pickle.loads((HERE / f"data/cache/signals_L{L}.pkl").read_bytes())[0][KEY + ["own_obs"]]
    for v, name in (("A", f"L{L}"), ("B", f"L{L}_pc")):
        ref = pd.read_parquet(SL / f"results/pred_{v}_L{L}.parquet")[KEY + ["y", "pred"]]
        d, tracks = load(name, table_dir=HERE / "data")
        p = run_split(d, features(v == "B"), tracks, loso_splits(d.storm_id.unique()))
        p.to_parquet(HERE / f"results/pred_best_{v}{L}.parquet", index=False)
        own = p[KEY].merge(sig, on=KEY, how="left").own_obs.to_numpy()
        for subset, mask in (("all counties", None), ("no outage yet (<1% out)", np.nan_to_num(own, nan=0) < 0.01)):
            r = evaluate(p, ref, f"{v} {L} h best, {subset}", mask=mask)
            m0 = S.metrics(S.attach(ref), mask)
            rows.append(dict(version=v, lead=L, subset=subset, hit_w=r["hit_w"], rand_w=r["rand_w"],
                             removed_w=r["removed_w"], hit_u=r["hit_u"], ref_hit_w=m0["hit_w"],
                             ref_removed_w=m0["removed_w"], d_removed_w=r["d_removed_w"], lo=r["d_removed_w_lo"],
                             hi=r["d_removed_w_hi"], storms_better=r["storms_better_maew"]))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / "results/best_short.csv", index=False)
