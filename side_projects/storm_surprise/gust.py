"""Step 6, last part (information): the 12 h run on model_fixes' gust-filled table (fix 3).

Rebuilds version B (leave one storm out) and nested B on model_fixes/data/table_L12_pc.parquet (read-only), then the
given variant with its placebo, all scored on the same fair set E_L. Signals (replay) are the same as the plain run.

    .venv/bin/python storm_surprise/gust.py --variant M
Writes data/pred_B_L12_gust.parquet, data/nested_B_L12_gust.parquet, results/pred_{V}[_placebo]_L12_gust.parquet,
results/summary_gust.csv.
"""
import argparse
import time

import pandas as pd
from joblib import Parallel, delayed

from harness import HERE, KEY, MF, Lead, features, mf, score, show
from prep18 import _outer
from run import go

L, TAG = 12, "_gust"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="M")
    v = ap.parse_args().variant
    t0 = time.time()
    d, tracks = mf.load(f"L{L}_pc", table_dir=MF / "data")
    Z = features(True)
    storms = sorted(d.storm_id.unique())
    fb, fn = HERE / f"data/pred_B_L{L}{TAG}.parquet", HERE / f"data/nested_B_L{L}{TAG}.parquet"
    if not fb.exists():
        mf.run_split(d, Z, tracks, mf.loso_splits(storms)).to_parquet(fb, index=False)
        print(f"B{TAG}: {time.time() - t0:.0f} s", flush=True)
    if not fn.exists():
        res = Parallel(n_jobs=8, verbose=5)(delayed(_outer)(d, Z, tracks, h, storms) for h in storms)
        pd.concat(res, ignore_index=True).to_parquet(fn, index=False)
        print(f"nested B{TAG}: {time.time() - t0:.0f} s", flush=True)
    pb_plain = pd.read_parquet(HERE.parents[1] / f"short_lead/results/pred_B_L{L}.parquet")
    pb = pd.read_parquet(fb)
    pb = pb_plain[KEY].merge(pb, on=KEY, how="left", validate="one_to_one")
    lead = Lead(L, table_dir=MF / "data", pb=pb, nb=pd.read_parquet(fn), tag=TAG)
    go(L, [v], lead=lead, tag=TAG)
    R = HERE / "results"
    rows = []
    # B with gusts filled vs plain B (same fair set)
    plain = Lead(L)
    for st in ("E", "En"):
        rows.append(score(pb, plain, f"B{TAG} vs B", mask=st))
        p = pd.read_parquet(R / f"pred_{v}_L{L}{TAG}.parquet")
        pl = pd.read_parquet(R / f"pred_{v}_placebo_L{L}{TAG}.parquet")
        rows.append(score(p, lead, f"{v}{TAG} vs B{TAG}", mask=st, placebo=pl))
    df = pd.DataFrame(rows)
    df.to_csv(R / f"summary{TAG}.csv", index=False)
    for _, r in df.iterrows():
        print(show(r))
    print(f"total {time.time() - t0:.0f} s")
