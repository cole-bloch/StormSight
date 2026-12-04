"""Run the project's best XGBoost (outage/best_xgboost.py fold(), unchanged) over a rebuilt table and its tracks.

    .venv/bin/python short_lead/run_model.py L36                 table_L36.parquet + tracks_L36.npz -> results/pred_A_L36.parquet
    .venv/bin/python short_lead/run_model.py L12_pc              per-county version -> results/pred_B_L12.parquet
    .venv/bin/python short_lead/run_model.py outage              outage/table.parquet + simulated_tracks.npz (Phase 1 check)
    --tracks NAME            use another tracks file (e.g. outage) with this table
    --out NAME               output name (default: from the table name)

Leave one storm out over all 46 storms; 300 trees, depth 4, learning rate 0.05 (best_xgboost.XGB_PARAMS). Inputs:
outage/features.txt (50 context inputs) + 5 track inputs; the per-county version also gets rc_notice_h, placed as in
Anthony's cnn/mc_rolling.py (C+GE+H2:RCT-MC).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "outage"))
from best_xgboost import fold  # noqa: E402

KEEP = ["issued", "syn", "rc_lead_h", "rc_notice_h", "past_pts", "adv_k"]


def features(per_county):
    Z = (ROOT / "outage/features.txt").read_text().split()
    if per_county:
        Z.insert(Z.index("rc_lead_h") + 1, "rc_notice_h")
    return Z


def load_table(name):
    return pd.read_parquet(ROOT / "outage/table.parquet" if name == "outage" else HERE / f"data/table_{name}.parquet")


def load_tracks(name):
    return np.load(ROOT / "outage/simulated_tracks.npz" if name == "outage" else HERE / f"data/tracks_{name}.npz")


def load(name):
    return load_table(name), load_tracks(name)


def run(table, tracks=None, out=None, extra=(), n_jobs=8):
    d, z = load_table(table), load_tracks(tracks or table)
    tr = {k: z[k] for k in z.files}
    per_county = "_pc" in table
    Z = features(per_county) + list(extra)
    t0 = time.time()
    p = pd.concat(Parallel(n_jobs=n_jobs)(delayed(fold)(d, Z, tr, h) for h in sorted(d.storm_id.unique())),
                  ignore_index=True)
    keep = [c for c in KEEP if c in d]
    p = p.merge(d[["storm_id", "fips"] + keep], on=["storm_id", "fips"], how="left", validate="one_to_one")
    assert len(p) == len(d)
    if out is None:
        out = "check_outage" if table == "outage" else ("B_" if per_county else "A_") + table.replace("_pc", "")
    path = HERE / f"results/pred_{out}.parquet"
    p.to_parquet(path, index=False)
    print(f"{out}: {len(Z) + 5} inputs, {len(tr)} storms with tracks, {time.time() - t0:.0f} s -> {path.name}", flush=True)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--tracks")
    ap.add_argument("--out")
    a = ap.parse_args()
    run(a.table, a.tracks, a.out)
