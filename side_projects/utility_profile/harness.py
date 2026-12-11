"""Shared paths and imports for utility_profile/ (named harness.py so it does not shadow model_fixes/common.py,
which is imported here as `mf`). Everything outside utility_profile/ is read-only.

The three leads (PLAN.md section 5):
    A12   storm-level lead 12 h   table L12      reference short_lead/results/pred_A_L12.parquet
    B12   per-county lead 12 h    table L12_pc   reference short_lead/results/pred_B_L12.parquet
    A36   storm-level lead 36 h   table L36      reference short_lead/results/pred_A_L36.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]          # repo root (this folder now lives in side_projects/)
SL, MF = ROOT / "short_lead", ROOT / "model_fixes"
sys.path[:0] = [str(MF), str(SL), str(ROOT), str(ROOT / "cnn"), str(ROOT / "outage")]
import common as mf  # noqa: E402  (model_fixes/common.py)
import score as S  # noqa: E402
from run_model import features  # noqa: E402

for sub in ("data", "results", "figures"):
    (HERE / sub).mkdir(exist_ok=True)

KEY = ["storm_id", "fips"]
LEADS = {"A12": ("L12", False, "pred_A_L12"), "B12": ("L12_pc", True, "pred_B_L12"), "A36": ("L36", False, "pred_A_L36")}


def load_lead(lead, gust=False):
    name, pc, _ = LEADS[lead]
    return mf.load(name, table_dir=(MF / "data") if gust else None)


def reference(lead):
    return pd.read_parquet(SL / f"results/{LEADS[lead][2]}.parquet")


def Z(lead):
    return features(LEADS[lead][1])


def run(lead, extra=(), d=None, tracks=None, gust=False, **kw):
    """Best XGBoost leave-one-storm-out at `lead` with extra input columns (already merged into d)."""
    if d is None:
        d, tracks = load_lead(lead, gust)
    storms = sorted(d.storm_id.unique())
    return mf.run_split(d, Z(lead) + list(extra), tracks, mf.loso_splits(storms), **kw)
