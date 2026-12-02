"""Step 1: modeling data for the Milestone 2 prototype.

Reads the Milestone 1 tables (read-only) and builds, for one lead L:
- y        : peak_frac_clipped in [0, 1], one value per county-storm pair
- seqs     : per pair, every advisory issued >= L h before the county's reference time, oldest first,
             each a 29-vector (25 forecast features + 4 missing/structure flags)
- static   : 28 static county features + one missing-indicator per column that can be missing
- split    : train = storms <= 2020, val = 2021, test = 2022-2025 (a storm never straddles two sets)

Standardization uses TRAIN statistics only; missing values become 0 after standardizing.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import feature_sets as fs  # noqa: E402  (Milestone 1 feature lists, imported read-only)

INPUTS = REPO / "data/processed/inputs"
OUT = Path(__file__).resolve().parent
LEADS = (72, 48, 24, 12)
SEVERE = 0.2                                   # y >= 0.2 counts as a severe outage

FC_FEATURES = fs.FC_LEAD_FEATURES              # 25 per-advisory forecast features
FC_FLAGS = ["psurge_inland", "psurge_no_product", "fc_34kt_never", "wsp_missing"]   # 4 flags -> x in R^29
STATIC = fs.STATIC                             # 28 static county features


def split_of(year):
    if year <= 2020:
        return "train"
    return "val" if year == 2021 else "test"


def load_tables():
    """Pairs (label + static) and the per-advisory forecast table, restricted to pre-impact advisories."""
    pairs = pd.read_parquet(INPUTS / "inputs_pairs.parquet",
                            columns=["storm_id", "fips", "name", "year", "peak_frac_clipped", *STATIC])
    pairs = pairs.rename(columns={"peak_frac_clipped": "y"})
    pairs["y"] = pairs.y.clip(0, 1)
    pairs["split"] = pairs.year.map(split_of)

    fc = pd.read_parquet(INPUTS / "inputs_forecast.parquet",
                         columns=["storm_id", "fips", "advisory_time", "hrs_to_ref_bt", "hrs_to_34kt_bt",
                                  *FC_FEATURES, *FC_FLAGS])
    # same pre-impact rule as Milestone 1's forecast_leads: drop advisories issued after best-track 34-kt arrival
    fc = fc[fc.hrs_to_34kt_bt.isna() | (fc.hrs_to_34kt_bt > 0)].drop(columns="hrs_to_34kt_bt")
    fc = fc.merge(pairs[["storm_id", "fips", "split"]], on=["storm_id", "fips"])
    return pairs, fc.sort_values(["storm_id", "fips", "advisory_time"]).reset_index(drop=True)


def standardize(df, cols, train_mask):
    """z-score with train mean/std, then fill missing with 0 (= the train mean)."""
    mu = df.loc[train_mask, cols].mean()
    sd = df.loc[train_mask, cols].std().replace(0, 1)
    return ((df[cols] - mu) / sd).fillna(0.0)


def static_matrix(pairs):
    """28 standardized static features + a 0/1 missing indicator for each column with any missing value."""
    z = standardize(pairs, STATIC, pairs.split == "train")
    miss_cols = [c for c in STATIC if pairs[c].isna().any()]
    ind = pairs[miss_cols].isna().astype(float).add_suffix("_missing")
    return pd.concat([z, ind], axis=1)


def advisory_matrix(fc):
    """25 standardized forecast features + the 4 flags (as 0/1) for every advisory row."""
    z = standardize(fc, FC_FEATURES, fc.split == "train")
    flags = fc[FC_FLAGS].astype(float)
    return pd.concat([z, flags], axis=1)


def build(lead):
    """Everything a model needs at one lead. Pairs with no advisory >= lead hours ahead are dropped."""
    pairs, fc = load_tables()
    S = static_matrix(pairs)
    X = advisory_matrix(fc)

    keep = fc.hrs_to_ref_bt >= lead                         # no information from later than ref_time - lead
    fc_l, X_l = fc[keep], X[keep]
    groups = fc_l.groupby(["storm_id", "fips"], sort=False).indices    # pair -> row positions, time-ordered

    idx = pairs.set_index(["storm_id", "fips"]).index
    rows = [i for i, k in enumerate(idx) if k in groups]
    p = pairs.iloc[rows].reset_index(drop=True)
    Xv = X_l.to_numpy(np.float32)
    seqs = [Xv[groups[(s, f)]] for s, f in zip(p.storm_id, p.fips)]
    return {
        "pairs": p,                                         # storm_id, fips, name, year, y, split
        "seqs": seqs,                                       # list of (T_i, 29) arrays
        "last": np.stack([s[-1] for s in seqs]),            # latest snapshot, for XGBoost
        "static": S.iloc[rows].to_numpy(np.float32),
        "seq_cols": list(X.columns),
        "static_cols": list(S.columns),
    }


def split_counts(p):
    """Storms / pairs / severe pairs per split."""
    return (p.assign(severe=p.y >= SEVERE).groupby("split")
            .agg(storms=("storm_id", "nunique"), pairs=("fips", "size"), severe=("severe", "sum"))
            .reindex(["train", "val", "test"]))


if __name__ == "__main__":
    pairs, _ = load_tables()
    print("All pairs:\n", split_counts(pairs), "\n")
    for L in LEADS:
        d = build(L)
        lens = pd.Series([len(s) for s in d["seqs"]])
        print(f"Lead {L} h: x dim {len(d['seq_cols'])}, static dim {len(d['static_cols'])}, "
              f"sequence length median {lens.median():.0f} (max {lens.max()})")
        print(split_counts(d["pairs"]), "\n")
