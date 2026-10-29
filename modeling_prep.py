"""Modeling-ready tables (no models): forecast rows at fixed lead buckets, and cross-validation folds.

    .venv/bin/python modeling_prep.py      # writes data/processed/inputs/forecast_leads.parquet and data/processed/folds.json

Lead buckets are measured on each county's own clock, `ref_time_bt` (best-track Holland 34-kt arrival at the
centroid, else closest approach; see inputs_pipeline.arrival_bt_holland). For a bucket L, a pair gets the latest
advisory issued at least L hours before its reference time. That is a selection rule for evaluation only: the
reference time comes from the best track, so `actual_lead_h` is hindcast metadata, never a feature.
"""
import json
from pathlib import Path

import pandas as pd

import feature_sets as fs
import inputs_pipeline as ip

LEAD_BUCKETS = (72, 48, 24, 12)
TEMPORAL_SPLIT_YEAR = 2021                      # train <= 2021, test 2022-2025
LEADS_PATH = ip.OUT / "forecast_leads.parquet"
FOLDS_PATH = ip.PROC / "folds.json"

KEYS = ["storm_id", "fips", "synoptic_time", "advisory_time"]
META = ["lead_bucket_h", "actual_lead_h", "fc_horizon_h", "fc_closest_at_horizon", "fc_34kt_never",
        "wsp_missing", "qpf_missing", "qpf_cycle", "qpf_cycle_age_h", "psurge_inland", "psurge_no_product"]


def forecast_leads(fcast, buckets=LEAD_BUCKETS):
    """One row per (pair, lead bucket): the latest advisory with advisory_time <= ref_time_bt - L, keeping only
    strictly pre-impact rows (also before any best-track 34-kt radii arrival at the centroid)."""
    f = fcast[fcast.hrs_to_ref_bt.notna()]
    f = f[f.hrs_to_34kt_bt.isna() | (f.hrs_to_34kt_bt > 0)]
    out = []
    for L in buckets:
        c = f[f.hrs_to_ref_bt >= L].sort_values("advisory_time").groupby(["storm_id", "fips"]).tail(1)
        out.append(c.assign(lead_bucket_h=L))
    d = pd.concat(out, ignore_index=True).rename(columns={"hrs_to_ref_bt": "actual_lead_h"})
    return d[KEYS + META + fs.FC_LEAD_FEATURES].sort_values(["storm_id", "fips", "lead_bucket_h"]).reset_index(drop=True)


def lead_report(leads, pairs):
    """Pairs per bucket and the storms that lose all their pairs at each lead."""
    names = pairs.drop_duplicates("storm_id").set_index("storm_id")
    label = lambda s: f"{names.at[s, 'name']} {names.at[s, 'year']}"
    rows = []
    for L, g in leads.groupby("lead_bucket_h"):
        lost = sorted(set(pairs.storm_id) - set(g.storm_id))
        rows.append({"lead_bucket_h": L, "pairs": len(g), "pairs_pct": round(100 * len(g) / len(pairs), 1),
                     "storms": g.storm_id.nunique(), "median_actual_lead_h": round(g.actual_lead_h.median(), 1),
                     "storms_missing": ", ".join(label(s) for s in lost)})
    return pd.DataFrame(rows).sort_values("lead_bucket_h", ascending=False).reset_index(drop=True)


def make_folds(pairs, split_year=TEMPORAL_SPLIT_YEAR):
    """Leave-one-storm-out folds and a temporal holdout, with explicit test pair keys ('storm_id|fips')."""
    key = pairs.storm_id + "|" + pairs.fips
    storms = pairs.drop_duplicates("storm_id").sort_values("landfall_time")
    loso = [{"fold": i, "test_storms": [s], "name": f"{n} {y}", "n_test_pairs": int((pairs.storm_id == s).sum()),
             "test_pairs": sorted(key[pairs.storm_id == s])}
            for i, (s, n, y) in enumerate(zip(storms.storm_id, storms.name, storms.year))]
    tr, te = pairs.year <= split_year, pairs.year > split_year
    temporal = {"train_years": [int(pairs.year.min()), split_year], "test_years": [split_year + 1, int(pairs.year.max())],
                "train_storms": sorted(pairs.loc[tr, "storm_id"].unique()), "test_storms": sorted(pairs.loc[te, "storm_id"].unique()),
                "n_train_pairs": int(tr.sum()), "n_test_pairs": int(te.sum()), "test_pairs": sorted(key[te])}
    return {"description": "Folds over storms. A fold's test set is every pair (and every forecast_leads row) of its "
                           "test storms; train is everything else. Pair key = 'storm_id|fips'.",
            "leave_one_storm_out": loso, "temporal_holdout": temporal}


def main():
    pairs = pd.read_parquet(ip.OUT / "inputs_pairs.parquet")
    fcast = pd.read_parquet(ip.OUT / "inputs_forecast.parquet")
    leads = forecast_leads(fcast)
    leads.to_parquet(LEADS_PATH, index=False)
    rep = lead_report(leads, pairs)
    rep.to_csv(ip.OUT / "forecast_leads_report.csv", index=False)
    folds = make_folds(pairs)
    FOLDS_PATH.write_text(json.dumps(folds, indent=1))
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
    print(f"forecast_leads: {len(leads):,} rows -> {LEADS_PATH}")
    print(rep.to_string(index=False))
    t = folds["temporal_holdout"]
    print(f"\nfolds: {len(folds['leave_one_storm_out'])} leave-one-storm-out; temporal holdout "
          f"{t['n_train_pairs']:,} train / {t['n_test_pairs']:,} test pairs ({len(t['train_storms'])} / {len(t['test_storms'])} storms)")


if __name__ == "__main__":
    main()
