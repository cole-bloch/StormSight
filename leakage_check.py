"""Automated leakage tests for the modeling tables. Exit code 1 if any test FAILs.

    .venv/bin/python leakage_check.py      # also writes data/processed/inputs/leakage_check.json

(a) no forecast column uses information after its advisory time
(b) no feature is derived from EAGLE-I outages
(c) no county-storm pair appears in two folds' test sets
(d) best-track/hindcast and forecast columns are never mixed in one feature set
"""
import json
import sys

import numpy as np
import pandas as pd

import feature_sets as fs
import inputs_pipeline as ip
import modeling_prep as mp

RESULTS = []


def check(test, name, ok, detail=""):
    RESULTS.append({"test": test, "name": name, "result": "PASS" if ok else "FAIL", "detail": detail})


def load():
    pairs = pd.read_parquet(ip.OUT / "inputs_pairs.parquet")
    fcast = pd.read_parquet(ip.OUT / "inputs_forecast.parquet")
    leads = pd.read_parquet(mp.LEADS_PATH)
    tracks = pd.read_parquet(ip.OUT / "nhc_ofcl_tracks.parquet")
    folds = json.loads(mp.FOLDS_PATH.read_text())
    return pairs, fcast, leads, tracks, folds


# ------------------------------------------------------------------ (a)
def test_a(fcast, leads, tracks, perturb_storm="AL092022"):
    lag = (fcast.advisory_time - fcast.synoptic_time) / pd.Timedelta(hours=1)
    check("a", "advisory_time = synoptic_time + 3 h on every forecast row", bool((lag == 3).all()),
          f"lags seen: {sorted(lag.unique())}")
    tau_ok = (tracks.tau >= 0) & (tracks.valid_time == tracks.synoptic_time + pd.to_timedelta(tracks.tau, unit="h"))
    check("a", "OFCL track points are forecasts (tau >= 0, valid = synoptic + tau)", bool(tau_ok.all()),
          f"{int((~tau_ok).sum())} bad rows")
    q = fcast[fcast.qpf_cycle.notna()]
    lat_ok = q.qpf_cycle + ip.QPF_LATENCY <= q.synoptic_time
    check("a", "WPC QPF cycle started >= 6 h before the synoptic time", bool(lat_ok.all()),
          f"{int((~lat_ok).sum())} rows violate; max cycle age {q.qpf_cycle_age_h.max():.0f} h")
    syn = set(map(tuple, tracks[["storm_id", "synoptic_time"]].drop_duplicates().to_numpy()))
    for name in ["nhc_wind_probabilities", "nhc_psurge", "wpc_qpf"]:
        t = pd.read_parquet(ip.OUT / f"{name}.parquet")
        extra = set(map(tuple, t[["storm_id", "synoptic_time"]].drop_duplicates().to_numpy())) - syn
        check("a", f"{name}: every product is keyed to an advisory's own synoptic time", not extra,
              f"{len(extra)} product times without a matching advisory")
    lead_ok = (leads.actual_lead_h >= leads.lead_bucket_h) & (leads.actual_lead_h > 0)
    check("a", "forecast_leads: every row issued >= its lead bucket before the county reference time (pre-impact)",
          bool(lead_ok.all()), f"{int((~lead_ok).sum())} rows violate")
    elig = fcast[(fcast.hrs_to_34kt_bt.isna() | (fcast.hrs_to_34kt_bt > 0))]
    latest = pd.concat([elig[elig.hrs_to_ref_bt >= L].groupby(["storm_id", "fips"]).advisory_time.max()
                        .rename("latest").reset_index().assign(lead_bucket_h=L) for L in mp.LEAD_BUCKETS])
    j = leads.merge(latest, on=["storm_id", "fips", "lead_bucket_h"], how="outer", indicator=True)
    ok = (j._merge == "both") & (j.advisory_time == j.latest)
    check("a", "forecast_leads: each row is the latest eligible advisory, and no eligible pair-bucket is missing",
          bool(ok.all()), f"{int((~ok).sum())} mismatches over {len(j):,} pair-buckets")
    check("a", "forecast_leads: every feature column is a forecast column",
          all(fs.is_forecast(c) for c in fs.FC_LEAD_FEATURES), "")
    _perturbation(fcast, perturb_storm)


def _perturbation(fcast, sid):
    """Recompute one storm's forecast features after corrupting (1) every best-track fix after its first advisory
    and (2) the last advisory's own forecast. Forecast columns of all other advisories must not change."""
    hurdat, counties, fixes, storms, denom = ip.load_context()
    base = ip.base_pairs(counties, fixes, storms, denom).merge(counties[["fips", "cx", "cy"]], on="fips")
    tracks = pd.read_parquet(ip.OUT / "nhc_ofcl_tracks.parquet")
    b = base[base.storm_id == sid]
    tr = tracks[tracks.storm_id == sid].copy()
    syns = sorted(tr.synoptic_time.unique())
    t0 = syns[0] + ip.ISSUE_LAG
    fx = fixes.copy()
    m = (fx.storm_id == sid) & (fx.time > t0)
    fx.loc[m, "y"] += 300_000                      # move the "future" best track 300 km north
    fx.loc[m, "vmax_kt"] *= 0.5
    last = tr.synoptic_time == syns[-1]
    tr.loc[last, "lat"] += 3.0                     # corrupt the latest advisory
    tr.loc[last, "vmax_kt"] *= 0.5
    pts = ip.county_points(counties[counties["fips"].isin(b.fips)])
    new = ip.forecast_features.fn(b, fx, storms, tr, pts)
    old = fcast[fcast.storm_id == sid]
    cols = [c for c in new.columns if fs.is_forecast(c) and c in old.columns and c != "fc_34kt_never"]
    k = ["storm_id", "fips", "synoptic_time"]
    j = old[k + cols].merge(new[k + cols], on=k, suffixes=("_old", "_new"))
    keep = j.synoptic_time != syns[-1]
    diff = {c: float(np.nanmax(np.abs(j.loc[keep, c + "_old"].astype(float) - j.loc[keep, c + "_new"].astype(float))))
            for c in cols if j[c + "_old"].dtype != object}
    worst = max(diff.values())
    changed_last = bool((j.loc[~keep, "fc_dist_km_old"] - j.loc[~keep, "fc_dist_km_new"]).abs().max() > 1)
    check("a", f"perturbation ({sid}): corrupting the future best track and the latest advisory leaves every other "
               f"advisory's forecast columns unchanged", worst < 1e-6 and changed_last,
          f"{len(cols)} columns x {int(keep.sum()):,} rows; max abs change {worst:.2g}; latest advisory changed: {changed_last}")


# ------------------------------------------------------------------ (b)
def test_b(pairs):
    for name, cols in fs.FEATURE_SETS.items():
        bad = sorted(set(cols) & set(fs.LABEL_COLUMNS))
        check("b", f"{name}: no label / EAGLE-I column is a feature", not bad, ", ".join(bad))
    cols = [c for c in fs.FEATURES if c in pairs]
    rho = pairs[cols + ["peak_frac_clipped", "peak_customers_out"]].corr("spearman")
    near = rho.loc[cols, ["peak_frac_clipped", "peak_customers_out"]].abs().max(1)
    check("b", "no feature is a near-copy of the label (|Spearman| < 0.9 with peak_frac and peak customers out)",
          bool((near < 0.9).all()), f"max |rho| = {near.max():.2f} ({near.idxmax()})")
    static = [c for c in fs.STATIC if c in pairs and c != "landfall_month"]
    nun = pairs.groupby(["fips", "vintage"])[static].nunique(dropna=False).max()
    check("b", "static features are identical for a county across storms of the same vintage (cannot encode outcomes)",
          bool((nun <= 1).all()), ", ".join(nun[nun > 1].index) or f"{len(static)} columns checked")
    prov = {c: ("eaglei" if c in fs.LABEL_COLUMNS else "other") for c in fs.FEATURES}
    check("b", "the EAGLE-I customer count (label denominator) is not used as exposure",
          "customers" not in fs.FEATURES and all(v == "other" for v in prov.values()), "population (Census) used instead")


# ------------------------------------------------------------------ (c)
def test_c(pairs, leads, folds):
    loso = folds["leave_one_storm_out"]
    seen = pd.Series([p for f in loso for p in f["test_pairs"]])
    dup = seen[seen.duplicated()]
    check("c", "leave-one-storm-out: no pair in two folds' test sets", dup.empty, f"{len(dup)} duplicates")
    keys = set(pairs.storm_id + "|" + pairs.fips)
    check("c", "leave-one-storm-out: every pair is tested exactly once", set(seen) == keys and len(seen) == len(keys),
          f"{len(seen):,} test pairs vs {len(keys):,} pairs")
    st = pd.Series([s for f in loso for s in f["test_storms"]])
    check("c", "leave-one-storm-out: each storm is one fold's test storm", not st.duplicated().any(), f"{len(st)} folds")
    t = folds["temporal_holdout"]
    check("c", "temporal holdout: train and test storms are disjoint and test is 2022-2025",
          not set(t["train_storms"]) & set(t["test_storms"])
          and set(pairs[pairs.storm_id.isin(t["test_storms"])].year) <= set(range(2022, 2026)), "")
    lk = set(leads.storm_id + "|" + leads.fips)
    check("c", "forecast_leads rows all belong to known pairs (so storm folds apply to them)", lk <= keys,
          f"{len(lk - keys)} unknown")


# ------------------------------------------------------------------ (d)
def test_d(pairs, leads):
    for name, cols in fs.FEATURE_SETS.items():
        h = [c for c in cols if fs.is_hindcast(c)]
        f = [c for c in cols if fs.is_forecast(c)]
        check("d", f"{name}: not both hindcast and forecast columns", not (h and f),
              f"{len(h)} hindcast, {len(f)} forecast" + (f"; e.g. {h[:3]} with {f[:3]}" if h and f else ""))
        # forecast_leads carries only forecast columns; static features are joined from the pairs table
        avail = set(pairs.columns) | (set(leads.columns) if name == "forecast_leads" else set())
        miss = [c for c in cols if c not in avail]
        where = "forecast_leads + static columns of inputs_pairs" if name == "forecast_leads" else "inputs_pairs"
        check("d", f"{name}: every listed column exists in {where}", not miss, ", ".join(miss))
        if name == "forecast_leads":
            clash = set(leads.columns) & set(pairs.columns) - {"storm_id", "fips"}
            check("d", "forecast_leads joins to inputs_pairs on (storm_id, fips) without column clashes", not clash,
                  ", ".join(sorted(clash)))
    meta_bt = [c for c in leads.columns if fs.is_hindcast(c)]
    check("d", "forecast_leads: the only hindcast column is evaluation metadata (actual_lead_h)",
          set(meta_bt) <= {"actual_lead_h"} and not set(meta_bt) & set(fs.FEATURE_SETS["forecast_leads"]),
          ", ".join(meta_bt))


def main():
    pairs, fcast, leads, tracks, folds = load()
    test_a(fcast, leads, tracks)
    test_b(pairs)
    test_c(pairs, leads, folds)
    test_d(pairs, leads)
    r = pd.DataFrame(RESULTS)
    (ip.OUT / "leakage_check.json").write_text(json.dumps(RESULTS, indent=1))
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 110)
    print(r.to_string(index=False))
    n_fail = int((r.result == "FAIL").sum())
    print(f"\n{len(r) - n_fail} PASS, {n_fail} FAIL")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
