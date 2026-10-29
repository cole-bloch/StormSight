"""Label sanity check: our EAGLE-I peak customers out per state vs. DOE situation reports / news, for five storms.

    .venv/bin/python label_check.py        # writes data/processed/inputs/label_sanity_check.csv and label_cleaning_steps.csv

Two numbers per (storm, state), both over the modeling pairs only (counties within 300 km of the >= 34-kt track
with a usable label):
- simultaneous_peak: max over time of the state's summed 15-min county outages (comparable to a DOE state peak);
- sum_county_peaks: sum of each county's own peak (what the label table adds up to; always >= the above).
Flag: |simultaneous_peak / reference - 1| > 25%. A reference that is only a snapshot count (a lower bound on the
true peak) is flagged only if ours falls more than 25% below it.
"""
import numpy as np
import pandas as pd

import inputs_pipeline as ip
import outage_pipeline as op

STORMS = {"AL142018": "Michael", "AL092021": "Ida", "AL092022": "Ian", "AL022024": "Beryl", "AL092024": "Helene"}
DOE = "https://www.energy.gov/sites/default/files/"
# (storm_id, state, reference customers out, kind, source)
REFERENCE = [
    ("AL142018", "FL", 400_666, "peak", DOE.replace("default", "prod") + "2018/10/f56/Michael%20DOE%20Event%20Summary%20Report%20%234%20Afternoon%20October%2011%2C%202018.pdf"),
    ("AL142018", "GA", 470_410, "peak", DOE.replace("default", "prod") + "2018/10/f56/Michael%20DOE%20Event%20Summary%20Report%20%236%20Afternoon%20October%2012%2C%202018.pdf"),
    ("AL142018", "AL", 87_706, "lower bound", DOE + "2018/10/f56/Michael%20DOE%20Event%20Summary%20Report%20%234%20Afternoon%20October%2011%2C%202018_0.pdf"),
    ("AL142018", "NC", 587_818, "peak", DOE.replace("default", "prod") + "2018/10/f56/Michael%20DOE%20Event%20Summary%20Report%20%236%20Afternoon%20October%2012%2C%202018.pdf"),
    ("AL142018", "SC", 128_493, "peak", DOE.replace("default", "prod") + "2018/10/f56/Michael%20DOE%20Event%20Summary%20Report%20%234%20Afternoon%20October%2011%2C%202018.pdf"),
    ("AL142018", "VA", 572_666, "peak", DOE.replace("default", "prod") + "2018/10/f56/Michael%20DOE%20Event%20Summary%20Report%20%236%20Afternoon%20October%2012%2C%202018.pdf"),
    ("AL092021", "LA", 1_075_158, "peak", DOE + "2021-09/TLP-WHITE_DOE%20Situation%20Update_Hurricane%20Ida_5.pdf"),
    ("AL092021", "MS", 148_850, "peak", DOE + "2021-09/TLP-WHITE_DOE%20Situation%20Update_Hurricane%20Ida_5.pdf"),
    ("AL092022", "FL", 2_700_000, "peak", DOE + "2022-09/TLP-CLEAR_Ian_DOE%20Situation%20Update_4_CLEAN_0.pdf"),
    ("AL092022", "SC", 243_000, "lower bound", DOE + "2022-09/Ian_DOE%20Situation_Update_6.pdf"),
    ("AL092022", "NC", 326_000, "lower bound", DOE + "2022-10/TLP-CLEAR_Ian_DOE%20Situation%20Update_7%20CLEAN.pdf"),
    ("AL092022", "VA", 100_000, "lower bound", DOE + "2022-10/TLP-CLEAR_Ian_DOE%20Situation%20Update_7%20CLEAN.pdf"),
    ("AL022024", "TX", 2_800_000, "peak", DOE + "2024-07/TLP-CLEAR-DOE-Situation-Report-Beryl-02-clean.pdf"),
    ("AL092024", "FL", 1_323_821, "peak", DOE + "2024-10/Hurricane%20Helene%20Situation%20Report%205.pdf"),
    ("AL092024", "GA", 1_100_015, "peak", DOE + "2024-10/Hurricane%20Helene%20Situation%20Report%205.pdf"),
    ("AL092024", "SC", 1_372_295, "peak", DOE + "2024-10/Hurricane%20Helene%20Situation%20Report%205.pdf"),
    ("AL092024", "NC", 1_004_273, "peak", DOE + "2024-10/Hurricane%20Helene%20Situation%20Report%205.pdf"),
    ("AL092024", "VA", 243_827, "peak", DOE + "2024-10/Hurricane%20Helene%20Situation%20Report%205.pdf"),
]
TOL = 0.25


def _clean(win):
    """Same doubled-reading fix as outage_pipeline.build_labels."""
    win = win.sort_values(["fips", "time"])
    g = win.groupby("fips").customers_out
    prev, nxt = g.shift(1), g.shift(-1)
    nbr = np.fmax(prev, nxt)
    doubled = prev.notna() & nxt.notna() & (win.customers_out / nbr).between(1.9, 2.1)
    return win.assign(clean=win.customers_out.where(~doubled, nbr))


def state_peaks():
    hurdat, counties, fixes, storms, denom = ip.load_context()
    base = ip.base_pairs(counties, fixes, storms, denom)
    # reproduce base_pairs' scan arguments exactly so the cached EAGLE-I extracts are reused
    st = storms.loc[sorted(base.storm_id.unique())]
    allp = op.build_pairs(st, fixes, counties, min_kt=34)
    files = op.eaglei_files()
    out = []
    for sid, name in STORMS.items():
        s = st.loc[sid]
        ys, yp = st[st.year == s.year], allp[allp.year == s.year]
        rows, _ = op.scan_eaglei(s.year, files[s.year], set(yp.fips), list(zip(ys.win_start, ys.win_end)))
        b = base[base.storm_id == sid]
        win = rows[rows.fips.isin(b.fips) & rows.time.between(s.win_start, s.win_end)].dropna(subset=["customers_out"])
        win = _clean(win).merge(b[["fips", "state"]], on="fips")
        sim = win.groupby(["state", "time"]).clean.sum().groupby("state").max()
        tot = b.groupby("state").agg(n_pairs=("fips", "size"), sum_county_peaks=("peak_customers_out", "sum"),
                                     customers=("customers", "sum"))
        tot["simultaneous_peak"] = sim
        out.append(tot.reset_index().assign(storm_id=sid, storm=f"{name} {s.year}"))
    return pd.concat(out, ignore_index=True)


def compare(ours):
    ref = pd.DataFrame(REFERENCE, columns=["storm_id", "state", "reference", "reference_kind", "source"])
    d = ref.merge(ours, on=["storm_id", "state"], how="left")
    d["ratio"] = d.simultaneous_peak / d.reference
    d["pct_diff"] = (100 * (d.ratio - 1)).round(1)
    d["flag"] = np.where(d.reference_kind == "peak", (d.ratio - 1).abs() > TOL, d.ratio < 1 - TOL)
    cols = ["storm", "state", "n_pairs", "simultaneous_peak", "sum_county_peaks", "reference", "reference_kind",
            "pct_diff", "flag", "source"]
    return d[cols]


LOCAL_2022 = {"last_time": pd.Timestamp("2022-11-12 18:30")}       # the early local 2022 EAGLE-I file


def cleaning_summary():
    """Before/after counts for each label-cleaning step, recomputed over the 46 modeling storms from the cached
    EAGLE-I extracts (same calls as inputs_pipeline.base_pairs, before the usable-label filter)."""
    hurdat, counties, fixes, storms, denom = ip.load_context()
    base = ip.base_pairs(counties, fixes, storms, denom)
    st = storms.loc[sorted(base.storm_id.unique())]
    allp = op.build_pairs(st, fixes, counties, min_kt=34)
    files = op.eaglei_files()
    rows, seen, rng = [], {}, {}
    for y in sorted(set(st.year)):
        ys, yp = st[st.year == y], allp[allp.year == y]
        r, meta = op.scan_eaglei(y, files[y], set(yp.fips), list(zip(ys.win_start, ys.win_end)))
        rows.append(r); seen[y] = set(meta["fips_seen"]); rng[y] = (meta["first_time"], meta["last_time"])
    lab = op.build_labels(allp, pd.concat(rows, ignore_index=True), seen, rng, denom)
    usable = lab.label_status.isin(ip.USABLE) & ~lab.window_truncated
    mcc = lab.fips.map(denom.set_index("fips").customers_mcc)
    frac_mcc = lab.peak_customers_out / mcc
    nicole = lab[lab.storm_id == "AL172022"]
    ct = lab[lab.state == "CT"]
    y17 = lab[lab.year == 2017]
    no_rows17 = y17[y17.n_eaglei_rows == 0]
    out = [
        ("Blank EAGLE-I rows", "rows in storm windows with a blank customers_out",
         f"{lab.attrs['n_blank_dropped']:,} blank rows", "dropped (0 left)"),
        ("Doubled readings", "snapshots 1.9-2.1x both neighbours (feed artifact) replaced by the larger neighbour",
         f"sum of pair peaks {lab.peak_customers_out_raw.sum():,.0f}",
         f"{lab.attrs['n_doubled_fixed']:,} snapshots fixed; sum {lab.peak_customers_out.sum():,.0f}; "
         f"{int((lab.peak_customers_out < lab.peak_customers_out_raw).sum()):,} pair peaks lowered"),
        ("Customer-total fallback", "EAGLE-I MCC denominator replaced by population x median ratio when "
         "customers/resident is outside 0.2-2.0 or MCC is missing",
         f"{int(mcc.isna().sum())} pairs without a denominator; {int((frac_mcc > 1).sum())} pairs with peak_frac > 1",
         f"0 without; {int((lab.peak_frac > 1).sum())} with peak_frac > 1; "
         f"{int((lab.customers_source != 'MCC').sum())} pairs use the fallback"),
        ("Connecticut FIPS", "EAGLE-I uses the 8 legacy CT counties; 2022+ Census files use planning regions",
         f"{len(ct)} CT pairs, 0 join to EAGLE-I", f"{len(ct)} CT pairs, {int((ct.label_status == 'observed').sum())} with EAGLE-I rows"),
        ("Nicole cutoff", "the early local 2022 file ends 2022-11-12 18:30, inside Nicole's window (to 2022-11-17)",
         f"{len(nicole)} Nicole pairs, all window-truncated (excluded)",
         f"{int(usable[nicole.index].sum())} usable with the full figshare 2022 file"),
        ("2017 coverage", "no coverage_history before 2018; a county with no rows counts as zero only if it "
         "reports elsewhere in that year's file",
         f"{len(no_rows17):,} 2017 pairs with no rows, all treated as zero",
         f"{int((no_rows17.label_status == 'likely_zero').sum()):,} likely zero, "
         f"{int((no_rows17.label_status == 'likely_uncovered').sum()):,} uncovered (excluded)"),
        ("Usable-label filter", "observed or likely-zero label, untruncated window",
         f"{len(lab):,} candidate pairs", f"{int(usable.sum()):,} modeling pairs"),
    ]
    return pd.DataFrame(out, columns=["step", "rule", "before", "after"])


def main():
    d = compare(state_peaks())
    d.to_csv(ip.OUT / "label_sanity_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.drop(columns="source").to_string(index=False))
    print(f"\nflagged (> {TOL:.0%} off): {int(d.flag.sum())} of {len(d)}")
    c = cleaning_summary()
    c.to_csv(ip.OUT / "label_cleaning_steps.csv", index=False)
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
