"""One table for the final report: ours against the NOAA-fed model and weather only, in every setting that was run.

    .venv/bin/python homemade/summary.py   -> homemade/results/final_comparison.csv
Rows come from results/outage2_*.csv and realtime_*.csv (nothing is recomputed). Per storm-county predictions of every
row, the NOAA-fed model included, are in results/pred2_<version>[_L<lead>][_pc].parquet.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V = "pictures_global_unet"
SETTINGS = [("12 h before landfall (headline)", f"outage2_{V}.csv"), ("6 h before landfall", f"outage2_{V}_L6.csv"),
            ("24 h before landfall", f"outage2_{V}_L24.csv"), ("36 h before landfall", f"outage2_{V}_L36.csv"),
            ("48 h before landfall", f"outage2_{V}_L48.csv"), ("12 h before the storm reaches each county", f"outage2_{V}_L12_pc.csv"),
            ("12 h before landfall, strict clock", "outage2_strict2.csv"), ("12 h before landfall, real-time split", f"realtime_{V}.csv")]
NAMES = {"weather only (no storm information)": "weather and county data only", "weather only": "weather and county data only",
         "our path, single forecast": "ours: single path", "+ our own wind chances": "ours: Monte Carlo + wind chances",
         "ours (Monte Carlo + wind chances)": "ours: Monte Carlo + wind chances",
         "+ county U-Net land measures (final)": "ours: final (+ county U-Net land measures)",
         "ours + county U-Net land measures (final)": "ours: final (+ county U-Net land measures)",
         "NOAA's hurricane forecast (recommended model)": "NOAA-fed model", "NOAA's hurricane forecast": "NOAA-fed model",
         "NOAA's hurricane forecast + county U-Net land measures": "NOAA-fed model + county U-Net land measures"}
COLS = {"mae_w": "error_per_100", "removed_w": "error_removed_pct", "hit_w": "hit_rate_pct",
        "vs_noaa_d_removed_w": "removed_vs_noaa", "vs_noaa_d_removed_w_lo": "removed_vs_noaa_lo", "vs_noaa_d_removed_w_hi": "removed_vs_noaa_hi",
        "vs_noaa_d_hit_w": "hit_vs_noaa", "vs_noaa_d_hit_w_lo": "hit_vs_noaa_lo", "vs_noaa_d_hit_w_hi": "hit_vs_noaa_hi",
        "vs_noaa_land_d_removed_w": "removed_vs_noaa_with_land", "vs_noaa_land_d_removed_w_lo": "removed_vs_noaa_with_land_lo",
        "vs_noaa_land_d_removed_w_hi": "removed_vs_noaa_with_land_hi"}


def main():
    out = []
    for setting, f in SETTINGS:
        if not (HERE / "results" / f).exists():
            print("missing", f)
            continue
        d = pd.read_csv(HERE / "results" / f)
        d = d[d.model.isin(NAMES)]
        t = d[[c for c in COLS if c in d]].rename(columns=COLS).round(2)
        t.insert(0, "model", d.model.map(NAMES).to_numpy())
        t.insert(0, "setting", setting)
        out.append(t)
    out = pd.concat(out, ignore_index=True)
    out.to_csv(HERE / "results/final_comparison.csv", index=False)
    print(out[["setting", "model", "error_per_100", "error_removed_pct", "hit_rate_pct", "removed_vs_noaa", "removed_vs_noaa_lo", "removed_vs_noaa_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
