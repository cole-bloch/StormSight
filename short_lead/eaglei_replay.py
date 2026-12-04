"""EAGLE-I 15-minute records for the 46 storms' label windows, for the honest replay of observed outages (Phase 5).

The window-filtered rows the label pipeline already scanned (data/processed/eaglei_cache/, written by
outage_pipeline.scan_eaglei) are reused: data/raw/eaglei/ for 2016-2021 and data/raw/eaglei_figshare/ for 2022-2025.
(data/processed/eaglei_filtered.parquet covers only mid-2017 to 2022, so it cannot be used for 2016 or 2023-2025.)

    rows()              -> storm_id, fips, time, customers_out (raw), sorted
    observed(t_cut)     -> per pair, the cleaned outage history up to t_cut (Phase 5)
    verify()            -> recompute every label with outage_pipeline.build_labels()'s rules and compare

    .venv/bin/python short_lead/eaglei_replay.py        (runs verify)
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "data/eaglei_storms.parquet"
KEY = ["storm_id", "fips"]


def _cache_files():
    best = {}
    for f in glob.glob(str(ROOT / "data/processed/eaglei_cache/*.json")):
        j = json.loads(Path(f).read_text())
        y = int(j["year"])
        src = "eaglei_figshare" if y >= 2022 else "eaglei/"
        p = Path(f.replace(".json", ".parquet"))
        if src in j["file"] and (y not in best or p.stat().st_size > best[y].stat().st_size):
            best[y] = p
    return best


def rows():
    if OUT.exists():
        return pd.read_parquet(OUT)
    m = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["year", "win_start", "win_end"])
    files = _cache_files()
    parts = []
    for y, g in m.groupby("year"):
        e = pd.read_parquet(files[y]).dropna(subset=["customers_out"])
        w = e.merge(g, on="fips").query("win_start <= time <= win_end")
        parts.append(w[KEY + ["time", "customers_out"]])
    r = pd.concat(parts, ignore_index=True).sort_values(KEY + ["time"]).reset_index(drop=True)
    r["time"] = r.time.astype("datetime64[ns]")
    r.to_parquet(OUT, index=False)
    return r


def clean(r):
    """build_labels() doubled-reading rule: a reading 1.9-2.1x BOTH neighbours is replaced by the larger neighbour.
    Applied to whatever rows are given (in the replay: only rows already reported), so it never looks ahead."""
    g = r.groupby(KEY, sort=False).customers_out
    prev, nxt = g.shift(1), g.shift(-1)
    nbr = np.fmax(prev, nxt)
    doubled = prev.notna() & nxt.notna() & (r.customers_out / nbr).between(1.9, 2.1)
    return r.customers_out.where(~doubled, nbr)


def verify():
    r = rows()
    r = r.assign(clean=clean(r))
    pk = r.groupby(KEY).clean.max().rename("peak").reset_index()
    m = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet",
                        columns=KEY + ["label_status", "peak_customers_out", "y", "customers"]).merge(pk, on=KEY, how="left")
    obs = m.label_status == "observed"
    ok = np.isclose(m.peak[obs], m.peak_customers_out[obs])
    print(f"{len(r):,} rows; observed pairs {obs.sum()}, peaks reproduced {ok.sum()} ({ok.mean():.2%}); "
          f"likely_zero pairs with rows: {m[~obs].peak.notna().sum()}")
    bad = m[obs][~ok]
    if len(bad):
        print(bad.groupby("storm_id").size().sort_values(ascending=False).head(10).to_string())
    return ok.mean()


if __name__ == "__main__":
    verify()
