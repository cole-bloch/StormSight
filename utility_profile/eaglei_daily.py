"""Step 3: EAGLE-I 15-minute records -> one row per county-day (UTC), for every county of the 46 storms, 2014-2025.

    out          worst moment of the day (max customers out), as cnn/history_features.py daily_year()
    n15_ge1pct   number of 15-min records with >= 1% of the county's customers out (x 0.25 h = hours out)
    n15          number of 15-min records that day (a county with no record has no reported outage)

Files: data/raw/eaglei/ for 2014-2021, data/raw/eaglei_figshare/ for 2022-2025 (the figshare 2022 file is the fuller
one: 1.19 GB vs 1.03 GB, the other ends in Nov 2022). Streamed with pyarrow (never a whole file in pandas).
Customers = modeling_table customers (Anthony's denominator: first row per county).

    .venv/bin/python utility_profile/eaglei_daily.py         -> utility_profile/data/eaglei_daily.parquet
"""
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from joblib import Parallel, delayed

from harness import HERE, ROOT

OUT = HERE / "data/eaglei_daily.parquet"


def files():
    f = {y: ROOT / f"data/raw/eaglei/eaglei_outages_{y}.csv" for y in range(2014, 2022)}
    f.update({y: ROOT / f"data/raw/eaglei_figshare/eaglei_outages_{y}.csv" for y in range(2022, 2026)})
    return f


def customers():
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["fips", "customers"])
    return mt.drop_duplicates("fips").set_index("fips").customers


def reduce_year(path, cust):
    header = path.open().readline().strip().split(",")
    out_col = next(c for c in ("sum", "customers_out") if c in header)
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                            convert_options=pacsv.ConvertOptions(
                                include_columns=["fips_code", out_col, "run_start_time"],
                                column_types={"fips_code": pa.string(), out_col: pa.float64(),
                                              "run_start_time": pa.timestamp("s")}))
    keep = pa.array(sorted(cust.index), pa.string())
    thr = (0.01 * cust).to_dict()
    parts, days_all = [], []
    for b in reader:
        f = pc.utf8_lpad(b["fips_code"], 5, "0")
        day = pc.floor_temporal(b["run_start_time"], unit="day")
        days_all.append(pa.table({"day": day}).group_by("day").aggregate([("day", "count")]).to_pandas())
        m = pc.is_in(f, value_set=keep)
        if not pc.any(m).as_py():
            continue
        t = pa.table({"fips": f, "out": b[out_col], "day": day}).filter(m).to_pandas()
        t["ge1"] = (t.out >= t.fips.map(thr)).astype(np.int32)
        parts.append(t.groupby(["fips", "day"], as_index=False).agg(out=("out", "max"), n15_ge1pct=("ge1", "sum"),
                                                                    n15=("out", "size")))
    d = pd.concat(parts, ignore_index=True)
    d = d.groupby(["fips", "day"], as_index=False).agg(out=("out", "max"), n15_ge1pct=("n15_ge1pct", "sum"),
                                                        n15=("n15", "sum"))
    da = pd.concat(days_all).groupby("day", as_index=False).day_count.sum().rename(columns={"day_count": "records"})
    return d, da


if __name__ == "__main__":
    t0 = time.time()
    cust = customers()
    fs = files()
    res = Parallel(n_jobs=4, verbose=5)(delayed(reduce_year)(fs[y], cust) for y in sorted(fs))
    d = pd.concat([r[0] for r in res], ignore_index=True)
    d = d.groupby(["fips", "day"], as_index=False).agg(out=("out", "max"), n15_ge1pct=("n15_ge1pct", "sum"),
                                                        n15=("n15", "sum"))
    d.to_parquet(OUT, index=False)
    da = pd.concat([r[1] for r in res]).groupby("day", as_index=False).records.sum()
    da.to_parquet(HERE / "data/eaglei_records_per_day.parquet", index=False)
    print(f"{len(d):,} county-days, {d.fips.nunique()} counties, {d.day.min()} .. {d.day.max()}, "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)
