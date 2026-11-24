"""Each county's own outage history, measured only from the time before each storm (honest).

Two kinds of history:

  ordinary days   EAGLE-I records outages every 15 minutes in every county, on ordinary days as well
                  as during hurricanes. For each storm and county, the two years before the storm's
                  outage window (leaving out the windows of our 46 hurricanes) show how easily that
                  county loses power: on what share of days more than 0.1%, 1% and 5% of customers
                  were out, the typical bad day (99th percentile) and the worst day. This is far more
                  local than the EIA reliability numbers, which describe a whole utility at once.
  past hurricanes How badly the county did in earlier hurricanes in our table: the number of earlier
                  storms, the worst and the average share of customers out.
                  (In the leave-one-storm-out test a training storm's history can include the held-out
                  storm if it came earlier; the held-out storm's own features never use its outcome.)

Stage 1 downloads each yearly EAGLE-I file, reduces it to the worst moment of each day in each
county, and deletes it. Stage 2 builds the features and scores them leave-one-storm-out.

    .venv/bin/python cnn/history_features.py
Outputs in data/processed/cnn/: eaglei_daily.parquet, history_storm_county.parquet,
history_eval_summary.csv, history_eval_per_storm.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from build_table import FS_DIR, fetch, figshare_files

CNN = op.PROC / "cnn"
DAILY = CNN / "eaglei_daily.parquet"
YEARS = range(2014, 2025)
PRIOR_DAYS = 730
HIST = ["h_days_01", "h_days_1", "h_days_5", "h_p99", "h_max", "h_mean"]
PAST = ["ph_n", "ph_max_y", "ph_mean_y"]


def daily_year(path, fips):
    """Worst moment of each day for each county in one yearly file."""
    header = path.open().readline().strip().split(",")
    out_col = next(c for c in ("sum", "customers_out") if c in header)
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                            convert_options=pacsv.ConvertOptions(
                                include_columns=["fips_code", out_col, "run_start_time"],
                                column_types={"fips_code": pa.string(), out_col: pa.float64(),
                                              "run_start_time": pa.timestamp("s")}))
    keep = pa.array(sorted(fips), pa.string())
    parts = []
    for b in reader:
        f = pc.utf8_lpad(b["fips_code"], 5, "0")
        m = pc.is_in(f, value_set=keep)
        if not pc.any(m).as_py():
            continue
        t = pa.table({"fips": f, "out": b[out_col], "day": pc.floor_temporal(b["run_start_time"], unit="day")}).filter(m)
        parts.append(t.group_by(["fips", "day"]).aggregate([("out", "max")]).to_pandas())
    d = pd.concat(parts, ignore_index=True)
    return d.groupby(["fips", "day"], as_index=False).out_max.max().rename(columns={"out_max": "out"})


def build_daily(fips):
    if DAILY.exists():
        return pd.read_parquet(DAILY)
    fs = figshare_files()
    out = []
    for y in YEARS:
        f = fs[f"eaglei_outages_{y}.csv"]
        print(f"EAGLE-I {y}: downloading {f['size'] / 1e9:.2f} GB", flush=True)
        path = fetch(f)
        out.append(daily_year(path, fips))
        path.unlink()
        print(f"  {len(out[-1]):,} county-days", flush=True)
    d = pd.concat(out, ignore_index=True)
    d.to_parquet(DAILY, index=False)
    return d


def history_features(d, daily):
    """One row per storm-county pair, from the PRIOR_DAYS days before the storm's window."""
    cust = d.drop_duplicates("fips").set_index("fips").customers
    daily = daily[daily.fips.isin(cust.index)].dropna(subset=["out"]).copy()   # days with only blank records
    daily["frac"] = (daily.out / daily.fips.map(cust)).clip(0, 1)
    wins = d.drop_duplicates("storm_id")[["storm_id", "win_start", "win_end", "landfall_time"]]
    storm_day = np.zeros(len(daily), bool)                 # days inside any of our hurricane windows
    for _, w in wins.iterrows():
        storm_day |= ((daily.day >= w.win_start.floor("D")) & (daily.day <= w.win_end)).to_numpy()
    ordinary = daily[~storm_day]
    seen_days = ordinary.groupby("fips").day.apply(lambda s: s.to_numpy()).to_dict()
    by_fips = {f: g for f, g in ordinary.groupby("fips")}
    rows = []
    for _, w in wins.iterrows():
        end = w.win_start.floor("D")
        start = end - pd.Timedelta(days=PRIOR_DAYS)
        # number of ordinary days in the period (hurricane-window days are left out of both counts)
        n_days = sum(1 for day in pd.date_range(start, end - pd.Timedelta(days=1))
                     if not ((wins.win_start.dt.floor("D") <= day) & (wins.win_end >= day)).any())
        for f in d.loc[d.storm_id == w.storm_id, "fips"]:
            g = by_fips.get(f)
            g = g[(g.day >= start) & (g.day < end)] if g is not None else None
            if g is None or len(g) == 0:
                rows.append({"storm_id": w.storm_id, "fips": f})
                continue
            v = np.zeros(n_days)
            top = np.sort(g.frac.to_numpy())[::-1][:n_days]
            v[:len(top)] = top
            rows.append({"storm_id": w.storm_id, "fips": f, "h_days_01": (v > 0.001).mean(), "h_days_1": (v > 0.01).mean(),
                         "h_days_5": (v > 0.05).mean(), "h_p99": np.quantile(v, 0.99), "h_max": v.max(), "h_mean": v.mean()})
    h = pd.DataFrame(rows)
    # past hurricanes in our table, strictly earlier than this storm
    t = d[["storm_id", "fips", "landfall_time", "y"]]
    past = []
    for _, w in wins.iterrows():
        e = t[t.landfall_time < w.landfall_time - pd.Timedelta(days=3)]
        g = e.groupby("fips").y.agg(ph_n="size", ph_max_y="max", ph_mean_y="mean").reset_index()
        past.append(g.assign(storm_id=w.storm_id))
    h = h.merge(pd.concat(past), on=["storm_id", "fips"], how="left")
    h["ph_n"] = h.ph_n.fillna(0)
    return h


def main():
    from joblib import Parallel, delayed
    from evaluate import boot_diff, feature_sets, load_extras, run_fold
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    daily = build_daily(set(d.fips))
    out = CNN / "history_storm_county.parquet"
    if out.exists():
        h = pd.read_parquet(out)
    else:
        h = history_features(d, daily)
        h.to_parquet(out, index=False)
    print(h[HIST + PAST].describe().T.round(4), flush=True)

    d, extra = load_extras(d)
    d = d.merge(h, on=["storm_id", "fips"], how="left")
    F = feature_sets(extra, {})["F"]["feats"]
    sets = {"F": F, "F+ORDINARY": F + HIST, "F+PAST": F + PAST, "F+HISTORY": F + HIST + PAST}
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=8)(delayed(run_fold)(d, s, n, {"feats": f}, {}) for n, f in sets.items() for s in storms)
    per = pd.DataFrame([r[0] for r in res])
    per.to_parquet(CNN / "history_eval_per_storm.parquet", index=False)
    pd.concat([r[1] for r in res]).to_parquet(CNN / "history_eval_predictions.parquet", index=False)
    rows = []
    for n in sets:
        g = per[per.features == n]
        row = {"features": n, "spearman": g.spearman.mean(), "mae": g.mae.mean(),
               "severe_pred_over_actual": (g.mean_pred_severe / g.mean_y_severe).mean()}
        if n != "F":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, n, "F", m)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(CNN / "history_eval_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
