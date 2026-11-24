"""'Find a connection' between the GTA VI launch (19 Nov 2026) and the grid, on purpose, and count the looks it took.
1. Maryland zip-code customer outages (state emergency-management feed, via ORNL): launch day against other days.
2. EIA-930 demand minus day-ahead forecast for every balancing authority and hour: the single most extreme
   launch-day anomaly, against the most extreme anomaly found the same way on every other weekday.
Usage: python find_connection.py <md_outages.csv> <EIA930_BALANCE csv> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

MD, EIA, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
LAUNCH = pd.Timestamp("2026-11-19").date()
res = {}

# ---- 1. Maryland outages
d = pd.read_csv(MD, encoding="utf-8-sig"); d["ts"] = pd.to_datetime(d.dt_stamp, utc=True).dt.tz_convert("US/Eastern")
s = d.groupby("ts").agg(zips=("area", "size"), out=("outages", "sum")).reset_index()
s = s[s.zips >= 40]; s["day"] = s.ts.dt.date
day = s.groupby("day").agg(snapshots=("out", "size"), mean_out=("out", "mean"), max_out=("out", "max"))
pk = s.loc[s.out.idxmax()]; zp = d[d.ts == pk.ts].sort_values("outages", ascending=False).iloc[0]
L = day.loc[LAUNCH]
res["maryland"] = {"days": int(len(day)), "snapshots": int(len(s)), "first": str(s.ts.min()), "last": str(s.ts.max()),
                   "launch_mean_out": float(L.mean_out), "launch_rank_mean": int((day.mean_out > L.mean_out).sum() + 1),
                   "launch_max_out": int(L.max_out), "launch_rank_max": int((day.max_out > L.max_out).sum() + 1),
                   "other_days_median_of_mean": float(day.drop(LAUNCH).mean_out.median()),
                   "day_before_mean": float(day.loc[pd.Timestamp("2026-11-18").date()].mean_out),
                   "peak_time": str(pk.ts), "peak_customers": int(pk.out), "peak_zip": int(zp.area), "peak_zip_customers": int(zp.outages),
                   "hours_after_unlock": float((pk.ts - pd.Timestamp("2026-11-19 00:00", tz="US/Eastern")) / pd.Timedelta(hours=1)),
                   "daily": {str(k): {"mean": float(v.mean_out), "max": int(v.max_out), "n": int(v.snapshots)} for k, v in day.iterrows()}}
s[["ts", "zips", "out"]].to_csv(OUT / "md_outages_snapshots.csv", index=False)

# ---- 2. the most extreme balancing-authority-hour, launch day vs every other weekday
e = pd.read_csv(EIA, thousands=",", low_memory=False,
                usecols=["Balancing Authority", "UTC Time at End of Hour", "Demand Forecast (MW)", "Demand (MW) (Adjusted)"])
e.columns = ["ba", "utc", "fc", "dem"]; e["utc"] = pd.to_datetime(e.utc, format="%m/%d/%Y %I:%M:%S %p")
e = e.dropna(); e = e[(e.dem > 0) & (e.fc > 0)]
e["et"] = e.utc - pd.Timedelta(hours=6); e["day"] = e.et.dt.date; e["hr"] = e.et.dt.hour
e = e[(e.et >= "2026-09-01") & (e.et.dt.dayofweek < 5)]
e["err"] = 100 * (e.dem - e.fc) / e.fc
n = e.groupby("ba").size(); has = set(e[e.day == LAUNCH].groupby("ba").size().loc[lambda x: x >= 23].index)
e = e[e.ba.isin([b for b in n.index if n[b] >= 0.9 * n.max() and b in has])]
g = e.groupby(["ba", "hr"]).err
med = g.transform("median"); mad = g.transform(lambda x: 1.4826 * (x - x.median()).abs().median()).replace(0, np.nan)
e["z"] = (e.err - med) / mad                               # robust z against the same authority and hour on other weekdays
e = e.dropna(subset=["z"])
best = e.loc[e.groupby("day").z.idxmax()].set_index("day")  # the most "GTA-like" (positive) anomaly of each day
Lb = best.loc[LAUNCH]
res["demand_scan"] = {"authorities": int(e.ba.nunique()), "looks_per_day": int(e.ba.nunique() * 24), "weekdays": int(len(best)),
                      "launch_best_ba": Lb.ba, "launch_best_hour_et": int(Lb.hr), "launch_best_z": float(Lb.z),
                      "launch_best_err_pct": float(Lb.err), "launch_best_typical_err_pct": float(med[e.index][(e.day == LAUNCH) & (e.ba == Lb.ba) & (e.hr == Lb.hr)].iloc[0]),
                      "launch_best_mw_above_forecast": float(Lb.dem - Lb.fc),
                      "rank_of_launch_best": int((best.z > Lb.z).sum() + 1), "median_daily_best_z": float(best.z.median()),
                      "share_of_days_with_bigger_find": float((best.z > Lb.z).mean()),
                      "launch_share_z_gt2": float((e[e.day == LAUNCH].z > 2).mean()), "all_days_share_z_gt2": float((e.z > 2).mean())}
best[["ba", "hr", "z", "err"]].to_csv(OUT / "demand_scan_daily_best.csv")
json.dump(res, open(OUT / "find_connection.json", "w"), indent=1); print(json.dumps(res, indent=1))
