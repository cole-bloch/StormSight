"""Did the GTA VI launch (19 Nov 2026) move US electricity demand?
Data: EIA-930 hourly balancing-authority file. Method: launch-day demand minus the operators' own day-ahead
forecast (which already prices in weather and the calendar), ranked against the same statistic on every other day.
Usage: python grid_launch.py <EIA930_BALANCE csv> <out_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], Path(sys.argv[2])
LAUNCH = pd.Timestamp("2026-11-19")
FL = ["FPL", "FPC", "TEC", "FMPP", "JEA", "SEC", "TAL", "GVL"]
WINDOWS = {"all day": (0, 24), "00-06 (after midnight unlock)": (0, 6), "18-24 (evening)": (18, 24)}
PS5_W = 200.0

d = pd.read_csv(SRC, thousands=",", low_memory=False,
                usecols=["Balancing Authority", "UTC Time at End of Hour", "Demand Forecast (MW)", "Demand (MW) (Adjusted)"])
d.columns = ["ba", "utc", "fc", "dem"]
d["utc"] = pd.to_datetime(d.utc, format="%m/%d/%Y %I:%M:%S %p")
d = d.dropna(subset=["fc", "dem"])
d = d[(d.dem > 0) & (d.fc > 0)]
# Eastern-time hour beginning (EST, UTC-5, in November); used for every region so one launch clock applies
d["et"] = d.utc - pd.Timedelta(hours=6)
d["day"], d["hr"] = d.et.dt.normalize(), d.et.dt.hour

# keep authorities that report on launch day and on nearly every hour of the season
n_launch = d[d.day == LAUNCH].groupby("ba").size()
full = d[d.day >= "2026-09-01"].groupby("ba").size()
keep = sorted(set(n_launch[n_launch >= 23].index) & set(full[full >= 0.97 * full.max()].index))
d = d[d.ba.isin(keep) & (d.day >= "2026-09-01")]

groups = {"Lower 48 (reporting BAs)": keep, "Florida": [b for b in FL if b in keep],
          "PJM": ["PJM"], "New York": ["NYIS"], "California ISO": ["CISO"], "Texas (ERCOT)": ["ERCO"]}
res, series = {}, {}
for g, bas in groups.items():
    x = d[d.ba.isin(bas)]
    h = x.groupby(["day", "hr"]).agg(dem=("dem", "sum"), fc=("fc", "sum"), n=("ba", "nunique")).reset_index()
    h = h[h.n == len(bas)]
    h["err_pct"] = 100 * (h.dem - h.fc) / h.fc
    series[g] = h
    res[g] = {"n_bas": len(bas)}
    for w, (a, b) in WINDOWS.items():
        s = h[(h.hr >= a) & (h.hr < b)].groupby("day").agg(err=("err_pct", "mean"), dem=("dem", "mean"), k=("hr", "size"))
        s = s[s.k == b - a]
        if LAUNCH not in s.index:
            continue
        wk = s[(s.index.dayofweek < 5) & (s.index != LAUNCH)]          # placebo days: every other weekday
        e0, load = float(s.err[LAUNCH]), float(s.dem[LAUNCH])
        sd = float(wk.err.std())
        z = (e0 - wk.err.mean()) / sd
        p = float((np.abs(wk.err - wk.err.mean()) >= abs(e0 - wk.err.mean())).mean())
        mde_mw = 2 * sd / 100 * load                                   # smallest bump that would stand out at 2 s.d.
        res[g][w] = {"launch_err_pct": round(e0, 2), "placebo_mean_pct": round(float(wk.err.mean()), 2),
                     "placebo_sd_pct": round(sd, 2), "z": round(float(z), 2), "placebo_p": round(p, 3),
                     "n_placebo_days": int(len(wk)), "launch_load_gw": round(load / 1000, 1),
                     "min_detectable_gw": round(mde_mw / 1000, 2),
                     "min_detectable_consoles_m": round(mde_mw * 1e6 / PS5_W / 1e6, 1)}

json.dump({"kept_bas": keep, "results": res}, open(OUT / "grid_launch.json", "w"), indent=1)
pd.concat([s.assign(group=g) for g, s in series.items()]).to_parquet(OUT / "grid_launch_hourly.parquet", index=False)
for g, r in res.items():
    for w in WINDOWS:
        if w in r:
            print(f"{g:26s} {w:30s}", r[w])
