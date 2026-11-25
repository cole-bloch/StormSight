"""Lab: how good is the storm path when each fix may only use pictures up to that moment (live),
compared with the after-the-fact path, and with or without being told the start position.

    cd boundary && ../.venv/bin/python lab_live.py pred_v4
"""
import sys

import numpy as np
import pandas as pd

import refine as R
from common import OUT, active, best_tracks, storm_times

PRED = OUT / (sys.argv[1] if len(sys.argv) > 1 else "pred_v4")
tracks = best_tracks()
rows = []
for sid, times in storm_times(tracks).items():
    truth, cands = [], []
    for t in times:
        f = PRED / f"{t:%Y%m%d%H}.npz"
        me = [s for s in active(tracks, t) if s["storm_id"] == sid]
        if f.exists() and me:
            truth.append((me[0]["lat"], me[0]["lon"]))
            cands.append(R.candidates(np.load(f)["centre"]))
    if not truth:
        continue
    for name, live in (("hindsight", False), ("live", True)):
        for fix, tr in zip(R.global_path(truth[0], cands, live=live), truth):
            rows.append({"tracker": name, "storm": sid, "err": R.km(tr, fix) if fix else np.nan})
df = pd.DataFrame(rows)
for name, g in df.groupby("tracker"):
    e = g.err.dropna()
    print(f"{name:10s} found {g.err.notna().mean():.1%}  median {e.median():.0f} km  storm-mean {g.groupby('storm').err.mean().mean():.0f} km  "
          f"within100 {(e < 100).mean():.0%}  within200 {(e < 200).mean():.0%}  over500 {(e > 500).mean():.1%}")
per = df.pivot_table(index="storm", columns="tracker", values="err", aggfunc="mean").round(0)
print(per.sort_values("live").tail(6).to_string())
