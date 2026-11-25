"""Pick extra training frames: hurricanes that are NOT among the 46 test storms.

The wind rings are the hardest thing to learn because examples are scarce (only 27 of the 46 storms
ever have a 64-kt ring). Other Atlantic and East Pacific hurricanes crossing the same map box are
free extra examples. To keep the test honest, a frame is only taken if its time lies outside the
whole lifetime (plus one day either side) of every one of the 46 storms, so no test storm, at any
stage of its life, can appear in an extra frame.

A frame qualifies when a cyclone with winds of at least 50 kt is inside the box, at least 4 degrees
from its edge. Frames with a hurricane (64 kt or more) are taken first, up to --n frames in total.
Output: data/processed/boundary/extra_times.csv (time, use: 1 = training sample, 0 = context only)

    .venv/bin/python boundary/extra_times.py [--n 1500]
"""
import argparse

import numpy as np
import pandas as pd

from common import LAT0, LAT1, LON0, LON1, OUT, best_tracks, storms

H3 = pd.Timedelta(hours=3)


def main(n):
    tr = best_tracks()
    test = set(storms().storm_id)
    life = tr[tr.storm_id.isin(test)].groupby("storm_id").time.agg(["min", "max"])
    day = pd.Timedelta(days=1)
    rows = []
    for sid, g in tr[~tr.storm_id.isin(test)].groupby("storm_id"):
        g = g.sort_values("time").drop_duplicates("time").set_index("time")
        if g.vmax_kt.max() < 64 or len(g) < 3:
            continue
        ts = pd.date_range(g.index[0].ceil("3h"), g.index[-1].floor("3h"), freq="3h")
        x = g.index.astype("int64")
        q = pd.DataFrame({"time": ts, "storm_id": sid,
                          **{c: np.interp(ts.astype("int64"), x, g[c].to_numpy(float)) for c in ("lat", "lon", "vmax_kt")}})
        rows.append(q)
    q = pd.concat(rows)
    q = q[(q.vmax_kt >= 50) & q.lat.between(LAT0 + 4, LAT1 - 4) & q.lon.between(LON0 + 4, LON1 - 4)]
    busy = np.zeros(len(q), bool)
    for a, b in zip(life["min"], life["max"]):
        busy |= ((q.time >= a - day) & (q.time <= b + day)).to_numpy()
    q = q[~busy]
    per = q.groupby("time").vmax_kt.max().sort_index()
    print(f"{len(per)} eligible frame times from {q.storm_id.nunique()} hurricanes; {int((per >= 64).sum())} with a hurricane in view")
    rng = np.random.default_rng(0)
    hurr, rest = per.index[per >= 64], per.index[per < 64]
    pick = list(hurr[rng.permutation(len(hurr))][:n])
    pick += list(rest[rng.permutation(len(rest))][:max(n - len(pick), 0)])
    use = set(pick)
    ctx = {t - k * H3 for t in use for k in (1, 2)} - use
    # context frames must obey the same rule (they are fed to the model as pictures)
    ok = lambda t: not any((t >= a - day) and (t <= b + day) for a, b in zip(life["min"], life["max"]))
    drop = {t for t in use if not (ok(t - H3) and ok(t - 2 * H3))}
    use -= drop
    ctx = {t - k * H3 for t in use for k in (1, 2)} - use
    out = pd.DataFrame({"time": sorted(use | ctx)})
    out["use"] = out.time.isin(use).astype(int)
    out.to_csv(OUT / "extra_times.csv", index=False)
    print(f"{len(use)} training frames + {len(ctx)} context frames = {len(out)} to download")
    print(q[q.time.isin(use)].groupby("storm_id").size().describe().round(0).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    main(ap.parse_args().n)
