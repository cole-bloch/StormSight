"""Part C, R2 (PLAN.md section 9): real weather from HRRR 1-hour forecasts (NOT honest; ceiling reference only).

For each storm, every hour H from landfall - 24 h to landfall + 96 h: the HRRR run initialised at H - 1 h, forecast
hour 1 (valid at H), read with short_lead/hrrr_features.py _hour() (gust, hourly-max 10 m wind) and _rain() (1-hour
rain). Per county (HRRR cells from hrrr_features.pixels()):
    rw_gust_max    max over cells of the max gust over the hours (m/s)
    rw_gust_mean   mean over cells of the max gust
    rw_wind10_max  max over cells of the max hourly-max 10 m wind
    rw_h20 rw_h25 rw_h30   mean over cells of the hours with gust >= 20 / 25 / 30 m/s
    rw_rain        mean over cells of the total rain (mm)
    rw_ok          hours read (of 121); storms with < 80% readable fall back to R1 in ceiling.py
Cached per storm in utility_profile/data/hrrr_real/{storm}.parquet. Herbie's temporary GRIB pieces go to
data/raw/hrrr (gitignored) and are deleted after reading.

    .venv/bin/python utility_profile/hrrr_real.py [PART OF]     e.g. 0 3, 1 3, 2 3 in three processes (the threads of
                                                                one process share one core, so processes scale)
"""
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]          # repo root (this folder now lives in side_projects/)
sys.path[:0] = [str(ROOT / "short_lead")]
import hrrr_features as hf  # noqa: E402

OUT = HERE / "data/hrrr_real"
OUT.mkdir(parents=True, exist_ok=True)
RW = ["rw_gust_max", "rw_gust_mean", "rw_wind10_max", "rw_h20", "rw_h25", "rw_h30", "rw_rain", "rw_ok"]
H = pd.Timedelta(hours=1)
THREADS, CHUNK = 12, 24
WATCHDOG_S = 300                          # a chunk of 24 hours that is not done in 5 min: the rest count as missing
socket.setdefaulttimeout(60)              # dead connections (e.g. after the laptop slept) fail instead of hanging


def _one(hour):
    init = hour - H
    g = hf._hour(init, 1)
    r = hf._rain(init, 1)
    return g, r


def storm(sid, lf, fips):
    f = OUT / f"{sid}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    hours = list(pd.date_range(lf - 24 * H, lf + 96 * H, freq="h"))
    gmax = wmax = rain = None
    h = {}
    n_ok = n_rain = 0
    for j in range(0, len(hours), CHUNK):
        ex = ThreadPoolExecutor(THREADS)
        fs = [ex.submit(_one, hr) for hr in hours[j:j + CHUNK]]
        done, _ = wait(fs, timeout=WATCHDOG_S)
        ex.shutdown(wait=False, cancel_futures=True)
        for fu in fs:
            if fu not in done or fu.exception() is not None:
                continue
            g, r = fu.result()
            if True:                      # (kept the original loop body unchanged below)
                if g is not None:
                    gu, wi = g
                    if gmax is None:
                        gmax, wmax = gu.copy(), wi.copy()
                        h = {k: np.zeros(gu.shape, np.int16) for k in (20, 25, 30)}
                    else:
                        np.fmax(gmax, gu, out=gmax)
                        np.fmax(wmax, wi, out=wmax)
                    for k in h:
                        h[k] += (gu >= k)
                    n_ok += 1
                if r is not None:
                    rain = r.astype(np.float64) if rain is None else rain + np.nan_to_num(r)
                    n_rain += 1
    pix = hf.pixels()
    rows = []
    for x in fips:
        p = pix[x]
        if gmax is None:
            rows.append(dict(fips=x, rw_ok=0))
            continue
        rows.append(dict(fips=x, rw_gust_max=float(np.nanmax(gmax[p])), rw_gust_mean=float(np.nanmean(gmax[p])),
                         rw_wind10_max=float(np.nanmax(wmax[p])), rw_h20=float(h[20][p].mean()),
                         rw_h25=float(h[25][p].mean()), rw_h30=float(h[30][p].mean()),
                         rw_rain=float(np.nanmean(rain[p])) if rain is not None else np.nan, rw_ok=n_ok,
                         rw_rain_ok=n_rain))
    d = pd.DataFrame(rows).assign(storm_id=sid)
    if n_ok >= 0.8 * len(hours):              # partial storms (e.g. network down) are not cached, so a rerun retries
        d.to_parquet(f, index=False)
    return d


if __name__ == "__main__":
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "landfall_time"])
    storms = mt.groupby("storm_id").landfall_time.first().sort_index()
    part, of = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (0, 1)   # split storms over processes
    storms = storms.iloc[part::of]
    t0 = time.time()
    for i, (sid, lf) in enumerate(storms.items()):
        done = (OUT / f"{sid}.parquet").exists()
        d = storm(sid, pd.Timestamp(lf).floor("h"), mt[mt.storm_id == sid].fips.tolist())
        if not done:
            el = time.time() - t0
            print(f"[{i + 1}/{len(storms)}] {sid}: {int(d.rw_ok.max())}/121 hours, {el / 60:.1f} min elapsed", flush=True)
    print(f"HRRR real weather done: {(time.time() - t0) / 60:.1f} min", flush=True)
