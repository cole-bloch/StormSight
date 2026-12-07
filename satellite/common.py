"""Shared pieces of the satellite-only storm analysis: paths, NOAA's storm record, the sample list.

One sample = one Atlantic tropical cyclone at one 6-hourly time (00, 06, 12, 18 UTC), 2000-2025: a 256 x 256 pixel satellite crop
(GridSat-B1, 0.07 degrees, about 2000 km across) centred on the storm, and what NOAA's post-season record
(HURDAT2) says about the storm at that time: position, peak wind, central pressure, and how far the 34, 50 and
64-kt winds reach in each quadrant.
"""
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/satellite"
CROPS = DATA / "crops"
HURDAT_URL = "https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt"
STEP, CROP = 0.07, 256
T_OFF, T_SCALE = 180.0, 0.5          # stored code = (kelvin - 180) / 0.5, 0 = no data
FIRST_YEAR = 2000
TROPICAL = {"TD", "TS", "HU", "SS", "SD"}
WINDS, QUADS = (34, 50, 64), ("ne", "se", "sw", "nw")
RADII = [f"r{kt}_{q}" for kt in WINDS for q in QUADS]
GLAT = -70.0 + STEP * np.arange(2000)     # GridSat rows run south to north
GLON = -180.0 + STEP * np.arange(5143)


def download(url, dest):
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def hurdat():
    """Every 6-hourly (and landfall) record of Atlantic storms since FIRST_YEAR."""
    rows, sid, name = [], None, None
    for line in download(HURDAT_URL, DATA / "hurdat2.txt").read_text().splitlines():
        p = [x.strip() for x in line.split(",")]
        if re.fullmatch(r"AL\d{6}", p[0]):
            sid, name = p[0], p[1]
            continue
        try:
            radii = [float(x) for x in p[8:20]] if len(p) >= 20 else [np.nan] * 12
            rows.append([sid, name, datetime.strptime(p[0] + p[1].zfill(4), "%Y%m%d%H%M"), p[3],
                         float(p[4][:-1]) * (1 if p[4][-1] == "N" else -1), float(p[5][:-1]) * (-1 if p[5][-1] == "W" else 1),
                         float(p[6]), float(p[7]), *radii])
        except (ValueError, IndexError):
            pass
    df = pd.DataFrame(rows, columns=["storm_id", "name", "time", "status", "lat", "lon", "vmax_kt", "mslp_mb", *RADII])
    df[RADII] = df[RADII].where(df[RADII] >= 0)
    df["mslp_mb"] = df.mslp_mb.where(df.mslp_mb > 0)
    return df[df.time.dt.year >= FIRST_YEAR].reset_index(drop=True)


def samples():
    """Every storm at every 6-hourly time while it is a tropical or subtropical cyclone. These are the times at which NOAA's
    record has its own entries, so almost nothing is interpolated."""
    f = DATA / "samples.parquet"
    if f.exists():
        return pd.read_parquet(f)
    rows = []
    for sid, tr in hurdat().groupby("storm_id"):
        tr = tr.sort_values("time").drop_duplicates("time")
        if len(tr) < 2:
            continue
        hrs = (tr.time - tr.time.iloc[0]).dt.total_seconds().to_numpy() / 3600
        for t in pd.date_range(tr.time.iloc[0].ceil("6h"), tr.time.iloc[-1].floor("6h"), freq="6h"):
            h = (t - tr.time.iloc[0]).total_seconds() / 3600
            k = int(np.argmin(np.abs(hrs - h)))
            lo = tr.iloc[np.searchsorted(hrs, h, side="right") - 1]
            hi = tr.iloc[min(np.searchsorted(hrs, h, side="left"), len(tr) - 1)]
            if not (tr.status.iloc[k] in TROPICAL and lo.status in TROPICAL and hi.status in TROPICAL):
                continue
            r = {"storm_id": sid, "name": tr.name.iloc[0], "time": t, "status": tr.status.iloc[k]}
            for c in ["lat", "lon", "vmax_kt", "mslp_mb", *RADII]:
                v = tr[c].to_numpy(float)
                ok = ~np.isnan(v)
                r[c] = float(np.interp(h, hrs[ok], v[ok])) if ok.sum() >= 2 else np.nan
            r["i"], r["j"] = int(np.rint((r["lat"] + 70.0) / STEP)), int(np.rint((r["lon"] + 180.0) / STEP))
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df[(df.i >= CROP // 2) & (df.i < 2000 - CROP // 2) & (df.j >= CROP // 2) & (df.j < 5143 - CROP // 2)].reset_index(drop=True)
    DATA.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f, index=False)
    return df


def crop_path(sid, t, prev=False):
    """The picture of a sample; prev=True is the picture of the same place 3 hours earlier."""
    return CROPS / f"{sid}_{t:%Y%m%d%H}{'_prev' if prev else ''}.npz"
