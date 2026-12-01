"""Shared pieces of the hurricane boundary tracker: paths, the map grid, storms and best tracks.

The grid is a fixed lat/lon box cut out of GridSat-B1 (0.07 degrees, about 8 km), the same for every
frame, so a pixel always means the same place and the storm moves through the picture.
"""
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"


def download(url, dest):
    dest = Path(dest)
    if not dest.exists():
        import requests
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest

OUT = ROOT / "data/processed/boundary"
FRAMES = OUT / "frames"

LAT0, LAT1, LON0, LON1 = 5.0, 50.0, -110.0, -45.0
STEP = 0.07
NM_KM = 1.852
BEFORE_H, AFTER_H = 72, 36          # frames kept around each storm's landfall
T_OFF, T_SCALE = 180.0, 0.5         # uint8 code = (kelvin - 180) / 0.5, 0 = no data


def grid():
    """lat (north to south) and lon of the stored frames."""
    glat = -70.0 + STEP * np.arange(2000)
    glon = -180.0 + STEP * np.arange(5143)
    i0, i1 = np.searchsorted(glat, [LAT0, LAT1])
    j0, j1 = np.searchsorted(glon, [LON0, LON1])
    return glat[i0:i1][::-1].copy(), glon[j0:j1].copy(), (i0, i1, j0, j1)


def kelvin(code):
    return np.where(code == 0, np.nan, T_OFF + T_SCALE * code.astype(np.float32))


RADII = [f"r{kt}_{q}" for kt in (34, 50, 64) for q in ("ne", "se", "sw", "nw")]


def _parse(path):
    rows, sid, name = [], None, None
    for line in Path(path).read_text().splitlines():
        p = [x.strip() for x in line.split(",")]
        if re.fullmatch(r"(AL|EP|CP)\d{6}", p[0]):
            sid, name = p[0], p[1]
            continue
        try:
            radii = [float(x) for x in p[8:20]] if len(p) >= 20 else [np.nan] * 12
            rows.append([sid, name, datetime.strptime(p[0] + p[1].zfill(4), "%Y%m%d%H%M"), p[3],
                         float(p[4][:-1]) * (1 if p[4][-1] == "N" else -1),
                         float(p[5][:-1]) * (-1 if p[5][-1] == "W" else 1), float(p[6]), *radii])
        except (ValueError, IndexError):
            pass
    df = pd.DataFrame(rows, columns=["storm_id", "name", "time", "status", "lat", "lon", "vmax_kt", *RADII])
    df[RADII] = df[RADII].where(df[RADII] >= 0)
    return df[df.time >= "2016-01-01"]


def natural_earth(name):
    """Path of a Natural Earth 1:50m GeoJSON layer (coastlines, borders); downloaded on first use."""
    return download(f"https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{name}.geojson",
                    RAW / "naturalearth" / f"{name}.geojson")


def best_tracks():
    """Atlantic and East Pacific best tracks since 2016 (East Pacific storms also show in the box)."""
    have = sorted((RAW / "hurdat2").glob("hurdat2-1851-*.txt"))
    atl = have[-1] if have else download("https://www.nhc.noaa.gov/data/hurdat/hurdat2-1851-2025-092326.txt",
                                         RAW / "hurdat2" / "hurdat2-1851-2025-092326.txt")
    ep = RAW / "hurdat2" / "hurdat2-nepac-1949-2025-092926.txt"
    if not ep.exists():
        download("https://www.nhc.noaa.gov/data/hurdat/" + ep.name, ep)
    return pd.concat([_parse(atl), _parse(ep)], ignore_index=True)


def storms():
    """The 46 US-landfalling storms the tracker is scored on: id, name, landfall time, lifetime peak wind."""
    return pd.read_csv(Path(__file__).with_name("storms.csv"), parse_dates=["landfall_time"])


def storm_times(tracks):
    """For each of the 46 storms, the 3-hourly frame times: landfall -72 h to +36 h, inside its lifetime."""
    out = {}
    for s in storms().itertuples():
        tr = tracks[tracks.storm_id == s.storm_id]
        a = max(s.landfall_time - pd.Timedelta(hours=BEFORE_H), tr.time.min()).ceil("3h")
        b = min(s.landfall_time + pd.Timedelta(hours=AFTER_H), tr.time.max()).floor("3h")
        out[s.storm_id] = pd.date_range(a, b, freq="3h")
    return out


def active(tracks, t, max_gap_h=12):
    """Every tropical cyclone alive at time t, with position, wind and radii interpolated in time."""
    rows = []
    near = tracks[(tracks.time >= t - pd.Timedelta(hours=max_gap_h)) & (tracks.time <= t + pd.Timedelta(hours=max_gap_h))]
    for sid, tr in near.groupby("storm_id"):
        tr = tr.sort_values("time")
        if not (tr.time.iloc[0] <= t <= tr.time.iloc[-1]):
            continue
        x = (tr.time - t).dt.total_seconds().to_numpy() / 3600.0
        r = {"storm_id": sid, "name": tr.name.iloc[0]}
        for c in ["lat", "lon", "vmax_kt", *RADII]:
            v = tr[c].to_numpy(float)
            ok = ~np.isnan(v)
            r[c] = float(np.interp(0.0, x[ok], v[ok])) if ok.any() else np.nan
        r["status"] = tr.status.iloc[int(np.argmin(np.abs(x)))]
        rows.append(r)
    return rows
