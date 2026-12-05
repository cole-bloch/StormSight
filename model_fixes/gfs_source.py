"""GFS 0.25 degree surface gust maps in the GEFSv12 map format (fix 3, second substitute source).

    2021 on    AWS noaa-gfs-bdp-pds, byte range from the .idx file
    2020       NCAR GDEX d084001 (no .idx): walk the GRIB messages by reading each message's first bytes until the
               surface GUST message (discipline 0, category 2, number 22, surface type 1), then fetch that message
Every 3 h to 120 h from the 00 UTC run, cropped to Anthony's GEFS box (lat 20-50, lon 255-300), same 0.25 degree grid.
"""
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
CG = HERE / "data/cache/gfs"
CG.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "research-client"}
AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/00/atmos/gfs.t00z.pgrb2.0p25.f{h:03d}"
GDEX = "https://data.gdex.ucar.edu/d084001/{y}/{d}/gfs.0p25.{d}00.f{h:03d}.grib2"
LAT0, LAT1, LON0, LON1 = 20.0, 50.0, 255.0, 300.0
HOURS = np.arange(3, 121, 3)


def _req(url, rng=None, tries=5):
    h = dict(UA)
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for i in range(tries):
        try:
            r = requests.get(url, headers=h, timeout=120)
            if r.status_code in (200, 206, 404):
                return r
        except requests.exceptions.RequestException:
            pass
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed {url}")


def _decode(raw, tag):
    import xarray as xr
    p = CG / f"tmp_{tag}.grib2"
    p.write_bytes(raw)
    try:
        ds = xr.open_dataset(p, engine="cfgrib", backend_kwargs={"indexpath": ""})
        v = ds[list(ds.data_vars)[0]]
        la, lo = v.latitude.values, v.longitude.values
        i = (la >= LAT0) & (la <= LAT1)
        j = (lo >= LON0) & (lo <= LON1)
        return v.values[np.ix_(i, j)].astype(np.float32), la[i], lo[j]
    finally:
        p.unlink(missing_ok=True)


def _aws_hour(day, h):
    url = AWS.format(d=day, h=h)
    r = _req(url + ".idx")
    if r.status_code != 200:
        return None
    lines = r.text.strip().split("\n")
    k = next((i for i, l in enumerate(lines) if ":GUST:surface:" in l), None)
    if k is None:
        return None
    a, b = int(lines[k].split(":")[1]), int(lines[k + 1].split(":")[1]) - 1
    return _decode(_req(url, (a, b)).content, f"{day}_{h}")


def _is_gust(head):
    """head: first bytes of a GRIB2 message -> True if surface GUST (0, 2, 22, surface type 1)."""
    if head[:4] != b"GRIB" or head[7] != 2:
        return False
    discipline = head[6]
    pos = 16
    while pos + 5 <= len(head):
        ln, num = struct.unpack(">IB", head[pos:pos + 5])
        if num == 4:
            s4 = head[pos:pos + ln]
            if len(s4) < 23:
                return None
            return discipline == 0 and s4[9] == 2 and s4[10] == 22 and s4[22] == 1
        pos += ln
    return None


def _gdex_hour(day, h):
    url = GDEX.format(y=day[:4], d=day, h=h)
    off = 0
    for _ in range(60):
        r = _req(url, (off, off + 2047))
        if r.status_code == 404:
            return None
        head = r.content
        if head[:4] != b"GRIB":
            return None
        total = struct.unpack(">Q", head[8:16])[0]
        g = _is_gust(head)
        if g:
            return _decode(_req(url, (off, off + total - 1)).content, f"{day}_{h}")
        off += total
    return None


def gfs_maps(init, source=None):
    """(gust (40, lat, lon), hours, lat, lon) of the GFS 00 UTC run of `init`'s day, or None; cached."""
    day = f"{init:%Y%m%d}"
    f = CG / f"{day}.npz"
    if f.exists():
        z = np.load(f)
        return z["gust"], z["hours"], z["lat"], z["lon"]
    if (CG / f"{day}.none").exists():
        return None
    src = source or ("aws" if init.year >= 2021 else "gdex")
    fn = _aws_hour if src == "aws" else _gdex_hour
    with ThreadPoolExecutor(4 if src == "aws" else 3) as ex:
        res = list(ex.map(lambda h: fn(day, int(h)), HOURS))
    if sum(r is not None for r in res) < 0.75 * len(HOURS):
        (CG / f"{day}.none").write_text("")
        return None
    ok = [i for i, r in enumerate(res) if r is not None]
    la, lo = res[ok[0]][1:]
    G = np.array([res[i][0] for i in ok])
    np.savez_compressed(f, gust=G, hours=HOURS[ok], lat=la, lon=lo)
    return G, HOURS[ok], la, lo
