"""Download the satellite frames: GridSat-B1 infrared, every 3 hours, for all 46 storms.

GridSat-B1 (NOAA climate data record) merges the geostationary satellites into one global 0.07-degree
grid, so 2016 (GOES-13) and 2025 (GOES-19) look the same. Two channels are kept:
    irwin_cdr   infrared window, about 11 micrometres: cloud-top temperature
    irwvp       water vapour, about 6.7 micrometres
Each frame is cut to the box in common.py and stored as uint8 (0.5 K steps, 0 = no data) in
data/processed/boundary/frames/YYYYMMDDHH.npz. The two frames before each storm's first frame are
also fetched, because the model reads three frames in a row.

    .venv/bin/python boundary/fetch_gridsat.py
"""
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import s3fs

from common import FRAMES, T_OFF, T_SCALE, best_tracks, grid, storm_times

BUCKET = "noaa-cdr-gridsat-b1-pds/data"


FILL, SCALE, OFFSET = -31999, 0.01, 200.0   # the same in every GridSat-B1 v02r01 file


def read_var(fs, key, h, name):
    """One variable = one gzip chunk. Fetch just those bytes (a third of the file) and inflate them."""
    d = h[name]
    info = d.id.get_chunk_info(0)
    raw = fs.cat_file(key, start=info.byte_offset, end=info.byte_offset + info.size)
    return np.frombuffer(zlib.decompress(raw), d.dtype).reshape(d.shape)[0]


def encode(raw, sl):
    raw = raw[sl[0]:sl[1], sl[2]:sl[3]][::-1]
    code = np.clip(np.rint((raw * SCALE + OFFSET - T_OFF) / T_SCALE), 1, 255).astype(np.uint8)
    code[raw == FILL] = 0
    return code


def fetch(t, sl, fs):
    dest = FRAMES / f"{t:%Y%m%d%H}.npz"
    if dest.exists():
        return "have"
    key = f"{BUCKET}/{t:%Y}/GRIDSAT-B1.{t:%Y.%m.%d.%H}.v02r01.nc"
    err = ""
    for attempt in range(3):
        try:
            with fs.open(key, "rb", block_size=2**18, cache_type="blockcache") as f, h5py.File(f, "r") as h:
                ir, wv = (encode(read_var(fs, key, h, v), sl) for v in ("irwin_cdr", "irwvp"))
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ir=ir, wv=wv)
            tmp.rename(dest)
            return "ok"
        except FileNotFoundError:
            return "missing"
        except Exception as e:  # network hiccup: retry
            err = repr(e)
    return "failed " + err


def main():
    FRAMES.mkdir(parents=True, exist_ok=True)
    _, _, sl = grid()
    times = set()
    for ts in storm_times(best_tracks()).values():
        times.update(ts)
        times.update([ts[0] - pd.Timedelta(hours=3), ts[0] - pd.Timedelta(hours=6)])
    times = sorted(times)
    print(f"{len(times)} frames", flush=True)
    fs = s3fs.S3FileSystem(anon=True)
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda t: fetch(t, sl, fs), times))
    print(pd.Series(res).str.split().str[0].value_counts().to_string())
    for t, r in zip(times, res):
        if r not in ("ok", "have"):
            print(t, r)


if __name__ == "__main__":
    main()
