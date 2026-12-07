"""Download the satellite crops: for every sample a 256 x 256 picture pair (infrared 11 um, water vapour 6.7 um) at the
sample's time and another of the same place 3 hours earlier, so the network can see how the storm is changing.

GridSat-B1 is a public NOAA archive (s3://noaa-cdr-gridsat-b1-pds, no login): one global file every 3 hours, about
210 GB read in all, about 1.3 GB kept.
Only the two picture variables are read from each file, cut to the storm and stored as 8-bit codes
(0.5 K steps from 180 K; 0 = no data), north at the top. Runs 8 processes; safe to stop and restart.

    .venv/bin/python satellite/fetch.py
"""
import zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import s3fs

from common import CROP, CROPS, T_OFF, T_SCALE, crop_path, samples

BUCKET = "noaa-cdr-gridsat-b1-pds/data"
PROCS = 8
FILL, SCALE, OFFSET = -31999, 0.01, 200.0   # the same in every GridSat-B1 v02r01 file


def read_var(fs, key, h, name):
    """One variable = one gzip chunk. Fetch just those bytes and inflate them."""
    d = h[name]
    info = d.id.get_chunk_info(0)
    raw = fs.cat_file(key, start=info.byte_offset, end=info.byte_offset + info.size)
    return np.frombuffer(zlib.decompress(raw), d.dtype).reshape(d.shape)[0]


def encode(raw):
    code = np.clip(np.rint((raw * SCALE + OFFSET - T_OFF) / T_SCALE), 1, 255).astype(np.uint8)
    code[raw == FILL] = 0
    return code[::-1]


def jobs():
    """One row per picture to cut: the satellite file's time, where to cut, where to save."""
    s = samples()[["storm_id", "time", "i", "j"]]
    now = s.assign(file_time=s.time, dest=[str(crop_path(a, b)) for a, b in zip(s.storm_id, s.time)])
    prev = s.assign(file_time=s.time - pd.Timedelta("3h"), dest=[str(crop_path(a, b, True)) for a, b in zip(s.storm_id, s.time)])
    return pd.concat([now, prev], ignore_index=True)


def fetch(t, group, fs):
    todo = [r for r in group.itertuples() if not Path(r.dest).exists()]
    if not todo:
        return "have"
    key = f"{BUCKET}/{t:%Y}/GRIDSAT-B1.{t:%Y.%m.%d.%H}.v02r01.nc"
    err = ""
    for _ in range(3):
        try:
            with fs.open(key, "rb", block_size=2**18, cache_type="blockcache") as f, h5py.File(f, "r") as h:
                ir, wv = read_var(fs, key, h, "irwin_cdr"), read_var(fs, key, h, "irwvp")
            for r in todo:
                sl = np.s_[r.i - CROP // 2:r.i + CROP // 2, r.j - CROP // 2:r.j + CROP // 2]
                dest = Path(r.dest)
                tmp = dest.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, ir=encode(ir[sl]), wv=encode(wv[sl]))
                tmp.rename(dest)
            return "ok"
        except FileNotFoundError:
            return "missing"
        except Exception as e:  # network hiccup: retry
            err = repr(e)[:80]
    return "failed " + err


def work(part):
    """One process: every PROCS-th satellite file, 8 downloads at a time (h5py allows one reader per process)."""
    groups = list(jobs().groupby("file_time"))[part::PROCS]
    fs = s3fs.S3FileSystem(anon=True)
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda g: fetch(g[0], g[1], fs), groups))


def main():
    CROPS.mkdir(parents=True, exist_ok=True)
    s = jobs()
    print(f"{len(s)} pictures of {s.storm_id.nunique()} storms in {s.file_time.nunique()} satellite files", flush=True)
    with ProcessPoolExecutor(PROCS) as ex:
        res = [r for part in ex.map(work, range(PROCS)) for r in part]
    print(pd.Series(res).str.split().str[0].value_counts().to_string())
    for r in sorted(set(r for r in res if r.startswith("failed")))[:10]:
        print(r)


if __name__ == "__main__":
    main()
