"""Download the extra training frames listed by extra_times.py (same format as fetch_gridsat.py)."""
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import s3fs

from common import FRAMES, OUT, grid
from fetch_gridsat import fetch

if __name__ == "__main__":
    times = list(pd.to_datetime(pd.read_csv(OUT / "extra_times.csv").time))
    _, _, sl = grid()
    fs = s3fs.S3FileSystem(anon=True)
    with ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda t: fetch(t, sl, fs), times))
    print(pd.Series(res).str.split().str[0].value_counts().to_string())
    for t, r in zip(times, res):
        if r not in ("ok", "have"):
            print(t, r)
