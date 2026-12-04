"""Phase 3: honest HRRR forecast gusts as a short-lead input (county features, like the GEFS ge_* columns).

For an advisory issued at t, the HRRR run used is
    hourly     the latest hourly run initialised >= 2 h before t (forecasts to 18 h)
    synoptic   the latest 00/06/12/18 UTC run initialised >= 2 h before t (18 h before 2018-07-12, 36 h until
               2020-12-02, 48 h after)
Features over all forecast hours of that run (fixed before looking at any score):
    hr_gust_max    county max over grid cells of the max gust (m/s)
    hr_gust_mean   county mean over grid cells of the max gust
    hr_wind10_max  county max of the hourly-max 10 m wind
    hr_h20 hr_h25 hr_h30   hours with gust >= 20 / 25 / 30 m/s (county mean over cells)
    hr_rain        total rain over the run, county mean (mm)
    hr_hours       forecast hours the run covers (its horizon)
Reading code follows cnn/hrrr_forecast_maps.py (Herbie byte-range downloads of only these fields) and
cnn/evaluate.py hrrr_pixels() for county cells. Results are cached per storm and run in short_lead/data/cache/hrrr/.
"""
import pickle
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cnn")]
warnings.filterwarnings("ignore")
import outage_pipeline as op  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "data/cache/hrrr"
CACHE.mkdir(parents=True, exist_ok=True)
HR = ["hr_gust_max", "hr_gust_mean", "hr_wind10_max", "hr_h20", "hr_h25", "hr_h30", "hr_rain", "hr_hours"]
SEARCH = r":(?:GUST:surface|WIND:10 m above ground:\d+-\d+ hour max)"
V3, V4 = pd.Timestamp("2018-07-12"), pd.Timestamp("2020-12-02")


def run_for(issued, kind):
    """(init, horizon) of the HRRR run an advisory issued at `issued` may use."""
    t = pd.Timestamp(issued) - pd.Timedelta(hours=2)
    if kind == "hourly":
        return t.floor("h"), 18
    init = t.floor("6h")
    return init, (18 if init < V3 else 36 if init < V4 else 48)


def _hour(init, fx):
    from herbie import Herbie
    for _ in range(3):
        try:
            Hb = Herbie(init, model="hrrr", product="sfc", fxx=fx, verbose=False, save_dir=op.RAW / "hrrr")
            ds = Hb.xarray(SEARCH, remove_grib=True)
            ds = ds if isinstance(ds, list) else [ds]
            v = {k: x[k].values for x in ds for k in x.data_vars}
            return v["gust"].ravel().astype(np.float32), v["max_10si"].ravel().astype(np.float32)
        except Exception:
            continue
    return None


def _rain(init, fx):
    from herbie import Herbie
    for search in (rf":APCP:surface:0-{fx} hour acc", r":APCP:surface:0-2 day acc", r":APCP:surface:0-1 day acc"):
        try:
            Hb = Herbie(init, model="hrrr", product="sfc", fxx=fx, verbose=False, save_dir=op.RAW / "hrrr")
            ds = Hb.xarray(search, remove_grib=True)
            ds = ds[0] if isinstance(ds, list) else ds
            return ds[list(ds.data_vars)[0]].values.ravel().astype(np.float32)
        except Exception:
            continue
    return None


_PIX = None


def pixels():
    global _PIX
    if _PIX is None:
        _PIX = pickle.loads((HERE / "data/cache/hrrr_pix.pkl").read_bytes())
    return _PIX


def county_features(sid, init, horizon, fips, workers=12):
    """(n_counties, len(HR)) for one storm's counties from one HRRR run; NaN if the run is missing; cached."""
    f = CACHE / f"{sid}_{init:%Y%m%d%H}_{horizon}.npy"
    if f.exists():
        return np.load(f)
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda fx: _hour(init, fx), range(1, horizon + 1)))
    ok = [r for r in res if r is not None]
    out = np.full((len(fips), len(HR)), np.nan)
    if len(ok) >= 0.8 * horizon:
        gust = np.max([r[0] for r in ok], 0)
        wind = np.max([r[1] for r in ok], 0)
        h = {k: np.sum([r[0] >= k for r in ok], 0) for k in (20, 25, 30)}
        rain = _rain(init, horizon)
        pix = pixels()
        for i, x in enumerate(fips):
            p = pix[x]
            out[i] = [np.nanmax(gust[p]), np.nanmean(gust[p]), np.nanmax(wind[p]), h[20][p].mean(), h[25][p].mean(),
                      h[30][p].mean(), np.nan if rain is None else np.nanmean(rain[p]), len(ok)]
    np.save(f, out)
    return out
