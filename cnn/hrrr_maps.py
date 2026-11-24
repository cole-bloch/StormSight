"""Storm hazard maps from HRRR (3 km, hourly, NOAA archive on AWS) for every modeling storm.

For each storm, every hour from landfall - 1 day to landfall + 4 days is read from the HRRR
1-hour forecast (wrfsfcf01), keeping three fields:
    GUST:surface                       instantaneous surface wind gust (m/s)
    WIND:10 m above ground, 0-1 h max  strongest 10 m wind in the hour (m/s)
    APCP:surface, 0-1 h acc            rainfall in the hour (kg/m^2 = mm)
and they are reduced to five maps on the HRRR grid (1059 x 1799):
    max_gust, max_wind10, rain_total, hours_gust20 (hours with gust >= 20 m/s, about 45 mph),
    hours_gust30 (>= 30 m/s, about 67 mph).

HRRR is a model analysis of the weather that actually happened, so features from these maps are a
"perfect forecast" input: they tell the model the storm's real winds, not what was forecast.

Outputs, under data/processed/cnn/hrrr/:
    <storm_id>.npz   the five maps (float16) plus n_hours and n_missing
    grid.npz         latitude / longitude of the HRRR grid

    .venv/bin/python cnn/hrrr_maps.py [--workers 16]
"""
import argparse
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from herbie import Herbie

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op

warnings.filterwarnings("ignore")
OUT = op.PROC / "cnn/hrrr"
GRIB_DIR = op.RAW / "hrrr"
SEARCH = r":(?:GUST:surface|WIND:10 m above ground:0-1 hour max|APCP:surface:0-1 hour acc)"
BEFORE, AFTER = pd.Timedelta(days=1), pd.Timedelta(days=4)


def one_hour(valid_time):
    """Fields valid at valid_time, from the run initialised one hour earlier."""
    init = valid_time - pd.Timedelta(hours=1)
    for attempt in range(3):
        try:
            H = Herbie(init, model="hrrr", product="sfc", fxx=1, verbose=False, save_dir=GRIB_DIR)
            ds = H.xarray(SEARCH, remove_grib=True)
            ds = ds if isinstance(ds, list) else [ds]
            v = {k: d[k].values for d in ds for k in d.data_vars}
            lat = ds[0].latitude.values
            lon = ds[0].longitude.values
            return v["gust"], v["max_10si"], v["tp"], lat, lon
        except Exception:
            continue
    return None


def storm_maps(sid, landfall, workers):
    out = OUT / f"{sid}.npz"
    if out.exists():
        return
    hours = pd.date_range(landfall.floor("h") - BEFORE, landfall.floor("h") + AFTER, freq="h")
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one_hour, hours))
    ok = [r for r in res if r is not None]
    gust = np.stack([r[0] for r in ok])
    wind = np.stack([r[1] for r in ok])
    rain = np.stack([r[2] for r in ok])
    if not (OUT / "grid.npz").exists():
        np.savez_compressed(OUT / "grid.npz", lat=ok[0][3].astype(np.float32), lon=ok[0][4].astype(np.float32))
    np.savez_compressed(out, max_gust=gust.max(0).astype(np.float16), max_wind10=wind.max(0).astype(np.float16),
                        rain_total=rain.sum(0).astype(np.float16),
                        hours_gust20=(gust >= 20).sum(0).astype(np.float16),
                        hours_gust30=(gust >= 30).sum(0).astype(np.float16),
                        n_hours=len(ok), n_missing=len(res) - len(ok))
    print(f"{sid}: {len(ok)}/{len(res)} hours, peak gust {np.nanmax(gust):.0f} m/s, "
          f"max rain {np.nanmax(rain.sum(0)):.0f} mm", flush=True)


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    storms = d.groupby("storm_id").landfall_time.first().sort_values()
    for sid, lf in storms.items():
        storm_maps(sid, pd.Timestamp(lf), workers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    main(ap.parse_args().workers)
