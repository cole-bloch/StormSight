"""HONEST storm maps from HRRR *forecasts*: what the HRRR weather model predicted, using only the
model run that had finished before the NHC advisory each storm's honest features come from.

For each storm, the run is the latest 00/06/12/18 UTC HRRR cycle started at least 2 hours before
the advisory was issued (cycles take about 1-2 hours to appear). Those cycles forecast 36 hours
ahead until December 2020 and 48 hours ahead after that; before mid-2018 they only reached
18 hours, which is not enough to reach landfall, so storms before 2018-07-12 are skipped and
left missing. The forecast hours f01 .. f36/f48 are reduced to the same five maps as
cnn/hrrr_maps.py (max_gust, max_wind10, rain_total, hours_gust20, hours_gust30), so the honest
forecast can be compared directly with the real weather.

Outputs: data/processed/cnn/hrrrfc/<storm_id>.npz (maps plus init time and horizon)

    .venv/bin/python cnn/hrrr_forecast_maps.py
"""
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
CNN = op.PROC / "cnn"
OUT = CNN / "hrrrfc"
HRRR_V3 = pd.Timestamp("2018-07-12")
SEARCH = r":(?:GUST:surface|WIND:10 m above ground:\d+-\d+ hour max)"


def one(init, fx):
    for attempt in range(3):
        try:
            H = Herbie(init, model="hrrr", product="sfc", fxx=fx, verbose=False, save_dir=op.RAW / "hrrr")
            ds = H.xarray(SEARCH, remove_grib=True)
            ds = ds if isinstance(ds, list) else [ds]
            v = {k: d[k].values for d in ds for k in d.data_vars}
            return v["gust"], v["max_10si"]
        except Exception:
            continue
    return None


def rain_total(init, fx):
    for search in (rf":APCP:surface:0-{fx} hour acc", r":APCP:surface:0-2 day acc"):
        try:
            H = Herbie(init, model="hrrr", product="sfc", fxx=fx, verbose=False, save_dir=op.RAW / "hrrr")
            ds = H.xarray(search, remove_grib=True)
            ds = ds[0] if isinstance(ds, list) else ds
            return ds[list(ds.data_vars)[0]].values
        except Exception:
            continue
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fc = pd.read_parquet(CNN / "forecast_storm_county.parquet")
    issued = fc.groupby("storm_id").fc_advisory_issued.first().dropna()
    for sid, t in issued.sort_values().items():
        out = OUT / f"{sid}.npz"
        if out.exists():
            continue
        t = pd.Timestamp(t)
        if t < HRRR_V3:
            print(f"{sid}: advisory {t:%Y-%m-%d} is before HRRR's long forecasts; skipped", flush=True)
            continue
        init = (t - pd.Timedelta(hours=2)).floor("6h")
        horizon = 48 if one(init, 48) is not None else 36
        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(lambda fx: one(init, fx), range(1, horizon + 1)))
        ok = [r for r in res if r is not None]
        if len(ok) < horizon * 0.8:
            print(f"{sid}: only {len(ok)}/{horizon} forecast hours available; skipped", flush=True)
            continue
        gust = np.stack([r[0] for r in ok])
        wind = np.stack([r[1] for r in ok])
        rain = rain_total(init, horizon)
        np.savez_compressed(out, max_gust=gust.max(0).astype(np.float16), max_wind10=wind.max(0).astype(np.float16),
                            rain_total=(rain if rain is not None else np.zeros_like(gust[0])).astype(np.float16),
                            hours_gust20=(gust >= 20).sum(0).astype(np.float16),
                            hours_gust30=(gust >= 30).sum(0).astype(np.float16),
                            init=str(init), horizon_h=horizon, n_hours=len(ok))
        print(f"{sid}: HRRR run {init:%Y-%m-%d %H}Z, {len(ok)}/{horizon} h, forecast peak gust "
              f"{np.nanmax(gust):.0f} m/s", flush=True)
    (OUT / ".complete").write_text("done")


if __name__ == "__main__":
    main()
