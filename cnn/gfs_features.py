"""Honest GFS gust forecasts (2021 onward only): what the global weather model predicted at each county.

The NHC products describe the storm as a track with wind radii; a global model forecast is a full wind field that
reaches far inland and includes the storm's interaction with fronts and terrain. For each storm from 2021 on (the
AWS archive with byte-range access starts in 2021; 19 of the 46 storms), we take the latest GFS run that started at
least 6 hours before the honest advisory's synoptic time (GFS output arrives about 4-5 hours after its start), and
read its surface gust and 10 m wind every 3 hours out to 120 hours at each county (the 0.25-degree cell at the
county's representative point and the 3 x 3 cells around it).

    gfs_gust_max      strongest forecast gust (m/s), cell at the county
    gfs_gust_max9     strongest forecast gust in the 3 x 3 cells
    gfs_wind_max      strongest forecast 10 m wind (m/s)
    gfs_h15 / h20 / h25   forecast hours with gusts of at least 15 / 20 / 25 m/s
    gfs_t_max         forecast hour of the strongest gust

    .venv/bin/python cnn/gfs_features.py            -> data/processed/cnn/gfs_storm_county.parquet
    .venv/bin/python cnn/gfs_features.py rolling    -> gfs_rolling_storm_county.parquet (per-county lead)
"""
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from radii_features import county_latlon

warnings.filterwarnings("ignore")
CNN = op.PROC / "cnn"
CACHE = CNN / "gfs_cache"
GFS = ["gfs_gust_max", "gfs_gust_max9", "gfs_wind_max", "gfs_h15", "gfs_h20", "gfs_h25", "gfs_t_max"]
HOURS = list(range(0, 121, 3))
BOX = (20.0, 50.0, 255.0, 300.0)             # lat0, lat1, lon0, lon1 (0-360): the eastern half of the US


def field(init, fx):
    """(gust, wind10) on the BOX for one forecast hour, or None."""
    from herbie import Herbie
    for _ in range(3):
        try:
            H = Herbie(init, model="gfs", product="pgrb2.0p25", fxx=fx, verbose=False, save_dir=op.RAW / "gfs")
            out = []
            for search in (":GUST:surface", ":[UV]GRD:10 m above ground"):
                ds = H.xarray(search, remove_grib=True)
                ds = ds.sel(latitude=slice(BOX[1], BOX[0]), longitude=slice(BOX[2], BOX[3]))
                v = [ds[k].values for k in ds.data_vars]
                out.append(v[0] if len(v) == 1 else np.hypot(v[0], v[1]))
            return out[0].astype(np.float32), out[1].astype(np.float32)
        except Exception:
            continue
    return None


def run_maps(init):
    """All forecast hours of one run: (hours, lat, lon) gust and wind; cached."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"{init:%Y%m%d%H}.npz"
    if f.exists():
        z = np.load(f)
        return z["gust"], z["wind"], z["hours"]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda h: field(init, h), HOURS))
    ok = [i for i, r in enumerate(res) if r is not None]
    if len(ok) < 20:
        return None
    gust, wind = np.stack([res[i][0] for i in ok]), np.stack([res[i][1] for i in ok])
    np.savez_compressed(f, gust=gust, wind=wind, hours=np.array(HOURS)[ok])
    return gust, wind, np.array(HOURS)[ok]


def county_features(maps, clat, clon):
    gust, wind, hours = maps
    i = np.clip(np.round((BOX[1] - clat) / 0.25).astype(int), 1, gust.shape[1] - 2)
    j = np.clip(np.round((np.mod(clon, 360) - BOX[2]) / 0.25).astype(int), 1, gust.shape[2] - 2)
    g = gust[:, i, j]
    g9 = np.max([gust[:, i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
    return np.c_[g.max(0), g9.max(0), wind[:, i, j].max(0), 3 * (g >= 15).sum(0), 3 * (g >= 20).sum(0), 3 * (g >= 25).sum(0),
                 hours[g.argmax(0)]]


def gfs_init(synoptic):
    return (pd.Timestamp(synoptic) - pd.Timedelta(hours=6)).floor("6h")


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    issued = pd.read_parquet(CNN / "forecast_storm_county.parquet").groupby("storm_id").fc_advisory_issued.first()
    parts = []
    for sid, g in d.groupby("storm_id"):
        out = pd.DataFrame({"storm_id": sid, "fips": g.fips.values})
        t = issued.get(sid)
        if t is not None and not pd.isna(t) and pd.Timestamp(t) >= pd.Timestamp("2021-03-01"):
            init = gfs_init((pd.Timestamp(t) - pd.Timedelta(hours=3)).floor("6h"))
            m = run_maps(init)
            if m is not None:
                out[GFS] = county_features(m, *county_latlon(g.fips.values))
                print(f"{sid} {g.name.iloc[0]}: GFS run {init:%Y-%m-%d %H} UTC, {len(m[2])} hours, "
                      f"max gust at a county {out.gfs_gust_max.max():.0f} m/s", flush=True)
            else:
                print(f"{sid}: GFS run {init} incomplete", flush=True)
        parts.append(out)
    pd.concat(parts, ignore_index=True).to_parquet(CNN / "gfs_storm_county.parquet", index=False)




def main_rolling():
    """Per-county lead (cnn/rolling_features.py): each county uses the GFS run available at its own advisory.
    -> data/processed/cnn/gfs_rolling_storm_county.parquet"""
    import pickle
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    tr = pickle.loads((CNN / "rolling_tracks.pkl").read_bytes())
    parts = []
    for sid, g in d.groupby("storm_id"):
        out = pd.DataFrame({"storm_id": sid, "fips": g.fips.values})
        if sid in tr and int(sid[-4:]) >= 2021:
            t = tr[sid]
            clat, clon = county_latlon(g.fips.values)
            vals = np.full((len(g), len(GFS)), np.nan)
            for k in np.unique(t["pick"]):
                init = gfs_init(t["adv"][k]["syn"])
                if init < pd.Timestamp("2021-03-01"):
                    continue
                m = run_maps(init)
                sel = t["pick"] == k
                if m is not None:
                    vals[sel] = county_features(m, clat[sel], clon[sel])
            out[GFS] = vals
            print(f"{sid} {g.name.iloc[0]}: {len(np.unique(t['pick']))} GFS runs, {np.isfinite(vals[:, 0]).mean():.0%} of counties", flush=True)
        parts.append(out)
    pd.concat(parts, ignore_index=True).to_parquet(CNN / "gfs_rolling_storm_county.parquet", index=False)


if __name__ == "__main__":
    main_rolling() if len(sys.argv) > 1 and sys.argv[1] == "rolling" else main()
