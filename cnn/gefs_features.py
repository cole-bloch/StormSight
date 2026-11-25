"""Honest gust forecasts from the GEFS control run, for as many of the 46 storms as public archives allow.

cnn/gfs_features.py showed that a global model's gust forecast helps once each county is forecast 36 h before the
storm reaches it, but GFS is only easy to get from 2021. The GEFS control member (the unperturbed run of NOAA's
global ensemble, 0.25 degrees) is public on AWS for two periods:

    2000-2019          the GEFSv12 REFORECAST (s3://noaa-gefs-retrospective): one run a day at 00 UTC. A reforecast
                       is today's model run again on past dates, so it is what a present-day forecaster would have
                       had, not what was on screen at the time; its starting conditions come from a reanalysis.
    23 Sep 2020 on     the operational GEFSv12 (s3://noaa-gefs-pds), same model.

Storms between January and 22 September 2020 (Bertha, Cristobal, Fay, Hanna, Isaias, Laura, Sally, Beta) have neither
and are left missing. To treat both periods alike only 00 UTC runs are used: for an advisory with synoptic time s,
the latest 00 UTC run that started at least 6 hours before s. Gusts every 3 h out to 120 h are read at each county.

Features (ge_*): the same seven as cnn/gfs_features.py.

    .venv/bin/python cnn/gefs_features.py            report protocol   -> gefs_storm_county.parquet
    .venv/bin/python cnn/gefs_features.py rolling    per-county lead   -> gefs_rolling_storm_county.parquet
    add "extra" to either for the ensemble (control + 4 members: ge_ens_*) and rain (ge_rain_*) features
                                                     -> gefs[_rolling]_extra_storm_county.parquet
"""
import pickle
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from radii_features import county_latlon

warnings.filterwarnings("ignore")
CNN = op.PROC / "cnn"
CACHE = CNN / "gefs_cache"
TMP = op.RAW / "gefs_tmp"
GE = ["ge_gust_max", "ge_gust_max9", "ge_h15", "ge_h20", "ge_h25", "ge_t_max"]
LAT0, LAT1, LON0, LON1 = 20.0, 50.0, 255.0, 300.0
RETRO = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/{y}/{d}00/{m}/Days%3A1-10/{v}_sfc_{d}00_{m}.grib2"
OPER = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/atmos/pgrb2sp25/ge{m}.t00z.pgrb2s.0p25.f{h:03d}"
MEMBERS = ["c00", "p01", "p02", "p03", "p04"]          # the reforecast has only these five
GE_ENS = ["ge_ens_max", "ge_ens_mean", "ge_ens_sd", "ge_ens_p20"]
GE_RAIN = ["ge_rain_total", "ge_rain_max6"]
OPER_START = pd.Timestamp("2020-09-23")


def _box(path):
    """Read every gust message of a grib file -> (steps in hours, values on the box, lats, lons)."""
    import xarray as xr
    ds = xr.open_dataset(path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    v = ds[list(ds.data_vars)[0]]
    v = v.sel(latitude=slice(LAT1, LAT0), longitude=slice(LON0, LON1))
    step = np.atleast_1d(v.step.values / np.timedelta64(1, "h")).astype(float)
    a = v.values.astype(np.float32)
    return step, a if a.ndim == 3 else a[None], v.latitude.values, v.longitude.values


def _get(url, path, rng=None):
    for _ in range(4):
        try:
            r = requests.get(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}, timeout=180)
            if r.status_code in (200, 206):
                path.write_bytes(r.content)
                return True
            if r.status_code == 404:
                return False
        except Exception:
            continue
    return False


def _oper_hour(day, h, member="c00", var="GUST"):
    url = OPER.format(d=day, h=h, m=member)
    try:
        idx = requests.get(url + ".idx", timeout=60)
        if idx.status_code != 200:
            return None
        lines = idx.text.strip().split("\n")
        for i, ln in enumerate(lines):
            if f":{var}:surface:" in ln:
                a = int(ln.split(":")[1])
                b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                p = TMP / f"o_{day}_{member}_{var}_{h:03d}.grib2"
                if not _get(url, p, (a, b)):
                    return None
                s, v, la, lo = _box(p)
                p.unlink()
                return float(h), v[0], la, lo
    except Exception:
        return None
    return None


def run_maps(init, member="c00", var="gust"):
    """(field (steps, lat, lon), hours, lats, lons) of the 00 UTC run of that day, or None; cached.
    var "gust" (m/s, every 3 h) or "apcp" (rain in mm per 6 h, every 6 h)."""
    CACHE.mkdir(exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    day = f"{init:%Y%m%d}"
    key = day if (member, var) == ("c00", "gust") else f"{day}_{member}_{var}"
    hours = range(3, 121, 3) if var == "gust" else range(6, 121, 6)
    f = CACHE / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return z["gust"], z["hours"], z["lat"], z["lon"]
    if (CACHE / f"{key}.none").exists():
        return None
    out = None
    if init.year <= 2019:
        p = TMP / f"r_{key}.grib2"
        if _get(RETRO.format(y=init.year, d=day, m=member, v=var), p):
            try:
                s, v, la, lo = _box(p)
                k = np.isin(s, list(hours))
                out = (v[k], s[k], la, lo)
            except Exception as e:
                print(f"  {day}: {e!r}"[:160], flush=True)
            p.unlink(missing_ok=True)
    elif init >= OPER_START:
        with ThreadPoolExecutor(8) as ex:
            res = [r for r in ex.map(lambda h: _oper_hour(day, h, member, var.upper()), hours) if r is not None]
        if len(res) >= 0.75 * len(hours):
            out = (np.stack([r[1] for r in res]), np.array([r[0] for r in res]), res[0][2], res[0][3])
    if out is None:
        (CACHE / f"{key}.none").write_text("")
        return None
    np.savez_compressed(f, gust=out[0], hours=out[1], lat=out[2], lon=out[3])
    return out


def county_features(m, clat, clon):
    gust, hours, la, lo = m
    i = np.clip(np.abs(la[:, None] - clat[None]).argmin(0), 1, len(la) - 2)
    j = np.clip(np.abs(lo[:, None] - np.mod(clon, 360)[None]).argmin(0), 1, len(lo) - 2)
    g = gust[:, i, j]
    g9 = np.max([gust[:, i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0)
    return np.c_[g.max(0), g9.max(0), 3 * (g >= 15).sum(0), 3 * (g >= 20).sum(0), 3 * (g >= 25).sum(0), hours[g.argmax(0)]]


def extra_features(init, clat, clon):
    """Ensemble (5 members) and rain features for counties: (n, len(GE_ENS) + len(GE_RAIN))."""
    out = np.full((len(clat), len(GE_ENS) + len(GE_RAIN)), np.nan)
    mx = []
    for m in MEMBERS:
        r = run_maps(init, m)
        if r is not None:
            mx.append(county_features(r, clat, clon)[:, 0])
    if len(mx) >= 3:
        mx = np.array(mx)
        out[:, :4] = np.c_[mx.max(0), mx.mean(0), mx.std(0), (mx >= 20).mean(0)]
    r = run_maps(init, "c00", "apcp")
    if r is not None:
        rain, hours, la, lo = r
        i = np.abs(la[:, None] - clat[None]).argmin(0)
        j = np.abs(lo[:, None] - np.mod(clon, 360)[None]).argmin(0)
        v = rain[:, i, j]
        out[:, 4:] = np.c_[v.sum(0), v.max(0)]
    return out


def init_for(synoptic):
    return (pd.Timestamp(synoptic) - pd.Timedelta(hours=6)).floor("24h")


def main(rolling, extra=False):
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    if rolling:
        tr = pickle.loads((CNN / "rolling_tracks.pkl").read_bytes())
    else:
        issued = pd.read_parquet(CNN / "forecast_storm_county.parquet").groupby("storm_id").fc_advisory_issued.first()
    parts = []
    for sid, g in d.groupby("storm_id"):
        out = pd.DataFrame({"storm_id": sid, "fips": g.fips.values})
        clat, clon = county_latlon(g.fips.values)
        cols = GE_ENS + GE_RAIN if extra else GE
        vals = np.full((len(g), len(cols)), np.nan)
        age = np.full(len(g), np.nan)
        if rolling and sid in tr:
            groups = [(tr[sid]["adv"][k]["syn"], tr[sid]["pick"] == k) for k in np.unique(tr[sid]["pick"])]
        elif not rolling and not pd.isna(issued.get(sid, pd.NaT)):
            groups = [((pd.Timestamp(issued[sid]) - pd.Timedelta(hours=3)).floor("6h"), np.ones(len(g), bool))]
        else:
            groups = []
        for syn, sel in groups:
            if extra:
                vals[sel] = extra_features(init_for(syn), clat[sel], clon[sel])
                continue
            m = run_maps(init_for(syn))
            if m is not None:
                vals[sel] = county_features(m, clat[sel], clon[sel])
                age[sel] = (pd.Timestamp(syn) - init_for(syn)).total_seconds() / 3600
        out[cols] = vals
        if not extra:
            out["ge_run_age_h"] = age
        parts.append(out)
        print(f"{sid} {g.name.iloc[0]}: {np.isfinite(vals[:, 0]).mean():.0%} of counties, "
              f"max gust {np.nanmax(vals[:, 0]) if np.isfinite(vals[:, 0]).any() else float('nan'):.0f} m/s", flush=True)
    name = ("gefs_rolling" if rolling else "gefs") + ("_extra" if extra else "") + "_storm_county.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(CNN / name, index=False)


if __name__ == "__main__":
    main("rolling" in sys.argv, "extra" in sys.argv)
