"""Honest, forecast-time storm features: only what the National Hurricane Center had published
about 36 hours before landfall.

For each storm the chosen advisory is the latest one ISSUED at least 36 hours before the first
US landfall. Storms that formed later than that use their first advisory, and the lead time is
recorded (some weak storms had only a few hours of warning). If a storm's first advisory came
after landfall, it gets no forecast information at all (features missing, maps empty).

From that advisory:
    forecast track   the official forecast positions (every 12 h out to 5 days) with forecast
                     peak wind; the same geometry as the best-track features is computed against
                     this forecast line instead of the real track:
                     fc_dist_km, fc_signed_dist_km (+ = right of the forecast motion),
                     fc_speed_kmh, fc_vmax_near_kt (forecast peak wind at the closest point),
                     fc_track_vmax_kt (strongest forecast wind anywhere), fc_vmax_now_kt and
                     fc_pmin_now_mb (the storm's state when the advisory was written)
    wind probabilities  NHC's chance of >= 34 / 50 / 64 kt winds within 120 h, from the
                     probability product of the same synoptic time (fc_p34, fc_p50, fc_p64)
    soil moisture    HRRR moisture availability at the advisory's synoptic time (fc_soil_moisture),
                     so it is measured before the forecast is made, not after
    lead time        fc_lead_h, hours between the advisory and the actual landfall

It also writes forecast maps on the HRRR grid for the honest storm-map CNN:
    data/processed/cnn/fcmaps/<storm>.npz  p34, p50, p64 (%), track_km (distance to the
                                           forecast track), vmax_kt (forecast peak wind of the
                                           closest forecast point)

Outputs: data/processed/cnn/forecast_storm_county.parquet, data/processed/cnn/fcmaps/

    .venv/bin/python cnn/forecast_features.py
"""
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from extra_data import wsp_archive, wsp_probs

CNN = op.PROC / "cnn"
RAW = op.RAW / "nhc_fcst"
LEAD = pd.Timedelta(hours=36)
TZ = {"UTC": 0, "GMT": 0, "AST": -4, "EDT": -4, "EST": -5, "CDT": -5, "CST": -6, "MDT": -6, "MST": -7}
ARCHIVE = "https://www.nhc.noaa.gov/gis/archive_forecast_results.php?id={id}&year={year}"
ZIP = "https://www.nhc.noaa.gov/gis/forecast/archive/{name}"
FC_FEATS = ["fc_dist_km", "fc_signed_dist_km", "fc_speed_kmh", "fc_vmax_near_kt", "fc_track_vmax_kt",
            "fc_vmax_now_kt", "fc_pmin_now_mb", "fc_lead_h"]
FC_NHC = ["fc_p34", "fc_p50", "fc_p64"]
FC_ALL = FC_FEATS + FC_NHC + ["fc_soil_moisture"]


def parse_advdate(s):
    """'1100 PM EDT Tue Sep 27 2022' (or the older '160606/0900', already UTC) -> UTC timestamp."""
    old = re.fullmatch(r"(\d{6})/(\d{4})", s.strip())
    if old:
        return pd.to_datetime(old.group(1) + old.group(2), format="%y%m%d%H%M")
    m = re.match(r"(\d{3,4})\s+(AM|PM)\s+([A-Z]{3})\s+\w{3}\s+(\w{3})\s+(\d{1,2})\s+(\d{4})", s.strip())
    hhmm, ampm, tz, mon, day, year = m.groups()
    hh, mm = int(hhmm[:-2]), int(hhmm[-2:])
    hh = hh % 12 + (12 if ampm == "PM" else 0)
    t = pd.Timestamp(f"{year}-{mon}-{day} {hh:02d}:{mm:02d}")
    return t - pd.Timedelta(hours=TZ[tz])


def advisories(sid):
    """All 5-day forecast advisories of a storm: list of (issue time UTC, points GeoDataFrame)."""
    basin_num, year = sid[:4].lower(), sid[4:]
    html = requests.get(ARCHIVE.format(id=basin_num, year=year), timeout=60).text
    names = sorted(set(re.findall(rf"{sid.lower()}_5day_\d{{3}}A?\.zip", html)))

    def load(name):
        path = RAW / name
        try:
            op.download(ZIP.format(name=name), path)
            with zipfile.ZipFile(path) as zf:
                shp = [n for n in zf.namelist() if n.endswith("pts.shp")]
            if not shp:
                return None
            pts = gpd.read_file(f"zip://{path}!{shp[0]}")
            return parse_advdate(pts.ADVDATE.iloc[0]), pts
        except Exception as e:
            print(f"  {name}: {e!r}"[:160])
            return None
    with ThreadPoolExecutor(8) as ex:
        out = [r for r in ex.map(load, names) if r is not None]
    return sorted(out, key=lambda r: r[0])


def forecast_track(pts, issued):
    """Forecast positions in EPSG:5070 with times and forecast peak wind (kt)."""
    pts = pts.sort_values("TAU")
    lon = pts.LON.astype(float).to_numpy()
    lat = pts.LAT.astype(float).to_numpy()
    x, y = Transformer.from_crs(4326, op.CRS_M, always_xy=True).transform(lon, lat)
    synoptic = (issued - pd.Timedelta(hours=3)).floor("6h")
    t = (synoptic + pd.to_timedelta(pts.TAU.astype(float), unit="h")).to_numpy()
    return np.c_[x, y], pts.MAXWIND.astype(float).to_numpy(), t, synoptic


def main(lead_h=36, table=None, suffix=""):
    """table: the storm-county table to use (default: the 46-storm modeling table); suffix is added
    to the output file name, so the extra storms of cnn/expand_storms.py get their own file."""
    global LEAD
    LEAD = pd.Timedelta(hours=lead_h)
    tag = "" if lead_h == 36 else f"_L{lead_h}"
    RAW.mkdir(parents=True, exist_ok=True)
    (CNN / "fcmaps").mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(table or op.PROC / "modeling_table.parquet")
    counties = op.load_counties().set_index("fips")
    grid = np.load(CNN / "hrrr/grid.npz")
    glat, glon = grid["lat"], grid["lon"]
    glon = np.where(glon > 180, glon - 360, glon)
    gx, gy = Transformer.from_crs(4326, op.CRS_M, always_xy=True).transform(glon.ravel(), glat.ravel())
    gxy = np.c_[gx, gy]
    gpts = shapely.points(np.c_[glon.ravel(), glat.ravel()])
    wsp = wsp_archive()
    from evaluate import hrrr_pixels
    pix = hrrr_pixels(d)
    from herbie import Herbie

    cache = CNN / f"fc_cache{tag}"
    cache.mkdir(exist_ok=True)
    rows = []
    for sid, g in d.groupby("storm_id"):
        if (cache / f"{sid}.parquet").exists() and (tag or (CNN / f"fcmaps/{sid}.npz").exists()):
            rows += pd.read_parquet(cache / f"{sid}.parquet").to_dict("records")
            continue
        n_before = len(rows)
        lf = pd.Timestamp(g.landfall_time.iloc[0])
        adv = advisories(sid)
        if not adv:
            print(f"{sid}: no forecast advisories found")
            continue
        early = [a for a in adv if a[0] <= lf - LEAD]
        before = [a for a in adv if a[0] < lf]
        if not before:                         # no advisory existed before landfall: nothing to forecast with
            print(f"{sid} {g.name.iloc[0]}: first advisory came after landfall; no forecast information")
            for f in g.fips.unique():
                rows.append({"storm_id": sid, "fips": f, "fc_advisory_issued": pd.NaT, "fc_lead_h": 0.0})
            if not tag:
                z0 = np.zeros(glat.shape, np.float16)
                np.savez_compressed(CNN / f"fcmaps/{sid}.npz", p34=z0, p50=z0, p64=z0, vmax_kt=z0,
                                    track_km=np.full(glat.shape, 5000, np.float16))
            pd.DataFrame(rows[n_before:]).to_parquet(cache / f"{sid}.parquet", index=False)
            continue
        issued, pts = early[-1] if early else before[0]
        F, vmax, T, synoptic = forecast_track(pts, issued)
        keep = vmax >= 34 if (vmax >= 34).sum() >= 2 else np.ones(len(vmax), bool)
        fips = g.fips.unique()
        P = counties.loc[fips, ["cx", "cy"]].to_numpy()
        dist, side, A, speed, _ = op._nearest_on_track(P, F, vmax[:, None], T, keep)
        lead_h = (lf - issued).total_seconds() / 3600

        # NHC wind-speed probabilities of the same synoptic time (or the latest one before it)
        tt = max([t for t in wsp if t <= synoptic.strftime("%Y%m%d%H")], default=None)
        cen = counties.loc[fips].geometry.centroid
        cen = gpd.GeoSeries(cen, crs=op.CRS_M).to_crs(4326).values
        z = op.download(f"https://www.nhc.noaa.gov/gis/forecast/archive/{tt}_wsp_120hr{wsp[tt]}.zip",
                        op.RAW / f"nhc_wsp/{tt}_wsp_120hr{wsp[tt]}.zip")
        pr = {kt: wsp_probs(z, tt, wsp[tt], kt, cen) for kt in (34, 50, 64)}

        # soil moisture at the synoptic time of the advisory (or the closest earlier hour HRRR has)
        soil = np.full(glat.size, np.nan)
        for back in range(0, 7):
            try:
                H = Herbie(synoptic - pd.Timedelta(hours=back), model="hrrr", product="sfc", fxx=0,
                           verbose=False, save_dir=op.RAW / "hrrr")
                m = H.xarray(":MSTAV:0 m underground", remove_grib=True)
                soil = m[list(m.data_vars)[0]].values.ravel()
                break
            except Exception:
                continue

        for i, f in enumerate(fips):
            rows.append({"storm_id": sid, "fips": f, "fc_advisory_issued": issued, "fc_lead_h": lead_h,
                         "fc_dist_km": dist[i] / 1000, "fc_signed_dist_km": side[i] * dist[i] / 1000,
                         "fc_speed_kmh": speed[i], "fc_vmax_near_kt": A[i, 0],
                         "fc_track_vmax_kt": vmax[keep].max(), "fc_vmax_now_kt": vmax[0],
                         "fc_pmin_now_mb": float(pts.sort_values("TAU").MSLP.astype(float).iloc[0]),
                         "fc_p34": pr[34][i], "fc_p50": pr[50][i], "fc_p64": pr[64][i],
                         "fc_soil_moisture": float(np.nanmean(soil[pix[f]]))})

        # forecast maps on the HRRR grid, for the honest storm CNN
        if not tag and not (CNN / f"fcmaps/{sid}.npz").exists():
            dgrid, _, Ag, _, _ = op._nearest_on_track(gxy, F, vmax[:, None], T, keep)
            maps = {f"p{kt}": wsp_probs(z, tt, wsp[tt], kt, gpts).reshape(glat.shape).astype(np.float16)
                    for kt in (34, 50, 64)}
            np.savez_compressed(CNN / f"fcmaps/{sid}.npz", **maps,
                                track_km=(dgrid / 1000).reshape(glat.shape).astype(np.float16),
                                vmax_kt=Ag[:, 0].reshape(glat.shape).astype(np.float16))
        pd.DataFrame(rows[n_before:]).to_parquet(cache / f"{sid}.parquet", index=False)
        print(f"{sid} {g.name.iloc[0]}: advisory issued {issued:%Y-%m-%d %H:%M} UTC, {lead_h:.0f} h before "
              f"landfall; forecast peak {vmax.max():.0f} kt; max p34 {pr[34].max():.0f}%", flush=True)

    out = pd.DataFrame(rows)
    out.to_parquet(CNN / f"forecast_storm_county{tag}{suffix}.parquet", index=False)
    print(f"{len(out):,} pairs; lead time (h) by storm:\n"
          f"{out.groupby('storm_id').fc_lead_h.first().describe().round(1).to_string()}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, default=36, help="hours before landfall the advisory must be issued")
    main(ap.parse_args().lead)
