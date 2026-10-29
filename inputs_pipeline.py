"""Tabular model inputs for the STAT 4243 outage project (forecasting side).

Every builder downloads its raw source into data/raw/<source>/, caches its cleaned output as
parquet in data/processed/inputs/, and returns a DataFrame keyed by
  (storm_id, fips)                  for hindcast / static features, or
  (storm_id, fips, advisory_time)   for NHC forecast features.
Missing values stay NaN; a <feature>_missing or *_flag column says why. Units: kt, km, mm, ft.
Used by data_inputs.ipynb.
"""
import gzip
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import requests
import shapely

import outage_pipeline as op

RAW, PROC = op.RAW, op.PROC
OUT = PROC / "inputs"
OUT.mkdir(parents=True, exist_ok=True)
CRS_M = op.CRS_M
KM_PER_NM = op.NM_TO_KM
EE_PROJECT = "cole-stat4243"
USABLE = ["observed", "likely_zero"]
UA = {"User-Agent": "StormSight-STAT4243-student-project/0.1"}


def get(url, dest, timeout=600, retries=6):
    """Download url to dest unless cached. Returns dest, or None on a 404. Backs off on 429/5xx."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(retries):
        try:
            r = requests.get(url, timeout=timeout, headers=UA)
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(15 * 2 ** i, 300))
                continue
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.rename(dest)
            return dest
        except requests.RequestException:
            if i == retries - 1:
                raise
            time.sleep(5 * (i + 1))
    raise requests.HTTPError(f"gave up on {url} after {retries} tries")


def cached(name):
    """Decorator: cache a builder's DataFrame as data/processed/inputs/<name>.parquet."""
    def deco(fn):
        def wrapper(*a, refresh=False, **k):
            p = OUT / f"{name}.parquet"
            if p.exists() and not refresh:
                return pd.read_parquet(p)
            df = fn(*a, **k)
            df.to_parquet(p, index=False)
            return df
        wrapper.__name__, wrapper.__doc__, wrapper.path, wrapper.fn = fn.__name__, fn.__doc__, OUT / f"{name}.parquet", fn
        return wrapper
    return deco


# ---------------------------------------------------------------- base table

def load_context():
    """HURDAT2 fixes, counties (CT legacy fix), the 49 selected storms and customer denominators."""
    hurdat, _ = op.parse_hurdat2(op.latest_hurdat2())
    counties = op.load_counties()
    fixes = op.track_fixes(hurdat)
    storms = op.select_storms(fixes, counties, range(2014, 2026))
    denom, _ = op.load_denominators()
    return hurdat, counties, fixes, storms, denom


@cached("pairs_base")
def base_pairs(counties, fixes, storms, denom):
    """The 10,567 modeling pairs (46 storms): cleaned EAGLE-I label plus best-track geometry.
    Same rules as data_sufficiency.ipynb (≥34-kt trimmed track, 300 km, usable untruncated labels)."""
    model_ids = sorted(pd.read_parquet(PROC / "learning_curve_46storms.parquet").held_out.unique())
    st = storms.loc[model_ids]
    pairs = op.build_pairs(st, fixes, counties, min_kt=34)
    files = op.eaglei_files()
    rows, seen, rng = [], {}, {}
    for y in sorted(set(st.year)):
        ys, yp = st[st.year == y], pairs[pairs.year == y]
        r, meta = op.scan_eaglei(y, files[y], set(yp.fips), list(zip(ys.win_start, ys.win_end)))
        rows.append(r); seen[y] = set(meta["fips_seen"]); rng[y] = (meta["first_time"], meta["last_time"])
    lab = op.build_labels(pairs, pd.concat(rows, ignore_index=True), seen, rng, denom)
    lab = lab[lab.label_status.isin(USABLE) & ~lab.window_truncated].reset_index(drop=True)
    lab["peak_frac_clipped"] = lab.peak_frac.clip(0, 1)
    lab = lab.rename(columns={c: c + "_bt" for c in
                              ["dist_km", "side", "speed_kmh", "time_near", "vmax_kt_near", "pmin_mb_near",
                               "r34_max_near", "r50_max_near", "r64_max_near", "track_vmax_kt", "dist_landfall_km"]})
    return lab


# ---------------------------------------------------------------- A1. NHC official forecasts (ATCF a-decks)

ADECK_URL = "https://ftp.nhc.noaa.gov/atcf/archive/{y}/a{sid}.dat.gz"
TAUS_MAX = 120
ISSUE_LAG = pd.Timedelta(hours=3)        # advisory text goes out 3 h after the synoptic time


def _latlon(s):
    v = float(s[:-1]) / 10
    return -v if s[-1] in "SW" else v


def parse_adeck(path, tech="OFCL"):
    """One row per (synoptic time, tau) of one aid; quadrant radii in nm, NaN where not given.
    A radius is set to 0 (not NaN) only when the forecast intensity is below that threshold."""
    recs = {}
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            p = [x.strip() for x in line.split(",")]
            if len(p) < 11 or p[4] != tech:
                continue
            tau = int(p[5])
            if tau > TAUS_MAX or not p[6] or not p[7]:
                continue
            key = (pd.Timestamp(p[2][:8] + " " + p[2][8:10] + ":00"), tau)
            r = recs.setdefault(key, {"lat": _latlon(p[6]), "lon": _latlon(p[7]),
                                      "vmax_kt": float(p[8]) if p[8] else np.nan,
                                      "pmin_mb": float(p[9]) if p[9] and float(p[9]) > 0 else np.nan,
                                      "status": p[10] if len(p) > 10 else ""})
            if len(p) >= 17 and p[11] in ("34", "50", "64") and p[12] in ("NEQ", "AAA"):
                q = [float(x) if x else np.nan for x in p[13:17]]
                if p[12] == "AAA":
                    q = [q[0]] * 4
                for name, v in zip(("ne", "se", "sw", "nw"), q):
                    r[f"r{p[11]}_{name}"] = v
    df = pd.DataFrame([{"synoptic_time": k[0], "tau": k[1], **v} for k, v in recs.items()])
    for thr in (34, 50, 64):
        for qd in ("ne", "se", "sw", "nw"):
            c = f"r{thr}_{qd}"
            if c not in df:
                df[c] = np.nan
            df.loc[df[c].isna() & (df.vmax_kt < thr), c] = 0.0
    return df.sort_values(["synoptic_time", "tau"]).reset_index(drop=True)


@cached("nhc_ofcl_tracks")
def ofcl_tracks(storms, before_h=120, after_h=24):
    """Official forecasts with synoptic time from landfall-120 h to landfall+24 h. The 24 h after the
    first US landfall keep the last forecasts before later landfalls (e.g. Ian: Dry Tortugas 02 UTC,
    Cayo Costa 19 UTC); filter on lead_time_h or fc_hrs_to_34kt to keep only true pre-impact rows."""
    out = []
    for sid, s in storms.iterrows():
        p = get(ADECK_URL.format(y=s.year, sid=sid.lower()), RAW / "atcf" / f"a{sid.lower()}.dat.gz")
        if p is None:
            continue
        df = parse_adeck(p)
        df = df[df.synoptic_time.between(s.landfall_time - pd.Timedelta(hours=before_h),
                                         s.landfall_time + pd.Timedelta(hours=after_h))]
        out.append(df.assign(storm_id=sid))
    tr = pd.concat(out, ignore_index=True)
    tr["advisory_time"] = tr.synoptic_time + ISSUE_LAG
    tr["valid_time"] = tr.synoptic_time + pd.to_timedelta(tr.tau, unit="h")
    return tr


def _to_xy(lon, lat):
    g = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(CRS_M)
    return np.c_[g.x.values, g.y.values]


def _quadrant(dx, dy):
    """Quadrant index of a displacement (0=NE, 1=SE, 2=SW, 3=NW); y is north in EPSG:5070 (close enough)."""
    return np.where(dx >= 0, np.where(dy >= 0, 0, 1), np.where(dy >= 0, 3, 2))


def interp_track(tr, step_h=0.5):
    """Linear interpolation of a track (time, x, y, vmax_kt, r34_*..r64_*) to step_h hours.
    Radius NaNs are filled from the nearest valid time first so a missing quadrant at one tau
    doesn't blank the whole segment."""
    tr = tr.sort_values("time").drop_duplicates("time")
    t0 = tr.time.iloc[0]
    th = ((tr.time - t0) / pd.Timedelta(hours=1)).to_numpy()
    grid = np.arange(0, th[-1] + 1e-9, step_h)
    out = {"time": t0 + pd.to_timedelta(grid, unit="h")}
    for c in ["x", "y", "vmax_kt", *op.RADII]:
        v = tr[c].astype(float).ffill().bfill().to_numpy() if c in op.RADII else tr[c].to_numpy(float)
        ok = ~np.isnan(v)
        out[c] = np.interp(grid, th[ok], v[ok]) if ok.sum() >= 2 else np.full(len(grid), v[ok][0] if ok.any() else np.nan)
    return pd.DataFrame(out)


def first_arrival(P, it, thr=34):
    """First interpolated time at which each point P (n,2) lies inside the thr-kt quadrant radii.
    NaT if never. Radii are converted nm -> km."""
    dx = P[:, None, 0] - it.x.to_numpy()[None]
    dy = P[:, None, 1] - it.y.to_numpy()[None]
    d = np.hypot(dx, dy) / 1000
    q = _quadrant(dx, dy)
    R = it[[f"r{thr}_{s}" for s in ("ne", "se", "sw", "nw")]].to_numpy() * KM_PER_NM   # (t, 4)
    rq = np.take_along_axis(R[None].repeat(len(P), 0), q[..., None], 2)[..., 0]
    inside = d <= rq
    hit = inside.any(1)
    idx = inside.argmax(1)
    return np.where(hit, it.time.to_numpy()[idx], np.datetime64("NaT"))


# ---------------------------------------------------------------- A2. Parametric (Holland 1980-type) wind field

KT_PER_MS = 1.943844
LAND_FACTOR = 0.85      # marine 10-m wind -> open-terrain land exposure (constant; checked against ERA5)
GUST_FACTOR = 1.40      # 1-min sustained -> 3-s gust over land (WMO TD-1555 style, rough exposure)
INFLOW_DEG = 20.0
TRANSLATION_FRAC = 0.55


def county_points(counties, spacing_km=10):
    """Sample points on a spacing_km grid inside each county (centroid if none fall inside).
    Returns DataFrame fips, x, y (EPSG:5070)."""
    out = []
    s = spacing_km * 1000
    for f, geom, cx, cy in zip(counties["fips"], counties.geometry, counties["cx"], counties["cy"]):
        x0, y0, x1, y1 = geom.bounds
        xs, ys = np.meshgrid(np.arange(np.floor(x0 / s) * s + s / 2, x1, s), np.arange(np.floor(y0 / s) * s + s / 2, y1, s))
        xs, ys = xs.ravel(), ys.ravel()
        m = shapely.contains_xy(geom, xs, ys)
        if not m.any():
            xs, ys, m = np.array([cx]), np.array([cy]), np.array([True])
        out.append(pd.DataFrame({"fips": f, "x": xs[m], "y": ys[m]}))
    return pd.concat(out, ignore_index=True)


def holland_rmax_km(vmax_kt, lat):
    """Radius of maximum wind, Willoughby, Darling & Rahn (2006) eq. 7a."""
    return 46.4 * np.exp(-0.0155 * (vmax_kt / KT_PER_MS) + 0.0169 * np.abs(lat))


def _holland_v(r_km, vm, rm, b):
    x = (rm / np.maximum(r_km, 0.1)) ** b
    return vm * np.sqrt(x * np.exp(1 - x))


def holland_b(vm_kt, rm_km, r34_km, lat):
    """Holland B: fitted so the profile hits 34 kt at the mean 34-kt radius when that radius is known,
    otherwise Vickery & Wadhera (2008): B = 1.881 - 0.00557 Rmax - 0.01097 lat. Clipped to [0.5, 2.5]."""
    b = np.clip(1.881 - 0.00557 * rm_km - 0.01097 * np.abs(lat), 0.5, 2.5)
    ok = np.isfinite(r34_km) & (r34_km > rm_km * 1.05) & (vm_kt > 36)
    lo, hi = np.full(ok.sum(), 0.3), np.full(ok.sum(), 3.0)
    for _ in range(40):                                # V decreases with B outside Rmax -> bisection
        mid = (lo + hi) / 2
        v = _holland_v(r34_km[ok], vm_kt[ok], rm_km[ok], mid)
        hi = np.where(v < 34, mid, hi); lo = np.where(v >= 34, mid, lo)
    b[ok] = np.clip((lo + hi) / 2, 0.5, 2.5)
    return b


def wind_field(points, it, lat):
    """Surface wind (kt) at points (n,2) for every interpolated track time.
    it: interpolated track (time, x, y, vmax_kt, radii); lat: track latitude at those times.
    Returns array (n, t) of 1-min sustained land wind."""
    dt_h = np.gradient(((it.time - it.time.iloc[0]) / pd.Timedelta(hours=1)).to_numpy())
    vx = np.gradient(it.x.to_numpy()) / np.maximum(dt_h, 1e-6) / 3600 * KT_PER_MS     # m/s -> kt
    vy = np.gradient(it.y.to_numpy()) / np.maximum(dt_h, 1e-6) / 3600 * KT_PER_MS
    vt = np.hypot(vx, vy)
    vm = it.vmax_kt.to_numpy(float)
    vm_sym = np.maximum(vm - TRANSLATION_FRAC * vt, 0.7 * vm)
    rm = holland_rmax_km(vm, lat)
    r34 = it[[f"r34_{q}" for q in ("ne", "se", "sw", "nw")]].replace(0, np.nan).mean(1).to_numpy() * KM_PER_NM
    b = holland_b(vm_sym, rm, r34, lat)
    dx = points[:, None, 0] - it.x.to_numpy()[None]
    dy = points[:, None, 1] - it.y.to_numpy()[None]
    r = np.hypot(dx, dy) / 1000
    v = _holland_v(r, vm_sym[None], rm[None], b[None])
    # cyclonic (counter-clockwise) tangential unit vector, rotated INFLOW_DEG towards the centre
    tx, ty = -dy / np.maximum(r * 1000, 1), dx / np.maximum(r * 1000, 1)
    a = np.deg2rad(INFLOW_DEG)
    ux, uy = tx * np.cos(a) - (dx / np.maximum(r * 1000, 1)) * np.sin(a), ty * np.cos(a) - (dy / np.maximum(r * 1000, 1)) * np.sin(a)
    scale = TRANSLATION_FRAC * v / np.maximum(vm_sym[None], 1)
    wx, wy = v * ux + scale * vx[None], v * uy + scale * vy[None]
    w = np.hypot(wx, wy) * LAND_FACTOR
    return np.where(np.isfinite(vm)[None], w, np.nan)


def wind_summary(pts, it, lat, step_h):
    """Per-county peak sustained wind (mean and max over sample points), peak gust and hours >= 34/50/64 kt."""
    w = wind_field(pts[["x", "y"]].to_numpy(), it, lat)
    d = pd.DataFrame({"fips": pts.fips.values, "wind_peak_kt": np.nanmax(w, 1)})
    for thr in (34, 50, 64):
        d[f"hrs_ge{thr}kt"] = (w >= thr).sum(1) * step_h
    g = d.groupby("fips")
    out = g.mean()
    out["wind_peak_max_kt"] = g.wind_peak_kt.max()
    out["gust_peak_kt"] = out.wind_peak_kt * GUST_FACTOR
    return out.reset_index()


def _lat_of(it):
    g = gpd.GeoSeries(gpd.points_from_xy(it.x, it.y), crs=CRS_M).to_crs("EPSG:4326")
    return g.y.to_numpy()


@cached("wind_bt")
def wind_bt(pairs, fixes, storms, pts, step_h=0.5):
    """Holland wind field driven by the HURDAT2 best track (all fixes inside the label window)."""
    out = []
    for sid, g in pairs.groupby("storm_id"):
        s = storms.loc[sid]
        tr = fixes[(fixes.storm_id == sid) & fixes.time.between(s.win_start, s.win_end)][["time", "x", "y", "vmax_kt", *op.RADII]]
        it = interp_track(tr, step_h)
        p = pts[pts.fips.isin(g.fips)]
        out.append(wind_summary(p, it, _lat_of(it), step_h).assign(storm_id=sid))
    w = pd.concat(out, ignore_index=True)
    return w.rename(columns={c: c + "_bt" for c in w.columns if c not in ("fips", "storm_id")})


# ---------------------------------------------------------------- A1 + A2 per advisory

def _bt_arrival(pairs, fixes, storms, step_h=0.5):
    """Best-track time each county centroid first falls inside the 34-kt radii (NaT if never)."""
    out = []
    for sid, g in pairs.groupby("storm_id"):
        s = storms.loc[sid]
        tr = fixes[(fixes.storm_id == sid) & fixes.time.between(s.win_start - pd.Timedelta(days=4), s.win_end)]
        it = interp_track(tr[["time", "x", "y", "vmax_kt", *op.RADII]], step_h)
        out.append(pd.DataFrame({"storm_id": sid, "fips": g.fips.values,
                                 "t34_arrival_bt": first_arrival(g[["cx", "cy"]].to_numpy(), it)}))
    return pd.concat(out, ignore_index=True)


KEYS_MAX_LAT = 25.3          # Florida Keys / Dry Tortugas lie south of this; mainland Florida does not


@cached("storm_landfalls")
def landfall_timing(fixes, counties, storms):
    """Per storm: the first HURDAT2 US landfall (the reference used for storm selection and the label
    window) and the first US *mainland* landfall: the first 'L' fix (TS/HU, >= 34 kt, within 25 km of a
    lower-48 county, as in select_storms) that is not in the Florida Keys / Dry Tortugas (lat < 25.3 N in
    Florida). Barrier islands count as mainland (Ian: Cayo Costa)."""
    lf = fixes[(fixes.record_id == "L") & fixes.storm_id.isin(storms.index)
               & fixes.status.isin(["TS", "HU"]) & (fixes.vmax_kt >= 34)]
    lf = gpd.sjoin_nearest(lf, counties[["fips", "state", "geometry"]], how="left", distance_col="d_us")
    lf = lf[lf.d_us <= 25_000].sort_values("time").drop_duplicates(["storm_id", "time"])
    keys = (lf.state == "FL") & (lf.lat < KEYS_MAX_LAT)
    first = lf.groupby("storm_id").first()
    main = lf[~keys].groupby("storm_id").first()
    out = pd.DataFrame(index=storms.index)
    out["first_us_landfall"] = storms.landfall_time
    out["first_us_landfall_lat"], out["first_us_landfall_lon"] = first.lat, first.lon
    out["us_mainland_landfall"] = main.time
    out["mainland_landfall_state"] = main.state
    out["mainland_landfall_lat"], out["mainland_landfall_lon"] = main.lat, main.lon
    out["mainland_landfall_vmax_kt"] = main.vmax_kt
    out["n_us_landfalls"] = lf.groupby("storm_id").size()
    out["mainland_minus_first_h"] = (out.us_mainland_landfall - out.first_us_landfall) / pd.Timedelta(hours=1)
    return out.rename_axis("storm_id").reset_index()


@cached("bt_arrival_holland")
def arrival_bt_holland(pairs, fixes, storms, step_h=0.5):
    """Per pair: t_34kt_arrival_bt = first time the best-track Holland wind at the county centroid reaches
    34 kt (NaT if it never does), the Holland peak at the centroid, and the time of best-track closest
    approach. ref_time = t_34kt_arrival_bt, else the closest-approach time (ref_time_kind says which):
    the county-specific clock that forecast lead times are measured against."""
    out = []
    for sid, g in pairs.groupby("storm_id"):
        s = storms.loc[sid]
        tr = fixes[(fixes.storm_id == sid) & fixes.time.between(s.win_start - pd.Timedelta(days=4), s.win_end)]
        it = interp_track(tr[["time", "x", "y", "vmax_kt", *op.RADII]], step_h)
        w = wind_field(g[["cx", "cy"]].to_numpy(), it, _lat_of(it))
        hit = (w >= 34).any(1)
        t34 = np.where(hit, it.time.to_numpy()[(w >= 34).argmax(1)], np.datetime64("NaT"))
        out.append(pd.DataFrame({"storm_id": sid, "fips": g.fips.values, "t_34kt_arrival_bt": t34,
                                 "centroid_wind_peak_kt_bt": np.nanmax(w, 1), "time_near_bt": g.time_near_bt.values}))
    d = pd.concat(out, ignore_index=True)
    d["t_34kt_arrival_bt"] = pd.to_datetime(d.t_34kt_arrival_bt)
    d["ref_time"] = d.t_34kt_arrival_bt.fillna(d.time_near_bt)
    d["ref_time_kind"] = np.where(d.t_34kt_arrival_bt.notna(), "t34_holland_bt", "closest_approach_bt")
    return d.drop(columns="time_near_bt")


@cached("nhc_forecast_features")
def forecast_features(pairs, fixes, storms, tracks, pts, step_h=0.5):
    """One row per (storm_id, fips, advisory_time): OFCL geometry at the county, hours until forecast
    34-kt arrival, and the Holland wind field run on the forecast track, plus the best-track
    equivalents of the time-dependent quantities (_bt)."""
    arr = _bt_arrival(pairs, fixes, storms, step_h)
    out = []
    for sid, g in pairs.groupby("storm_id"):
        s = storms.loc[sid]
        P = g[["cx", "cy"]].to_numpy()
        for syn, f in tracks[tracks.storm_id == sid].groupby("synoptic_time"):
            f = f[f.vmax_kt.notna()].sort_values("tau")
            if len(f) < 2:
                continue
            xy = _to_xy(f.lon, f.lat)
            f = f.assign(time=f.valid_time, x=xy[:, 0], y=xy[:, 1])
            A = f[["vmax_kt"]].to_numpy(float)
            d, side, attrs, speed, tnear = op._nearest_on_track(P, xy, A, f.time.to_numpy(), np.ones(len(f), bool))
            it = interp_track(f[["time", "x", "y", "vmax_kt", *op.RADII]], step_h)
            t34 = first_arrival(P, it)
            adv = syn + ISSUE_LAG
            row = pd.DataFrame({"storm_id": sid, "fips": g.fips.values, "synoptic_time": syn, "advisory_time": adv,
                                "lead_time_h": (s.landfall_time - adv) / pd.Timedelta(hours=1),
                                "fc_dist_km": d / 1000, "fc_side": side, "fc_vmax_kt_near": attrs[:, 0],
                                "fc_speed_kmh": speed,
                                "fc_hrs_to_closest": (pd.to_datetime(tnear) - adv) / pd.Timedelta(hours=1),
                                "fc_hrs_to_34kt": (pd.to_datetime(t34) - adv) / pd.Timedelta(hours=1),
                                "fc_horizon_h": float(f.tau.max()),
                                "fc_closest_at_horizon": tnear >= f.time.max().to_datetime64()})
            ws = wind_summary(pts[pts.fips.isin(g.fips)], it, _lat_of(it), step_h)
            ws = ws.rename(columns={c: "fc_" + c for c in ws.columns if c != "fips"})
            out.append(row.merge(ws, on="fips", how="left"))
    fc = pd.concat(out, ignore_index=True).merge(arr, on=["storm_id", "fips"], how="left")
    fc["hrs_to_34kt_bt"] = (fc.t34_arrival_bt - fc.advisory_time) / pd.Timedelta(hours=1)
    fc["fc_34kt_never"] = fc.fc_hrs_to_34kt.isna()
    return fc


@cached("nhc_forecast_errors")
def forecast_errors(tracks, fixes):
    """Track error (km, great-circle) and intensity error (forecast - best track, kt) per (advisory, tau)."""
    out = []
    for sid, f in tracks.groupby("storm_id"):
        bt = fixes[fixes.storm_id == sid].sort_values("time").drop_duplicates("time")
        th = (bt.time - bt.time.iloc[0]) / pd.Timedelta(hours=1)
        vh = (f.valid_time - bt.time.iloc[0]) / pd.Timedelta(hours=1)
        ok = vh.between(th.min(), th.max())
        f = f[ok]; vh = vh[ok]
        lat_bt, lon_bt = np.interp(vh, th, bt.lat), np.interp(vh, th, bt.lon)
        v_bt = np.interp(vh, th, bt.vmax_kt)
        la1, lo1, la2, lo2 = map(np.deg2rad, (f.lat.to_numpy(), f.lon.to_numpy(), lat_bt, lon_bt))
        h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        out.append(pd.DataFrame({"storm_id": sid, "synoptic_time": f.synoptic_time.values, "tau": f.tau.values,
                                 "track_err_km": 2 * 6371 * np.arcsin(np.sqrt(h)),
                                 "int_err_kt": f.vmax_kt.to_numpy() - v_bt}))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- A3. NHC wind speed probabilities

WSP_URL = "https://www.nhc.noaa.gov/gis/forecast/archive/{syn}_wsp_120hr{res}.zip"


def _band_value(s):
    """'<5%' -> 2.5, '5-10%' -> 7.5, '>90%' -> 95 (band midpoints, percent)."""
    s = str(s).strip().rstrip("%")
    if s.startswith("<"):
        return float(s[1:]) / 2
    if s.startswith(">"):
        return (float(s[1:]) + 100) / 2
    a, b = s.split("-")
    return (float(a) + float(b)) / 2


def _wsp_layers(syn):
    """{34|50|64: GeoDataFrame(prob_pct, geometry)} for one synoptic time, or None if not archived.
    2017+ uses the 5-km banded product; 2016 the 0.1-degree product (PWIND120, in %)."""
    tag = syn.strftime("%Y%m%d%H")
    for res in ("5km", "tenthDeg"):
        p = get(WSP_URL.format(syn=tag, res=res), RAW / "nhc_wsp" / f"{tag}_wsp_120hr{res}.zip")
        if p is not None:
            break
    else:
        return None
    import pyogrio
    have = set(pyogrio.list_layers(f"zip://{p}")[:, 0])
    out = {}
    for thr in (34, 50, 64):
        lyr = f"{tag}_wsp{thr}knt120hr_{res}"
        if lyr not in have:                  # no point reaches the lowest band for this threshold
            out[thr] = gpd.GeoDataFrame({"prob_pct": []}, geometry=[], crs=CRS_M)
            continue
        g = gpd.read_file(f"zip://{p}", layer=lyr)
        g = g.set_crs("EPSG:4326", allow_override=True).to_crs(CRS_M)
        g["prob_pct"] = g.PWIND120.astype(float) if "PWIND120" in g else g.PERCENTAGE.map(_band_value)
        g["geometry"] = g.geometry.buffer(0)
        out[thr] = g[["prob_pct", "geometry"]]
    return out


@cached("nhc_wind_probabilities")
def wind_probabilities(pairs, tracks, pts):
    """Cumulative 0-120 h probability (%) of >=34/50/64-kt winds per county at each advisory:
    mean and max over the county's 10-km sample points. Points outside every band are below the
    lowest band and get 0 (a real value, not a fill)."""
    jobs = tracks[["storm_id", "synoptic_time"]].drop_duplicates()
    with ThreadPoolExecutor(4) as ex:
        layers = dict(zip(jobs.synoptic_time.drop_duplicates(),
                          ex.map(_wsp_layers, jobs.synoptic_time.drop_duplicates())))
    out = []
    for sid, syn in jobs.itertuples(index=False):
        fips = pairs.loc[pairs.storm_id == sid, "fips"].unique()
        p = pts[pts.fips.isin(fips)]
        row = pd.DataFrame({"fips": fips})
        L = layers[syn]
        if L is None:
            row["wsp_missing"] = True
        else:
            gp = gpd.GeoDataFrame(p, geometry=gpd.points_from_xy(p.x, p.y), crs=CRS_M)
            for thr, g in L.items():
                j = gpd.sjoin(gp, g, how="left", predicate="within")
                j = j[~j.index.duplicated()].prob_pct.fillna(0.0)
                agg = j.groupby(p.fips.values).agg(["mean", "max"])
                row = row.merge(agg.rename(columns={"mean": f"wsp{thr}_mean_pct", "max": f"wsp{thr}_max_pct"}),
                                left_on="fips", right_index=True, how="left")
            row["wsp_missing"] = False
        out.append(row.assign(storm_id=sid, synoptic_time=syn))
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- B9. Grid infrastructure

OVERPASS = "https://overpass-api.de/api/interpreter"
HIFLD_TX = ("https://services1.arcgis.com/Hp6G80Pky0om7QvQ/arcgis/rest/services/"
            "Electric_Power_Transmission_Lines/FeatureServer/0/query")


def osm_substations(states):
    """power=substation nodes/ways/relations per state from Overpass (current OSM snapshot), cached per state."""
    out = []
    for st in sorted(states):
        dest = RAW / "osm" / f"substations_{st}.json"
        if not dest.exists():
            q = (f'[out:json][timeout:300];area["ISO3166-2"="US-{st}"][admin_level=4]->.a;'
                 f'(node["power"="substation"](area.a);way["power"="substation"](area.a);'
                 f'relation["power"="substation"](area.a););out center tags;')
            text = None
            for i in range(6):
                try:
                    r = requests.post(OVERPASS, data={"data": q}, headers=UA, timeout=400)
                    if r.status_code == 200 and "runtime error" not in r.text[:2000]:
                        json.loads(r.text)
                        text = r.text
                        break
                except (requests.RequestException, ValueError):
                    pass
                time.sleep(30 * (i + 1))
            if text is None:
                raise RuntimeError(f"Overpass failed for {st}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(text)
            time.sleep(5)
        els = json.loads(dest.read_text())["elements"]
        for e in els:
            lat = e.get("lat", e.get("center", {}).get("lat"))
            lon = e.get("lon", e.get("center", {}).get("lon"))
            if lat is None:
                continue
            t = e.get("tags", {})
            out.append({"osm_id": f'{e["type"][0]}{e["id"]}', "lat": lat, "lon": lon,
                        "substation": t.get("substation"), "voltage": t.get("voltage")})
    df = pd.DataFrame(out).drop_duplicates("osm_id")
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326").to_crs(CRS_M)
    return g


def hifld_transmission():
    """All HIFLD transmission lines (paged ArcGIS query, GeoJSON), cached as one GeoPackage."""
    dest = RAW / "hifld" / "transmission_lines.gpkg"
    if dest.exists():
        return gpd.read_file(dest)
    parts, off = [], 0
    while True:
        for i in range(6):
            try:
                r = requests.get(HIFLD_TX, params={"where": "1=1", "outFields": "ID,VOLTAGE,VOLT_CLASS,TYPE,STATUS",
                                                   "outSR": 4326, "f": "geojson", "resultOffset": off,
                                                   "resultRecordCount": 2000}, headers=UA, timeout=300)
                r.raise_for_status()
                break
            except requests.RequestException:
                if i == 5:
                    raise
                time.sleep(15 * (i + 1))
        # parse directly: GDAL tries to follow 'exceededTransferLimit' paging itself and fails without a URL
        g = gpd.GeoDataFrame.from_features(r.json()["features"], crs="EPSG:4326")
        if g.empty:
            break
        parts.append(g); off += len(g)
        if len(g) < 2000:
            break
    g = pd.concat(parts, ignore_index=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    g.to_file(dest)
    return g


@cached("grid_infrastructure")
def grid_infrastructure(counties, fips):
    """Per county: OSM substation count (+ per 1,000 km2) and HIFLD transmission-line km (all, >=230 kV)."""
    c = counties[counties["fips"].isin(fips)][["fips", "state", "ALAND", "geometry"]]
    sub = osm_substations(set(c.state))
    j = gpd.sjoin(sub, c[["fips", "geometry"]], predicate="within")
    n = j.groupby("fips").size()
    tx = hifld_transmission().to_crs(CRS_M)
    tx = tx[tx.STATUS.fillna("").str.upper().ne("NOT IN SERVICE")]
    ix = gpd.overlay(tx[["VOLTAGE", "geometry"]], c[["fips", "geometry"]], how="intersection", keep_geom_type=True)
    ix["km"] = ix.length / 1000
    out = pd.DataFrame({"fips": c["fips"].values, "aland_km2": c.ALAND.values / 1e6})
    out["n_substations"] = out.fips.map(n).fillna(0).astype(int)        # a real zero: no OSM substation in county
    out["substations_per_1000km2"] = out.n_substations / out.aland_km2 * 1000
    out["tx_line_km"] = out.fips.map(ix.groupby("fips").km.sum()).fillna(0.0)
    out["tx_line_km_ge230kv"] = out.fips.map(ix[ix.VOLTAGE >= 230].groupby("fips").km.sum()).fillna(0.0)
    out["tx_line_km_per_km2"] = out.tx_line_km / out.aland_km2
    return out


# ---------------------------------------------------------------- A6. Storm surge (P-Surge)

PSURGE_PAGE = "https://www.nhc.noaa.gov/gis/archive_psurge_results.php?id={id}&year={y}"
PSURGE_URL = "https://www.nhc.noaa.gov/gis/storm_surge/{f}"
COASTLINE = "https://www2.census.gov/geo/tiger/TIGER2022/COASTLINE/tl_2022_us_coastline.zip"


def coastal_counties(counties, buffer_km=5):
    """FIPS of counties within buffer_km of the Atlantic or Gulf coastline (TIGER 2022)."""
    cl = gpd.read_file(get(COASTLINE, RAW / "census/tl_2022_us_coastline.zip")).to_crs(CRS_M)
    cl = cl[cl.NAME.isin(["Atlantic", "Gulf"])]
    near = gpd.sjoin(counties[["fips", "geometry"]], gpd.GeoDataFrame(geometry=cl.buffer(buffer_km * 1000), crs=CRS_M),
                     predicate="intersects")
    return set(near["fips"])


def _psurge_files(sid):
    """{(synoptic_time, ft): filename} of P-Surge shapefile zips listed in the NHC archive for one storm."""
    html = get(PSURGE_PAGE.format(id=sid[:4].lower(), y=sid[4:]), RAW / "nhc_psurge" / f"index_{sid}.html")
    files = re.findall(r'storm_surge/(%s_psurge(\d+)_(\d{10})\.zip)' % sid.lower(), html.read_text(errors="replace"))
    return {(pd.Timestamp(t[:8] + " " + t[8:] + ":00"), int(ft)): f for f, ft, t in files}


def _psurge_layer(fname):
    p = get(PSURGE_URL.format(f=fname), RAW / "nhc_psurge" / fname)
    if p is None:
        return None
    if not any(n.endswith(".shp") for n in zipfile.ZipFile(p).namelist()):
        # NHC sometimes ships only the .shp.xml: the run exists but no cell reaches the lowest (1%) band
        return gpd.GeoDataFrame({"prob_pct": []}, geometry=[], crs=CRS_M)
    g = gpd.read_file(f"zip://{p}")
    col = next(c for c in g.columns if c.lower().startswith("psurge"))
    g = g.set_crs("EPSG:4326", allow_override=True).to_crs(CRS_M)
    return gpd.GeoDataFrame({"prob_pct": g[col].astype(float)}, geometry=g.geometry.buffer(0), crs=CRS_M)


@cached("nhc_psurge")
def psurge(pairs, tracks, pts, counties, substations=None, sub_threshold_pct=10):
    """Per (storm, county, advisory): max and mean probability (%) of surge + tide > 3 ft and > 6 ft above
    ground over 2-km points in the county (mean ~ area-weighted probability). The max saturates at 100% in
    tidal marsh (e.g. GA/SC), where normal high tide already exceeds 3 ft above ground, so prefer the mean.
    If substations are given, also counts those with P(>3 ft) >= sub_threshold_pct. Inland counties are NaN with psurge_inland=True;
    advisories without an archived P-Surge run are NaN with psurge_no_product=True."""
    coastal = coastal_counties(counties)
    jobs = tracks[["storm_id", "synoptic_time"]].drop_duplicates()
    out = []
    for sid, g in jobs.groupby("storm_id"):
        files = _psurge_files(sid)
        fips = pairs.loc[pairs.storm_id == sid, "fips"].unique()
        cf = [f for f in fips if f in coastal]
        # densify near the coast: 2-km points inside coastal counties
        cc = counties[counties["fips"].isin(cf)]
        p2 = county_points(cc, spacing_km=2) if len(cc) else pts.iloc[:0]
        gp = gpd.GeoDataFrame(p2, geometry=gpd.points_from_xy(p2.x, p2.y), crs=CRS_M)
        subs = substations[substations["fips"].isin(cf)] if substations is not None else None
        for syn in g.synoptic_time:
            row = pd.DataFrame({"storm_id": sid, "fips": fips, "synoptic_time": syn,
                                "psurge_inland": [f not in coastal for f in fips]})
            have = all((syn, ft) in files for ft in (3, 6))
            row["psurge_no_product"] = ~row.psurge_inland & (not have)
            if have and len(cf):
                for ft in (3, 6):
                    L = _psurge_layer(files[(syn, ft)])
                    j = gpd.sjoin(gp, L, how="left", predicate="within")
                    v = j[~j.index.duplicated()].prob_pct.fillna(0.0)
                    agg = v.groupby(p2.fips.values).agg(["max", "mean"])
                    row[f"psurge{ft}_max_pct"] = row.fips.map(agg["max"])
                    row[f"psurge{ft}_mean_pct"] = row.fips.map(agg["mean"])
                    if ft == 3 and subs is not None:
                        js = gpd.sjoin(subs[["fips", "geometry"]], L[L.prob_pct >= sub_threshold_pct], predicate="within")
                        n = js[~js.index.duplicated()].groupby("fips").size()
                        row["n_subst_psurge3_ge10pct"] = np.where(row.fips.isin(cf), row.fips.map(n).fillna(0), np.nan)
            out.append(row)
    df = pd.concat(out, ignore_index=True)
    for c in ["psurge3_max_pct", "psurge3_mean_pct", "psurge6_max_pct", "psurge6_mean_pct", "n_subst_psurge3_ge10pct"]:
        if c not in df:
            df[c] = np.nan
    return df


# ---------------------------------------------------------------- A4a. WPC QPF (forecast rain)

WPC_TAR = "https://ftp-wpc.ncep.noaa.gov/qpf_archive/{ym}.tar"         # Sep 2014 - Apr 2018
IEM_WPC = "https://mesonet.agron.iastate.edu/archive/data/{d:%Y/%m/%d}/model/wpc/p06m_{c:%Y%m%d%H}f{h:03d}.grb"
QPF_LEADS = range(6, 73, 6)
QPF_LATENCY = pd.Timedelta(hours=6)       # a cycle is usable only if it started >= 6 h before the synoptic time


def _wpc_file(cycle, fh):
    """Local path of one 6-h QPF grid, fetched from the WPC monthly tar (<= Apr 2018) or IEM; None if absent."""
    name = f"p06m_{cycle:%Y%m%d%H}f{fh:03d}.grb"
    d = RAW / "wpc_qpf" / f"{cycle:%Y%m}"
    if (d / name).exists():
        return d / name
    if cycle < pd.Timestamp("2018-05-01"):
        tar = get(WPC_TAR.format(ym=f"{cycle:%Y%m}"), RAW / "wpc_qpf" / f"{cycle:%Y%m}.tar", timeout=1800)
        marker = d / ".extracted"
        if tar is not None and not marker.exists():
            import tarfile
            d.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar) as t:
                t.extractall(d, members=[m for m in t.getmembers() if m.name.startswith("p06m_")], filter="data")
            marker.touch()
        return d / name if (d / name).exists() else None
    return get(IEM_WPC.format(d=cycle, c=cycle, h=fh), d / name)


def _qpf72_at(cycle, P_lonlat):
    """72-h QPF (mm) from one cycle sampled at lon/lat points, or None if any 6-h grid is missing."""
    import rasterio
    from pyproj import Transformer
    files = [_wpc_file(cycle, h) for h in QPF_LEADS]
    if any(f is None for f in files):
        return None
    tot = None
    for f in files:
        with rasterio.open(f) as r:
            if tot is None:
                tf = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True)
                xs, ys = tf.transform(P_lonlat[:, 0], P_lonlat[:, 1])
                rows, cols = map(np.asarray, rasterio.transform.rowcol(r.transform, xs, ys))
                ok = (rows >= 0) & (rows < r.height) & (cols >= 0) & (cols < r.width)
                tot = np.zeros(len(xs))
            a = r.read(1).astype(float)
            a[(a < 0) & (a > -1)] = 0.0             # GRIB packing noise (about -0.009 mm)
            a[(a <= -1) | (a > 2000)] = np.nan
            v = np.full(len(tot), np.nan)
            v[ok] = a[rows[ok], cols[ok]]
            tot = tot + v
    return tot


@cached("wpc_qpf")
def wpc_qpf(pairs, tracks, pts):
    """Per (storm, county, advisory): 72-h WPC QPF (mm), mean and max over sample points, from the latest
    cycle that is complete and started at least 6 h before the advisory's synoptic time."""
    lonlat = gpd.GeoSeries(gpd.points_from_xy(pts.x, pts.y), crs=CRS_M).to_crs("EPSG:4326")
    LL = np.c_[lonlat.x, lonlat.y]
    cache = {}

    def at(cycle):
        if cycle not in cache:
            cache[cycle] = _qpf72_at(cycle, LL)
        return cache[cycle]

    jobs = tracks[["storm_id", "synoptic_time"]].drop_duplicates()
    # prefetch candidate cycles in parallel (latest 4 six-hourly cycles before each advisory)
    cand = sorted({(syn - QPF_LATENCY).floor("6h") - pd.Timedelta(hours=6 * k) for syn in jobs.synoptic_time for k in range(4)})
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda ch: _wpc_file(*ch), [(c, h) for c in cand for h in QPF_LEADS if c >= pd.Timestamp("2018-05-01")]))
    out = []
    for sid, syn in jobs.itertuples(index=False):
        fips = pairs.loc[pairs.storm_id == sid, "fips"].unique()
        m = pts.fips.isin(fips).to_numpy()
        row = pd.DataFrame({"storm_id": sid, "fips": fips, "synoptic_time": syn})
        c0 = (syn - QPF_LATENCY).floor("6h")
        for k in range(4):
            c = c0 - pd.Timedelta(hours=6 * k)
            v = at(c)
            if v is not None:
                agg = pd.Series(v[m]).groupby(pts.fips.values[m]).agg(["mean", "max"])
                row["qpf72_mean_mm"] = row.fips.map(agg["mean"])
                row["qpf72_max_mm"] = row.fips.map(agg["max"])
                row["qpf_cycle"] = c
                break
        else:
            row["qpf72_mean_mm"] = np.nan; row["qpf72_max_mm"] = np.nan; row["qpf_cycle"] = pd.NaT
        out.append(row)
    df = pd.concat(out, ignore_index=True)
    df["qpf_missing"] = df.qpf72_mean_mm.isna()
    df["qpf_cycle_age_h"] = (df.synoptic_time - df.qpf_cycle) / pd.Timedelta(hours=1)
    return df


# ---------------------------------------------------------------- Earth Engine helpers

_EE_READY = False


def ee_init():
    """Initialize Earth Engine once per process (retrying transient network errors)."""
    global _EE_READY
    import ee
    for i in range(5):
        if _EE_READY:
            break
        try:
            ee.Initialize(project=EE_PROJECT)
            ee.data.setDeadline(300_000)          # ms; a request that hangs (e.g. after sleep) fails and is retried
            _EE_READY = True
        except Exception:
            if i == 4:
                raise
            time.sleep(10 * (i + 1))
    return ee


def _ee_fc(ee, gdf, tol_m=300):
    """Counties -> ee.FeatureCollection (EPSG:4326, simplified by tol_m) with a 'fips' property."""
    g = gdf[["fips", "geometry"]].copy()
    g["geometry"] = g.geometry.simplify(tol_m)
    g = g.to_crs("EPSG:4326")
    return ee.FeatureCollection(json.loads(g.to_json()))


def ee_reduce(img, counties, reducer, scale, chunk=60, workers=6, tile_scale=4):
    """reduceRegions of img over counties in chunks (parallel). Returns DataFrame with fips + band outputs."""
    ee = ee_init()
    parts = [counties.iloc[i:i + chunk] for i in range(0, len(counties), chunk)]

    def run(part):
        for i in range(4):
            try:
                fc = img.reduceRegions(collection=_ee_fc(ee, part), reducer=reducer, scale=scale, tileScale=tile_scale)
                feats = fc.getInfo()["features"]
                return pd.DataFrame([f["properties"] for f in feats])
            except Exception as e:                      # transient EE errors / rate limits
                if i == 3:
                    raise
                time.sleep(10 * (i + 1))
    with ThreadPoolExecutor(workers) as ex:
        return pd.concat(list(ex.map(run, parts)), ignore_index=True)


# ---------------------------------------------------------------- A4b / A5 / A7: EE hazard (hindcast) per storm

@cached("ee_hazard_obs")
def ee_hazard_obs(pairs, storms, counties, fc_bt_arrival):
    """Per (storm, county), observed / reanalysis quantities (all hindcast, never forecast inputs except soil):
    - imerg_rain_mm_mean/_max: GPM IMERG V07 storm total, landfall-1 d to landfall+3 d.
    - era5_gust_kt_mean/_max: max ERA5 hourly instantaneous 10-m gust over landfall-1 d to landfall+3 d
      (validation of the Holland model only).
    - soil_moisture_7d: ERA5-Land layer-1 volumetric soil water (m3/m3), county mean over the 7 days before
      the county's best-track 34-kt arrival (or before closest approach if 34-kt winds never arrive)."""
    ee = ee_init()
    out = []
    cache = OUT / "ee_hazard_obs_by_storm"
    cache.mkdir(exist_ok=True)
    for sid, g in pairs.groupby("storm_id"):
        if (cache / f"{sid}.parquet").exists():
            out.append(pd.read_parquet(cache / f"{sid}.parquet"))
            continue
        s = storms.loc[sid]
        c = counties[counties["fips"].isin(g.fips)]
        t0, t1 = s.landfall_time - pd.Timedelta(days=1), s.landfall_time + pd.Timedelta(days=3)
        d0, d1 = ee.Date(t0.isoformat()), ee.Date(t1.isoformat())
        rain = (ee.ImageCollection("NASA/GPM_L3/IMERG_V07").filterDate(d0, d1).select("precipitation")
                .sum().multiply(0.5).rename("imerg_rain_mm"))
        gust = (ee.ImageCollection("ECMWF/ERA5/HOURLY").filterDate(d0, d1).select("instantaneous_10m_wind_gust")
                .max().multiply(KT_PER_MS).rename("era5_gust_kt"))
        red = ee.Reducer.mean().combine(ee.Reducer.max(), sharedInputs=True)
        r1 = ee_reduce(rain, c, red, 5000).rename(columns={"mean": "imerg_rain_mm_mean", "max": "imerg_rain_mm_max"})
        r2 = ee_reduce(gust, c, red, 5000).rename(columns={"mean": "era5_gust_kt_mean", "max": "era5_gust_kt_max"})
        # daily soil moisture, landfall-12 d .. landfall+2 d, one band per day
        days = pd.date_range(s.landfall_time.normalize() - pd.Timedelta(days=12), s.landfall_time.normalize() + pd.Timedelta(days=2))
        sm_ic = (ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select("volumetric_soil_water_layer_1")
                 .filterDate(ee.Date(days[0].isoformat()), ee.Date((days[-1] + pd.Timedelta(days=1)).isoformat())))
        sm = sm_ic.toBands().rename([f"sm_{d:%Y%m%d}" for d in days])
        r3 = ee_reduce(sm, c, ee.Reducer.mean(), 5000)
        df = r1.merge(r2, on="fips").merge(r3, on="fips").assign(storm_id=sid)
        ref = g[["fips"]].merge(fc_bt_arrival[fc_bt_arrival.storm_id == sid][["fips", "t34_arrival_bt"]], on="fips", how="left")
        ref = ref.merge(g[["fips", "time_near_bt"]], on="fips")
        ref["sm_ref_time"] = ref.t34_arrival_bt.fillna(ref.time_near_bt)
        ref["sm_ref"] = np.where(ref.t34_arrival_bt.notna(), "bt_34kt_arrival", "bt_closest_approach")
        df = df.merge(ref[["fips", "sm_ref_time", "sm_ref"]], on="fips")
        smcols = [f"sm_{d:%Y%m%d}" for d in days]
        vals = df[smcols].to_numpy(float)
        refday = df.sm_ref_time.dt.normalize().to_numpy()
        win = np.array([[(refday[i] - pd.Timedelta(days=7)) <= np.datetime64(d) < refday[i] for d in days] for i in range(len(df))])
        df["soil_moisture_7d"] = np.where(win.any(1), np.nanmean(np.where(win, vals, np.nan), 1), np.nan)
        df = df.drop(columns=smcols)
        df.to_parquet(cache / f"{sid}.parquet", index=False)
        out.append(df)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- C11 / C12 / C15: EE static land features

ANNUAL_NLCD = "projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER"
TCC = "projects/gtac-data-publish/assets/TCC/Product_Version/2025-6"
META_CH = "projects/meta-forest-monitoring-okw37/assets/CanopyHeight"
NLCD_GROUPS = {"forest": [41, 42, 43], "developed": [21, 22, 23, 24], "wetland": [90, 95], "water": [11]}


@cached("ee_landcover_by_vintage")
def ee_landcover(pairs, counties):
    """Per (county, vintage = storm year - 1): Annual NLCD % forest / developed / wetland (share of land, i.e.
    excluding open water) and USFS tree canopy cover % (TCC 2025-6 release), both at 90 m."""
    ee = ee_init()
    need = pairs.assign(vintage=pairs.year - 1)[["fips", "vintage"]].drop_duplicates()
    out = []
    for v, g in need.groupby("vintage"):
        c = counties[counties["fips"].isin(g.fips)]
        lc = ee.ImageCollection(ANNUAL_NLCD).filter(ee.Filter.eq("year", int(v))).first().select([0], ["lc"])
        h = ee_reduce(lc, c, ee.Reducer.frequencyHistogram(), 90)
        rows = []
        for f, hist in zip(h.fips, h.histogram):
            hist = {int(float(k)): n for k, n in (hist or {}).items()}
            tot = sum(hist.values()); water = sum(hist.get(k, 0) for k in NLCD_GROUPS["water"])
            land = tot - water
            r = {"fips": f, "vintage": v, "nlcd_water_pct": 100 * water / tot if tot else np.nan}
            for k in ("forest", "developed", "wetland"):
                r[f"nlcd_{k}_pct"] = 100 * sum(hist.get(c_, 0) for c_ in NLCD_GROUPS[k]) / land if land else np.nan
            rows.append(r)
        lcdf = pd.DataFrame(rows)
        tcc = (ee.ImageCollection(TCC).filter(ee.Filter.eq("year", int(v)))
               .filterBounds(ee.Geometry.Point([-84, 33])).first().select("NLCD_Percent_Tree_Canopy_Cover"))
        tcc = tcc.updateMask(tcc.lte(100)).rename("tree_canopy_pct")
        t = ee_reduce(tcc, c, ee.Reducer.mean(), 90).rename(columns={"mean": "tree_canopy_pct"})
        out.append(lcdf.merge(t[["fips", "tree_canopy_pct"]], on="fips", how="left"))
    return pd.concat(out, ignore_index=True)


@cached("ee_terrain_canopy_height")
def ee_terrain(counties):
    """Static per county: mean canopy height (m, Meta/WRI 1 m CHM, imagery 2009-2020, at 100 m) and
    USGS 3DEP mean elevation (m) and % of land area below 3 m (open water masked with Annual NLCD 2021)."""
    ee = ee_init()
    ch = ee.ImageCollection(META_CH).mosaic().select([0], ["canopy_height_m"])
    a = ee_reduce(ch, counties, ee.Reducer.mean(), 100).rename(columns={"mean": "canopy_height_m"})
    water = ee.ImageCollection(ANNUAL_NLCD).filter(ee.Filter.eq("year", 2021)).first().select([0]).eq(11)
    dem = ee.ImageCollection("USGS/3DEP/10m_collection").mosaic().select("elevation").updateMask(water.Not())
    img = dem.rename("elev_m").addBands(dem.lt(3).multiply(100).rename("pct_below_3m"))
    b = ee_reduce(img, counties, ee.Reducer.mean(), 90).rename(columns={"elev_m": "elev_mean_m"})
    return a[["fips", "canopy_height_m"]].merge(b[["fips", "elev_mean_m", "pct_below_3m"]], on="fips", how="outer")


# ---------------------------------------------------------------- B8 / C13: ACS 5-year and CDC SVI

ACS_TABLES = {"B01003": [1], "B25024": [1, 10], "B25035": [1], "B19013": [1],
              "B01001": [1, *range(20, 26), *range(44, 50)]}
ACS_API = "https://api.census.gov/data/{v}/acs/acs5"
ACS_TBSF = "https://www2.census.gov/programs-surveys/acs/summary_file/{v}/table-based-SF/data/5YRData/acsdt5y{v}-{t}.dat"


def census_key():
    import os
    k = os.environ.get("CENSUS_API_KEY")
    p = RAW / "census" / "api_key.txt"
    return k or (p.read_text().strip() if p.exists() else None)


def _acs_api(v, key):
    cols = [f"{t}_{i:03d}E" for t, ii in ACS_TABLES.items() for i in ii]
    dest = RAW / "census" / f"acs5_{v}_county.json"
    if not dest.exists():
        for i in range(4):
            try:
                r = requests.get(ACS_API.format(v=v), params={"get": ",".join(cols), "for": "county:*", "key": key},
                                 timeout=300, headers=UA)
            except requests.RequestException:
                r = None                                    # the exception text would contain the key
            if r is not None and r.ok and r.text.startswith("["):
                break
            time.sleep(10 * (i + 1))
        else:                                               # never echo the URL: it carries the key
            raise requests.HTTPError(f"ACS API {v}: HTTP {getattr(r, 'status_code', 'no response')}")
        dest.write_text(r.text)
    rows = json.loads(dest.read_text())
    df = pd.DataFrame(rows[1:], columns=rows[0])
    df["fips"] = df.state + df.county
    return df.set_index("fips")[cols].apply(pd.to_numeric, errors="coerce")


def _acs_tbsf(v):
    """County rows of the table-based summary file (2021+), streamed so only counties are kept on disk."""
    parts = []
    for t, ii in ACS_TABLES.items():
        dest = RAW / "census" / f"acs5_{v}_{t}_county.csv"
        if not dest.exists():
            with requests.get(ACS_TBSF.format(v=v, t=t.lower()), stream=True, timeout=600, headers=UA) as r:
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                r.encoding = "utf-8"
                lines = r.iter_lines(decode_unicode=True)
                header = next(lines)
                keep = [header] + [ln for ln in lines if ln.startswith("0500000US")]
            dest.write_text("\n".join(keep))
        d = pd.read_csv(dest, sep="|", dtype=str)
        d["fips"] = d.GEO_ID.str[-5:]
        d = d.set_index("fips")[[f"{t}_E{i:03d}" for i in ii]]
        d.columns = [f"{t}_{i:03d}E" for i in ii]
        parts.append(d.apply(pd.to_numeric, errors="coerce"))
    return pd.concat(parts, axis=1)


def _acs_derive(d):
    d = d.mask(d < -1e5)                                      # Census sentinels (-666666666 etc.)
    out = pd.DataFrame(index=d.index)
    out["acs_pop"] = d.B01003_001E
    out["pct_mobile_homes"] = 100 * d.B25024_010E / d.B25024_001E
    out["median_year_built"] = d.B25035_001E
    out["median_hh_income"] = d.B19013_001E
    old = d[[f"B01001_{i:03d}E" for i in [*range(20, 26), *range(44, 50)]]].sum(1, min_count=12)
    out["pct_age65plus"] = 100 * old / d.B01001_001E
    return out


@cached("acs_by_vintage")
def acs(pairs, counties):
    """ACS 5-year per (county, requested vintage = storm year - 1). 2021+ vintages come from the keyless
    table-based summary files; earlier ones from the Census API, which needs a key (CENSUS_API_KEY or
    data/raw/census/api_key.txt). If a county is absent from its vintage (e.g. Connecticut legacy counties from
    2022 on), the latest earlier vintage that has it is used; acs_vintage_used records which."""
    key = census_key()
    req = sorted(set(pairs.year - 1))
    have = {}
    for v in range(min(req) - 3, max(req) + 1):
        try:
            d = _acs_tbsf(v) if v >= 2021 else (_acs_api(v, key) if key else None)
        except requests.RequestException:
            d = None
        if d is not None:
            have[v] = _acs_derive(d)
    fips = sorted(set(pairs.fips))
    out = []
    for v in req:
        for f in fips:
            r = {"fips": f, "acs_vintage": v, "acs_vintage_used": np.nan}
            for u in sorted([x for x in have if x <= v], reverse=True):
                if f in have[u].index and have[u].loc[f].notna().any():
                    r.update(have[u].loc[f].to_dict()); r["acs_vintage_used"] = u
                    break
            out.append(r)
    df = pd.DataFrame(out)
    df["acs_missing"] = df.acs_vintage_used.isna()
    area = counties.set_index("fips").ALAND / 1e6
    df["pop_density_per_km2"] = df.acs_pop / df.fips.map(area)
    return df


SVI_URL = "https://svi.cdc.gov/Documents/Data/{y}/csv/states_counties/SVI_{y}_US_county.csv"
SVI_YEARS = [2014, 2016, 2018, 2020, 2022]


@cached("svi_by_vintage")
def svi(pairs):
    """CDC/ATSDR SVI overall percentile (RPL_THEMES, 0-1) per (county, requested vintage = storm year - 1),
    taking the latest SVI release <= that year that contains the county (CT legacy counties fall back to 2020)."""
    tabs = {}
    for y in SVI_YEARS:
        d = pd.read_csv(get(SVI_URL.format(y=y), RAW / "svi" / f"SVI_{y}_US_county.csv"), dtype={"FIPS": str})
        d["fips"] = d.FIPS.str.zfill(5)
        tabs[y] = d.set_index("fips").RPL_THEMES.where(lambda s: s >= 0)
    out = []
    for v in sorted(set(pairs.year - 1)):
        for f in sorted(set(pairs.fips)):
            r = {"fips": f, "svi_vintage": v, "svi_overall": np.nan, "svi_year_used": np.nan}
            for y in sorted([y for y in SVI_YEARS if y <= v], reverse=True):
                if f in tabs[y].index and pd.notna(tabs[y].get(f)):
                    r["svi_overall"], r["svi_year_used"] = tabs[y][f], y
                    break
            out.append(r)
    df = pd.DataFrame(out)
    df["svi_missing"] = df.svi_overall.isna()
    return df


# ---------------------------------------------------------------- C14: utilities (EIA-861)

EIA_URLS = ["https://www.eia.gov/electricity/data/eia861/zip/f861{y}.zip",
            "https://www.eia.gov/electricity/data/eia861/archive/zip/f861{y}.zip"]
BA_RTO = {"MISO": "MISO", "PJM": "PJM", "ERCO": "ERCOT", "SWPP": "SPP", "NYIS": "NYISO", "ISNE": "ISO-NE", "CISO": "CAISO"}
SOUTHEAST = {"FL", "GA", "AL", "SC", "NC", "TN", "MS", "KY", "VA"}


def _eia_zip(y):
    dest = RAW / "eia861" / f"f861{y}.zip"
    if dest.exists() and zipfile.is_zipfile(dest):
        return dest
    for u in EIA_URLS:
        r = requests.get(u.format(y=y), timeout=300, headers=UA)
        if r.ok and r.content[:2] == b"PK":                 # EIA returns an HTML page (200) for wrong paths
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return dest
    return None


def _eia_sheet(z, prefix, header):
    name = next(n for n in z.namelist() if Path(n).name.lower().startswith(prefix.lower()) and n.endswith((".xlsx", ".xls")))
    return pd.read_excel(z.open(name), sheet_name=0, header=header)


def _reliability(z):
    """Utility x state SAIDI / SAIFI without major event days (IEEE 1366 when reported, else 'other' standard).
    Handles the 2-row header (<= 2017: 'SAIDI Without MED') and the 3-row header (2018+)."""
    raw = _eia_sheet(z, "Reliability", None)
    depth = 3 if raw.iloc[2].astype(str).str.contains("Utility Number|Data Year").any() else 2
    hdr = raw.iloc[:depth].copy()
    for i in range(depth - 1):
        hdr.iloc[i] = hdr.iloc[i].ffill()
    lab = [" | ".join(str(x) for x in hdr[c]) for c in raw.columns]
    no_med = lambda l: "Without Major" in l or "Without MED" in l

    def col(std, metric):
        return next(i for i, l in enumerate(lab) if l.startswith(std) and no_med(l) and metric in l and "LOS" not in l)
    body = raw.iloc[depth:]
    num = lambda i: pd.to_numeric(body.iloc[:, i], errors="coerce")
    uid = next(i for i, l in enumerate(lab) if "Utility Number" in l)
    st = next(i for i, l in enumerate(lab) if l.rstrip().endswith("State"))
    d = pd.DataFrame({"utility_id": pd.to_numeric(body.iloc[:, uid], errors="coerce"), "state": body.iloc[:, st],
                      "saidi_ieee": num(col("IEEE", "SAIDI")), "saifi_ieee": num(col("IEEE", "SAIFI")),
                      "saidi_other": num(col("Other", "SAIDI")), "saifi_other": num(col("Other", "SAIFI"))})
    d["saidi_noMED"] = d.saidi_ieee.fillna(d.saidi_other)
    d["saifi_noMED"] = d.saifi_ieee.fillna(d.saifi_other)
    d["reliability_standard"] = np.where(d.saidi_ieee.notna(), "IEEE", np.where(d.saidi_other.notna(), "other", None))
    return d.dropna(subset=["utility_id"]).drop_duplicates(["utility_id", "state"])[
        ["utility_id", "state", "saidi_noMED", "saifi_noMED", "reliability_standard"]]


def _norm_county(s):
    s = str(s).lower().replace("saint ", "st ").replace("ste. ", "ste ").replace("st. ", "st ")
    s = re.sub(r"\b(county|parish|borough|census area|municipality)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


def _county_names():
    """fips, state, normalized NAMELSAD key ('roanokecity' vs 'roanoke'), with CT legacy counties."""
    base = "https://www2.census.gov/geo/tiger/GENZ{y}/shp/cb_{y}_us_county_500k.zip"
    c22 = gpd.read_file(get(base.format(y=2022), RAW / "census/cb_2022_us_county_500k.zip"), ignore_geometry=True)
    c21 = gpd.read_file(get(base.format(y=2021), RAW / "census/cb_2021_us_county_500k.zip"), ignore_geometry=True)
    c21 = c21[c21.STATEFP == "09"].assign(STUSPS="CT")
    c = pd.concat([c22[c22.STATEFP != "09"], c21])
    return pd.DataFrame({"fips": c.GEOID.values, "state": c.STUSPS.values, "key": c.NAMELSAD.map(_norm_county).values})


@cached("eia861_by_vintage")
def eia861(pairs, counties):
    """Per (county, requested vintage = storm year - 1): dominant utility (largest statewide bundled+delivery
    customer count among utilities EIA-861 lists for the county), its ownership type, SAIDI/SAIFI without major
    event days, its ISO/RTO (from the balancing authority that serves its customers), and the number of
    utilities serving the county. Uses the latest data year <= vintage."""
    names = _county_names()
    years = {}
    for y in range(min(pairs.year) - 2, max(pairs.year)):
        p = _eia_zip(y)
        if p is not None:
            years[y] = p
    out = []
    for v in sorted(set(pairs.year - 1)):
        y = max(k for k in years if k <= v)
        z = zipfile.ZipFile(years[y])
        terr = _eia_sheet(z, "Service_Territory", 0)
        terr = terr.rename(columns={"Utility Number": "utility_id", "State": "state", "County": "county_name"})
        terr["key"] = terr.county_name.map(_norm_county)
        terr = terr.merge(names[["fips", "state", "key"]], on=["state", "key"], how="inner")
        ud = _eia_sheet(z, "Utility_Data", 1).rename(columns={"Utility Number": "utility_id", "State": "state",
                                                               "Ownership Type": "ownership"})
        ud = ud.drop_duplicates("utility_id")                # one row per utility (home state)
        sales = _eia_sheet(z, "Sales_Ult_Cust", 2)
        cnt = [c for c in sales.columns if str(c).startswith("Count")][-1]          # total customers
        stype = next(c for c in sales.columns if "Service Type" in str(c))
        ba = next(c for c in sales.columns if str(c).replace("_", " ").upper() == "BA CODE")
        sales = sales[sales[stype].isin(["Bundled", "Delivery"])].assign(cust=lambda d: pd.to_numeric(d[cnt], errors="coerce"))
        cust = sales.groupby(["Utility Number", "State"]).cust.sum().rename_axis(["utility_id", "state"]).reset_index()
        bas = (sales.sort_values("cust", ascending=False).drop_duplicates(["Utility Number", "State"])
                    .rename(columns={"Utility Number": "utility_id", "State": "state", ba: "ba_code"}))
        cust = cust.merge(bas[["utility_id", "state", "ba_code"]], on=["utility_id", "state"], how="left")
        cust["rto"] = cust.ba_code.map(BA_RTO)
        rel = _reliability(z)
        t = (terr[["fips", "state", "utility_id"]].drop_duplicates()
             .merge(cust, on=["utility_id", "state"], how="left")
             .merge(ud[["utility_id", "Utility Name", "ownership"]], on="utility_id", how="left")
             .merge(rel, on=["utility_id", "state"], how="left"))
        n_util = t.groupby("fips").utility_id.nunique()
        dom = t.sort_values("cust", ascending=False).drop_duplicates("fips")
        dom = dom.assign(eia_vintage=v, eia_data_year=y, n_utilities=dom.fips.map(n_util))
        out.append(dom.rename(columns={"Utility Name": "dominant_utility", "cust": "dominant_utility_state_customers"}))
    df = pd.concat(out, ignore_index=True)
    own = {"Investor Owned": "investor-owned", "Cooperative": "cooperative", "Municipal": "municipal/public",
           "Political Subdivision": "municipal/public", "State": "municipal/public", "Federal": "municipal/public"}
    df["utility_ownership3"] = df.ownership.map(own)
    df["iso_rto"] = df.rto.fillna(pd.Series(np.where(df.state.isin(SOUTHEAST), "Non-RTO Southeast", "Non-RTO other"), index=df.index))
    full = pairs.assign(eia_vintage=pairs.year - 1)[["fips", "eia_vintage"]].drop_duplicates()
    df = full.merge(df.drop(columns=["state"]), on=["fips", "eia_vintage"], how="left")
    df["eia_missing"] = df.utility_id.isna()
    df["reliability_missing"] = df.saidi_noMED.isna()
    return df


RETAIL_TERR = ("https://services3.arcgis.com/OYP7N6mAJJCyH6hd/arcgis/rest/services/"
               "Electric_Retail_Service_Territories_HIFLD/FeatureServer/0/query")
CENPOP_BG = "https://www2.census.gov/geo/docs/reference/cenpop2020/blkgrp/CenPop2020_Mean_BG.txt"
OWNERSHIP3 = {"INVESTOR OWNED": "iou", "COOPERATIVE": "coop", "MUNICIPAL": "public", "POLITICAL SUBDIVISION": "public",
              "STATE": "public", "FEDERAL": "public", "MUNICIPAL MKTG AUTHORITY": "public",
              "Investor Owned": "iou", "Cooperative": "coop", "Municipal": "public", "Political Subdivision": "public",
              "State": "public", "Federal": "public", "Municipal Mktg Authority": "public"}


def retail_territories(bbox):
    """HIFLD / ORNL Electric Retail Service Territories (data year 2022) intersecting bbox (lon/lat),
    generalized to ~100 m, cached as one GeoPackage."""
    dest = RAW / "hifld" / "retail_service_territories.gpkg"
    if dest.exists():
        return gpd.read_file(dest)
    parts, off = [], 0
    while True:
        for i in range(6):
            try:
                r = requests.get(RETAIL_TERR, params={
                    "where": "1=1", "outFields": "ID,NAME,TYPE,STATE,YEAR,CUSTOMERS", "outSR": 4326, "f": "geojson",
                    "geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                    "spatialRel": "esriSpatialRelIntersects", "maxAllowableOffset": 0.001, "geometryPrecision": 5,
                    "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": 100}, headers=UA, timeout=300)
                r.raise_for_status()
                feats = r.json()["features"]
                break
            except (requests.RequestException, ValueError, KeyError):
                if i == 5:
                    raise
                time.sleep(15 * (i + 1))
        if not feats:
            break
        parts.append(gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326"))
        off += len(feats)
    g = pd.concat(parts, ignore_index=True)
    g["geometry"] = g.geometry.make_valid()
    dest.parent.mkdir(parents=True, exist_ok=True)
    g.to_file(dest)
    return g


@cached("utility_mix")
def utility_mix(counties, fips):
    """Share of each county's 2020 population served by investor-owned / cooperative / public (municipal,
    political subdivision, state, federal) utilities. Each 2020 Census block-group population center is
    assigned to every retail service territory containing it; where territories overlap (common for co-op
    and IOU footprints) its population is split equally among the distinct utilities. Ownership comes from
    the territory TYPE, else EIA-861 2022 Utility_Data by utility number. Population in no territory is
    reported as util_share_unassigned. One snapshot (territories 2022, population 2020) for all storms."""
    c = counties[counties["fips"].isin(fips)]
    terr = retail_territories(tuple(np.round(c.to_crs(4326).total_bounds + [-0.5, -0.5, 0.5, 0.5], 3)))
    z = zipfile.ZipFile(_eia_zip(2022))
    ud = _eia_sheet(z, "Utility_Data", 1).rename(columns={"Utility Number": "utility_id", "Ownership Type": "ownership"})
    eia_own = ud.drop_duplicates("utility_id").set_index("utility_id").ownership.map(OWNERSHIP3)
    terr["utility_id"] = pd.to_numeric(terr.ID, errors="coerce")
    terr["own3"] = terr.TYPE.map(OWNERSHIP3).fillna(terr.utility_id.map(eia_own))
    bg = pd.read_csv(get(CENPOP_BG, RAW / "census" / "CenPop2020_Mean_BG.txt"), dtype=str, encoding="utf-8-sig")
    bg["fips"] = bg.STATEFP + bg.COUNTYFP
    bg = bg[bg.fips.isin(fips)].assign(pop=lambda d: pd.to_numeric(d.POPULATION))
    pts = gpd.GeoDataFrame(bg[["fips", "pop"]], geometry=gpd.points_from_xy(
        pd.to_numeric(bg.LONGITUDE), pd.to_numeric(bg.LATITUDE)), crs="EPSG:4326").reset_index(names="bg")
    j = gpd.sjoin(pts, terr[["utility_id", "own3", "geometry"]], predicate="within").drop_duplicates(["bg", "utility_id"])
    j["w"] = j["pop"] / j.groupby("bg").utility_id.transform("size")
    j["own3"] = j.own3.fillna("unknown")
    by = j.pivot_table(index="fips", columns="own3", values="w", aggfunc="sum").reindex(columns=["iou", "coop", "public", "unknown"])
    tot = pts.groupby("fips")["pop"].sum()
    served = pts[pts.bg.isin(j.bg)].groupby("fips")["pop"].sum()
    out = pd.DataFrame({"fips": sorted(fips)}).set_index("fips")
    out["pop2020_bg"] = tot
    for k in ["iou", "coop", "public", "unknown"]:
        out[f"util_share_{k}"] = (by[k].reindex(out.index).fillna(0) / tot).where(tot > 0)
    out["util_share_unassigned"] = 1 - served.reindex(out.index).fillna(0) / tot
    out["n_territories"] = j.groupby("fips").utility_id.nunique().reindex(out.index).fillna(0).astype(int)
    out["utility_mix_missing"] = out.pop2020_bg.isna() | (out.util_share_unassigned > 0.5)   # gaps in the source polygons
    share_cols = [f"util_share_{k}" for k in ["iou", "coop", "public", "unknown"]]
    out[share_cols] = out[share_cols].mask(out.utility_mix_missing, axis=0)
    shares = out[share_cols[:3]].fillna(-1)                 # -1 only to let idxmax run; masked just below
    out["util_majority_type"] = shares.idxmax(axis=1).str.replace("util_share_", "").where(~out.utility_mix_missing)
    return out.reset_index()


# ---------------------------------------------------------------- B10: roads (TIGER 2015)

TIGER_ROADS = "https://www2.census.gov/geo/tiger/TIGER2015/ROADS/tl_2015_{fips}_roads.zip"


@cached("roads_tiger2015")
def roads(fips):
    """Road length per county (km) from TIGER/Line 2015 all-roads files: total, primary+secondary
    (MTFCC S1100/S1200) and local (S1400). One vintage (2015) precedes every modeling storm."""
    import pyogrio

    def one(f):
        p = get(TIGER_ROADS.format(fips=f), RAW / "tiger_roads_2015" / f"tl_2015_{f}_roads.zip")
        if p is None:
            return {"fips": f}
        g = pyogrio.read_dataframe(f"zip://{p}", columns=["MTFCC"]).to_crs(CRS_M)
        km = g.length / 1000
        return {"fips": f, "road_km": km.sum(), "road_km_primary_secondary": km[g.MTFCC.isin(["S1100", "S1200"])].sum(),
                "road_km_local": km[g.MTFCC.eq("S1400")].sum()}
    with ThreadPoolExecutor(2) as ex:                     # census.gov rate-limits parallel downloads
        df = pd.DataFrame(list(ex.map(one, sorted(fips))))
    df["roads_missing"] = df.road_km.isna()
    return df


# ---------------------------------------------------------------- B8: population by year (Census PEP)

POPEST = "https://www2.census.gov/programs-surveys/popest/datasets/{span}/counties/totals/{f}"


@cached("population_by_vintage")
def population(pairs, counties):
    """Census Population Estimates, July 1 of the requested vintage (storm year - 1): population and density
    (per km2 of land). 2010-2020 from co-est2020, 2021+ from co-est2025. Connecticut's legacy counties stop at
    2020 (later releases use planning regions), so they carry the 2020 value; pop_year_used records this."""
    def load(span, f):
        d = pd.read_csv(get(POPEST.format(span=span, f=f), RAW / "census" / f), encoding="latin-1",
                        dtype={"STATE": str, "COUNTY": str})
        d = d[d.SUMLEV == 50].assign(fips=lambda x: x.STATE + x.COUNTY).set_index("fips")
        return d.filter(regex=r"^POPESTIMATE\d{4}$").rename(columns=lambda c: int(c[-4:]))
    old, new = load("2010-2020", "co-est2020-alldata.csv"), load("2020-2025", "co-est2025-alldata.csv")
    pop = pd.concat([old.drop(columns=[2020], errors="ignore"), new], axis=1)
    pop = pop.combine_first(old[[2020]])
    area = counties.set_index("fips").ALAND / 1e6
    rows = []
    for v in sorted(set(pairs.year - 1)):
        for f in sorted(set(pairs.fips)):
            yrs = [y for y in pop.columns if y <= v and f in pop.index and pd.notna(pop.at[f, y])]
            y = max(yrs) if yrs else np.nan
            p = pop.at[f, y] if yrs else np.nan
            rows.append({"fips": f, "pop_vintage": v, "pop_year_used": y, "population": p,
                         "pop_density_per_km2": p / area.get(f, np.nan)})
    df = pd.DataFrame(rows)
    df["pop_missing"] = df.population.isna()
    return df


# ---------------------------------------------------------------- D16 + assembly

LEAF_ON_MONTHS = range(5, 11)       # May-October: deciduous canopy in leaf across the study states
SNAPSHOT_LEAD_H, SNAPSHOT_TOL_H = 48, 12
FC_SNAPSHOT_COLS = ["fc_dist_km", "fc_vmax_kt_near", "fc_hrs_to_34kt", "fc_wind_peak_kt", "fc_gust_peak_kt",
                    "fc_hrs_ge34kt", "fc_hrs_ge50kt", "fc_hrs_ge64kt", "wsp34_mean_pct", "wsp50_mean_pct",
                    "wsp64_mean_pct", "qpf72_mean_mm", "psurge3_mean_pct", "psurge6_mean_pct"]


def assemble_forecast(fc, wsp, qpf, ps, wind_bt_df, timing=None, arrival=None):
    """(storm_id, fips, advisory_time) table: forecast features + their best-track (_bt) counterparts.
    With timing / arrival: lead to the US mainland landfall and hours from the advisory to the county's
    reference time (Holland best-track 34-kt arrival, else closest approach) - both hindcast metadata."""
    k = ["storm_id", "fips", "synoptic_time"]
    out = (fc.merge(wsp, on=k, how="left").merge(qpf, on=k, how="left").merge(ps, on=k, how="left")
             .merge(wind_bt_df, on=["storm_id", "fips"], how="left"))
    out["fc_signed_dist_km"] = out.fc_side * out.fc_dist_km
    if timing is not None:
        ml = out.storm_id.map(timing.set_index("storm_id").us_mainland_landfall)
        out["lead_to_mainland_h"] = (ml - out.advisory_time) / pd.Timedelta(hours=1)
    if arrival is not None:
        a = arrival[["storm_id", "fips", "ref_time", "ref_time_kind"]].rename(columns={"ref_time": "ref_time_bt"})
        out = out.merge(a, on=["storm_id", "fips"], how="left")
        out["hrs_to_ref_bt"] = (out.ref_time_bt - out.advisory_time) / pd.Timedelta(hours=1)
        out = out.drop(columns="ref_time_bt")
    return out.drop(columns=["t34_arrival_bt"]).sort_values(["storm_id", "advisory_time", "fips"]).reset_index(drop=True)


def forecast_snapshot(fcast, lead_h=SNAPSHOT_LEAD_H, tol_h=SNAPSHOT_TOL_H):
    """Per storm, the advisory whose lead time is closest to lead_h (within +-tol_h); columns prefixed fc48_."""
    adv = fcast[["storm_id", "advisory_time", "lead_time_h"]].drop_duplicates()
    adv = adv[(adv.lead_time_h - lead_h).abs() <= tol_h]
    adv = adv.loc[(adv.lead_time_h - lead_h).abs().groupby(adv.storm_id).idxmin()]
    snap = fcast.merge(adv[["storm_id", "advisory_time"]], on=["storm_id", "advisory_time"])
    snap = snap[["storm_id", "fips", "advisory_time", "lead_time_h", *FC_SNAPSHOT_COLS]]
    return snap.rename(columns={c: "fc48_" + c.removeprefix("fc_") for c in snap.columns if c not in ("storm_id", "fips")})


def assemble_pairs(base, counties, wind_bt_df, obs, land, terrain, pop, acs_df, svi_df, grid, roads_df, eia,
                   coastal, snapshot, timing=None, arrival=None, umix=None):
    """(storm_id, fips) table: label + best-track hazard + observed hazard + static features (vintage =
    storm year - 1) + time + the ~48-h forecast snapshot, optionally with landfall timing, the Holland
    best-track arrival / reference time and the population-weighted utility ownership mix."""
    d = base.copy()
    d["vintage"] = d.year - 1
    d["signed_dist_km_bt"] = d.side_bt * d.dist_km_bt
    for r in ("r34", "r50", "r64"):
        d[f"in_{r}_bt"] = d.dist_km_bt <= d[f"{r}_max_near_bt"]
    d = d.merge(wind_bt_df, on=["storm_id", "fips"], how="left")
    obs = obs.rename(columns={"imerg_rain_mm_mean": "rain_obs_mm_mean", "imerg_rain_mm_max": "rain_obs_mm_max"})
    d = d.merge(obs.drop(columns=["sm_ref_time"]), on=["storm_id", "fips"], how="left")
    d = d.merge(land.rename(columns={"vintage": "vintage"}), on=["fips", "vintage"], how="left")
    d = d.merge(terrain, on="fips", how="left")
    d = d.merge(pop.rename(columns={"pop_vintage": "vintage"}), on=["fips", "vintage"], how="left")
    d = d.merge(acs_df.drop(columns=["pop_density_per_km2", "acs_pop"]).rename(columns={"acs_vintage": "vintage"}),
                on=["fips", "vintage"], how="left")
    d = d.merge(svi_df.rename(columns={"svi_vintage": "vintage"}), on=["fips", "vintage"], how="left")
    d = d.merge(grid, on="fips", how="left")
    d = d.merge(roads_df, on="fips", how="left")
    d["road_km_per_km2"] = d.road_km / (d.ALAND / 1e6)
    d = d.merge(eia.rename(columns={"eia_vintage": "vintage"}), on=["fips", "vintage"], how="left")
    d["coastal"] = d.fips.isin(coastal)
    d["landfall_month"] = d.landfall_time.dt.month
    d["leaf_on"] = d.landfall_month.isin(LEAF_ON_MONTHS)
    d = d.merge(snapshot, on=["storm_id", "fips"], how="left")
    d["fc48_missing"] = d.fc48_advisory_time.isna()
    if timing is not None:
        d = d.merge(timing.drop(columns=["first_us_landfall"]), on="storm_id", how="left")
    if arrival is not None:
        d = d.merge(arrival.rename(columns={"ref_time": "ref_time_bt"}), on=["storm_id", "fips"], how="left")
    if umix is not None:
        d = d.merge(umix.drop(columns=["pop2020_bg"]), on="fips", how="left")
    return d
