"""Shared data pipeline for the STAT 4243 hurricane power-outage project.

Builds US-landfalling storms (HURDAT2), county x storm pairs with track-based hazard
features, and cleaned EAGLE-I peak-outage labels. Used by data_sufficiency.ipynb; the
cleaning rules match milestone1.ipynb (blank rows dropped, doubled readings replaced,
Census-population fallback for implausible MCC customer totals).
"""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.compute as pc
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
RAW, PROC = ROOT / "data/raw", ROOT / "data/processed"
CRS_M = "EPSG:5070"                 # CONUS Albers equal-area, metres
NM_TO_KM = 1.852
WIN_BEFORE, WIN_AFTER = pd.Timedelta(days=1), pd.Timedelta(days=7)
NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
FIGSHARE = "https://ndownloader.figshare.com/files/"


def download(url, dest):
    """Download url to dest unless it is already cached."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


# ---------------------------------------------------------------- HURDAT2

def latest_hurdat2():
    """Download the newest Atlantic HURDAT2 revision listed by NHC."""
    index = "https://www.nhc.noaa.gov/data/hurdat/"

    def key(fname):
        m = re.match(r"hurdat2-1851-(\d{4})-(\d{6,8})\.txt$", fname)
        if not m:
            return None
        fmt = "%m%d%y" if len(m.group(2)) == 6 else "%m%d%Y"
        try:
            return (int(m.group(1)), pd.to_datetime(m.group(2), format=fmt))
        except ValueError:
            return None

    html = requests.get(index, timeout=60).text
    names = {a["href"].split("/")[-1] for a in BeautifulSoup(html, "html.parser").find_all("a", href=True)}
    ranked = {f: key(f) for f in names if key(f)}
    latest = max(ranked, key=ranked.get)
    return download(index + latest, RAW / "hurdat2" / latest)


RADII = [f"r{kt}_{q}" for kt in (34, 50, 64) for q in ("ne", "se", "sw", "nw")]


def parse_hurdat2(path):
    """One row per track fix, including 34/50/64-kt wind radii (nm). Malformed lines are skipped."""
    rows, n_bad = [], 0
    storm_id = name = None
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if re.fullmatch(r"AL\d{6}", parts[0]):
            storm_id, name = parts[0], parts[1]
            continue
        try:
            date, hhmm, rec, status, lat, lon, vmax, pmin = parts[:8]
            radii = [float(x) for x in parts[8:20]] if len(parts) >= 20 else [np.nan] * 12
            rows.append([storm_id, name, datetime.strptime(date + hhmm.zfill(4), "%Y%m%d%H%M"),
                         rec, status,
                         float(lat[:-1]) * (1 if lat[-1] == "N" else -1),
                         float(lon[:-1]) * (-1 if lon[-1] == "W" else 1),
                         float(vmax), float(pmin), *radii])
        except (ValueError, IndexError):
            n_bad += 1
    df = pd.DataFrame(rows, columns=["storm_id", "name", "time", "record_id", "status",
                                     "lat", "lon", "vmax_kt", "pmin_mb", *RADII])
    df = df[df.storm_id.notna()]
    df["vmax_kt"] = df.vmax_kt.where(df.vmax_kt >= 0)
    df["pmin_mb"] = df.pmin_mb.where(df.pmin_mb > 0)
    df[RADII] = df[RADII].where(df[RADII] >= 0)
    return df, n_bad


# ---------------------------------------------------------------- Counties

def load_counties():
    """Lower-48 counties from the 2022 Census cartographic file, with Connecticut's 2022
    planning regions replaced by the 2021 (legacy) counties that EAGLE-I and MCC use."""
    base = "https://www2.census.gov/geo/tiger/GENZ{y}/shp/cb_{y}_us_county_500k.zip"
    c22 = gpd.read_file(download(base.format(y=2022), RAW / "census/cb_2022_us_county_500k.zip"))
    c21 = gpd.read_file(download(base.format(y=2021), RAW / "census/cb_2021_us_county_500k.zip"))
    c21 = c21[c21.STATEFP == "09"].assign(STUSPS="CT", STATE_NAME="Connecticut")
    c = pd.concat([c22[c22.STATEFP != "09"], c21], ignore_index=True)
    c = c[~c.STATEFP.isin(NON_CONUS)].to_crs(CRS_M)
    c = c[["GEOID", "NAME", "STUSPS", "ALAND", "geometry"]].rename(
        columns={"GEOID": "fips", "NAME": "county", "STUSPS": "state"}).reset_index(drop=True)
    cen = c.geometry.centroid
    c["cx"], c["cy"] = cen.x.values, cen.y.values
    return gpd.GeoDataFrame(c, geometry="geometry", crs=CRS_M)


# ---------------------------------------------------------------- Storms

def track_fixes(hurdat):
    g = gpd.GeoDataFrame(hurdat, geometry=gpd.points_from_xy(hurdat.lon, hurdat.lat), crs="EPSG:4326")
    g = g.to_crs(CRS_M)
    g["x"], g["y"] = g.geometry.x.values, g.geometry.y.values
    return g


def select_storms(fixes, counties, years, min_kt=34, max_dist_m=25_000):
    """Storms with a HURDAT2 'L' record at TS/HU status, >= min_kt, within 25 km of a lower-48 county.
    The reference time is the first such US landfall."""
    lf = fixes[(fixes.record_id == "L") & fixes.time.dt.year.isin(list(years))
               & fixes.status.isin(["TS", "HU"]) & (fixes.vmax_kt >= min_kt)]
    lf = gpd.sjoin_nearest(lf, counties[["fips", "state", "geometry"]], how="left", distance_col="d_us")
    lf = lf[lf.d_us <= max_dist_m].sort_values("time")
    storms = (lf.groupby("storm_id")
                .agg(name=("name", "first"), landfall_time=("time", "first"),
                     landfall_state=("state", "first"), landfall_vmax_kt=("vmax_kt", "first"),
                     landfall_pmin_mb=("pmin_mb", "first"), landfall_x=("x", "first"),
                     landfall_y=("y", "first"))
                .sort_values("landfall_time"))
    storms["name"] = storms.name.str.title()
    storms["year"] = storms.landfall_time.dt.year
    storms["win_start"] = storms.landfall_time - WIN_BEFORE
    storms["win_end"] = storms.landfall_time + WIN_AFTER
    storms["lifetime_vmax_kt"] = fixes.groupby("storm_id").vmax_kt.max().reindex(storms.index)
    return storms


def _nearest_on_track(P, F, A, T, keep):
    """For points P (n,2), find the nearest location on the polyline through track fixes F (m,2)
    restricted to fixes where keep is True (segments only join consecutive kept fixes).
    Returns distance, signed cross-track side (+1 right of motion), interpolated attributes A (m,k),
    and forward speed (km/h) of the nearest segment."""
    idx = np.flatnonzero(keep)
    segs = [(i, i + 1) for i in idx if i + 1 < len(keep) and keep[i + 1]]
    in_seg = {i for s in segs for i in s}
    segs += [(i, i) for i in idx if i not in in_seg]          # isolated kept fixes -> points
    a, b = F[[s[0] for s in segs]], F[[s[1] for s in segs]]
    ab = b - a
    L2 = (ab ** 2).sum(1)
    rel = P[:, None, :] - a[None, :, :]
    t = np.where(L2 > 0, np.clip((rel * ab[None]).sum(2) / np.where(L2 > 0, L2, 1), 0, 1), 0.0)
    proj = a[None] + t[..., None] * ab[None]
    d = np.sqrt(((P[:, None, :] - proj) ** 2).sum(2))
    j = d.argmin(1)
    rows = np.arange(len(P))
    tj = t[rows, j]
    i0, i1 = np.array([s[0] for s in segs])[j], np.array([s[1] for s in segs])[j]
    A0, A1 = A[i0], A[i1]
    A0 = np.where(np.isnan(A0), A1, A0)
    A1 = np.where(np.isnan(A1), A0, A1)
    attrs = A0 + tj[:, None] * (A1 - A0)
    cross = ab[j, 0] * rel[rows, j, 1] - ab[j, 1] * rel[rows, j, 0]
    side = np.where(cross < 0, 1.0, -1.0)                     # cross < 0: point right of motion
    dt_h = (T[i1] - T[i0]) / np.timedelta64(1, "h")
    speed = np.where(dt_h > 0, np.sqrt(L2[j]) / 1000 / np.where(dt_h > 0, dt_h, 1), np.nan)
    tnear = T[i0] + (tj * (T[i1] - T[i0]).astype("timedelta64[s]").astype(float)).astype("timedelta64[s]")
    return d[rows, j], side, attrs, speed, tnear


def build_pairs(storms, fixes, counties, buffer_km=300, min_kt=34):
    """County x storm pairs: county centroid within buffer_km of the storm's track inside the label
    window. min_kt=None keeps every fix in the window (the Milestone-1 rule); min_kt=34 trims the
    track to fixes at tropical-storm strength so weak remnants no longer pull in far-inland counties.
    Adds hazard features at the nearest track location."""
    P = counties[["cx", "cy"]].to_numpy()
    attr_cols = ["vmax_kt", "pmin_mb", "r34_max", "r50_max", "r64_max"]
    out = []
    for sid, s in storms.iterrows():
        tr = fixes[(fixes.storm_id == sid) & fixes.time.between(s.win_start, s.win_end)].sort_values("time")
        tr = tr.assign(r34_max=tr[RADII[0:4]].max(1), r50_max=tr[RADII[4:8]].max(1), r64_max=tr[RADII[8:12]].max(1))
        keep = np.ones(len(tr), bool) if min_kt is None else (tr.vmax_kt >= min_kt).to_numpy()
        if not keep.any():
            continue
        d, side, A, speed, tnear = _nearest_on_track(
            P, tr[["x", "y"]].to_numpy(), tr[attr_cols].to_numpy(float), tr.time.to_numpy(), keep)
        sel = d / 1000 <= buffer_km
        df = pd.DataFrame({"storm_id": sid, "fips": counties.fips.values[sel], "dist_km": d[sel] / 1000,
                           "side": side[sel], "speed_kmh": speed[sel], "time_near": tnear[sel]})
        for k, c in enumerate(attr_cols):
            df[c + "_near"] = A[sel, k]
        for c in ("r34_max", "r50_max", "r64_max"):           # nm -> km
            df[c + "_near"] *= NM_TO_KM
        df["track_vmax_kt"] = tr.vmax_kt[keep].max()
        df["dist_landfall_km"] = np.hypot(P[sel, 0] - s.landfall_x, P[sel, 1] - s.landfall_y) / 1000
        out.append(df)
    pairs = pd.concat(out, ignore_index=True)
    pairs = pairs.merge(storms[["name", "year", "landfall_time", "win_start", "win_end", "landfall_vmax_kt",
                                "landfall_pmin_mb", "lifetime_vmax_kt"]], left_on="storm_id", right_index=True)
    return pairs.merge(counties[["fips", "county", "state", "ALAND"]], on="fips")


# ---------------------------------------------------------------- EAGLE-I

def eaglei_files(dirs=(RAW / "eaglei", RAW / "eaglei_figshare")):
    """year -> csv path; later directories override earlier ones (figshare release beats the local zip)."""
    files = {}
    for d in dirs:
        for p in sorted(Path(d).glob("eaglei_outages_*.csv")):
            files[int(re.search(r"(\d{4})", p.stem).group(1))] = p
    return files


def scan_eaglei(year, path, fips, windows, cache_dir=PROC / "eaglei_cache"):
    """Stream one yearly EAGLE-I CSV, keeping rows for `fips` inside any (start, end) window.
    Also returns per-file statistics (rows, distinct FIPS, time range). Cached by content key."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = Path(path)
    key = hashlib.md5(json.dumps([path.name, path.stat().st_size, sorted(fips),
                                  sorted(str(w) for w in windows)]).encode()).hexdigest()[:12]
    f_rows, f_meta = cache_dir / f"{year}_{key}.parquet", cache_dir / f"{year}_{key}.json"
    if f_rows.exists() and f_meta.exists():
        return pd.read_parquet(f_rows), json.loads(f_meta.read_text())

    header = path.open().readline().strip().split(",")
    out_col = next(c for c in ("sum", "customers_out") if c in header)
    reader = pacsv.open_csv(path, read_options=pacsv.ReadOptions(block_size=64 << 20),
                            convert_options=pacsv.ConvertOptions(
                                include_columns=["fips_code", out_col, "run_start_time"],
                                column_types={"fips_code": pa.string(), out_col: pa.float64(),
                                              "run_start_time": pa.timestamp("s")}))
    wins = [(pa.scalar(pd.Timestamp(a).to_pydatetime(), pa.timestamp("s")),
             pa.scalar(pd.Timestamp(b).to_pydatetime(), pa.timestamp("s"))) for a, b in windows]
    fips_arr = pa.array(sorted(fips), pa.string())
    kept, seen, n, tmin, tmax = [], set(), 0, None, None
    for batch in reader:
        n += batch.num_rows
        f = pc.utf8_lpad(batch["fips_code"], 5, "0")
        seen.update(pc.unique(f).to_pylist())
        t = batch["run_start_time"]
        mm = pc.min_max(t).as_py()
        tmin = mm["min"] if tmin is None else min(tmin, mm["min"])
        tmax = mm["max"] if tmax is None else max(tmax, mm["max"])
        if not wins:
            continue
        in_t = None
        for a, b in wins:
            m = pc.and_(pc.greater_equal(t, a), pc.less_equal(t, b))
            in_t = m if in_t is None else pc.or_(in_t, m)
        mask = pc.and_(pc.is_in(f, value_set=fips_arr), in_t)
        if pc.any(mask).as_py():
            kept.append(pa.table({"fips": f, "customers_out": batch[out_col], "time": t}).filter(mask))
    rows = (pa.concat_tables(kept).to_pandas() if kept
            else pd.DataFrame({"fips": pd.Series(dtype=str), "customers_out": pd.Series(dtype=float),
                               "time": pd.Series(dtype="datetime64[s]")}))
    meta = {"year": year, "file": str(path.relative_to(ROOT)), "rows": n, "n_fips": len(seen),
            "first_time": str(tmin), "last_time": str(tmax), "fips_seen": sorted(seen)}
    rows.to_parquet(f_rows, index=False)
    f_meta.write_text(json.dumps(meta))
    return rows, meta


def load_denominators():
    """County customer totals: MCC where plausible (0.2-2.0 customers per resident), otherwise
    Census population x the median MCC-per-resident ratio. Legacy CT counties use 2020 population."""
    mcc = pd.read_csv(download(FIGSHARE + "42547708", RAW / "eaglei/MCC.csv"), encoding="utf-8-sig")
    mcc = pd.DataFrame({"fips": mcc.County_FIPS.astype(str).str.zfill(5), "customers_mcc": mcc.Customers})
    url = "https://www2.census.gov/programs-surveys/popest/datasets/{}/counties/totals/{}"
    p23 = pd.read_csv(download(url.format("2020-2023", "co-est2023-alldata.csv"), RAW / "census/co-est2023-alldata.csv"),
                      encoding="latin-1", dtype={"STATE": str, "COUNTY": str})
    p20 = pd.read_csv(download(url.format("2010-2020", "co-est2020-alldata.csv"), RAW / "census/co-est2020-alldata.csv"),
                      encoding="latin-1", dtype={"STATE": str, "COUNTY": str})
    p23 = p23[p23.SUMLEV == 50].assign(fips=lambda d: d.STATE + d.COUNTY, pop=lambda d: d.POPESTIMATE2022)
    p20 = p20[p20.SUMLEV == 50].assign(fips=lambda d: d.STATE + d.COUNTY, pop=lambda d: d.POPESTIMATE2020)
    pop = pd.concat([p23[["fips", "pop"]], p20.loc[~p20.fips.isin(p23.fips), ["fips", "pop"]]])
    den = pop.merge(mcc, on="fips", how="outer")
    den["mcc_per_person"] = den.customers_mcc / den["pop"]
    ratio = den.mcc_per_person.median()
    ok = den.mcc_per_person.between(0.2, 2.0)
    den["customers"] = np.where(ok, den.customers_mcc, den["pop"] * ratio)
    den["customers_source"] = np.where(ok, "MCC", np.where(den.customers_mcc.isna(), "pop_fallback_missing_mcc",
                                                           "pop_fallback_implausible_mcc"))
    return den, ratio


def build_labels(pairs, eaglei, fips_seen, file_range, denom):
    """Peak customers out per pair in [landfall-1d, landfall+7d] with the Milestone-1 cleaning rules.

    fips_seen: {year: set of FIPS present anywhere in that year's file};
    file_range: {year: (first timestamp, last timestamp)} of each EAGLE-I file.
    label_status: observed | likely_zero (no rows, county reported elsewhere that year) |
                  likely_uncovered (county absent from the whole year) |
                  no_data (no EAGLE-I file for that year, or the file starts after the window ends).
    window_truncated: the file starts or ends inside the window, so the peak may be missed.
    """
    e = eaglei.dropna(subset=["customers_out"]).copy()
    e["year"] = e.time.dt.year
    win = (e.merge(pairs[["storm_id", "fips", "year", "win_start", "win_end"]], on=["fips", "year"])
             .query("win_start <= time <= win_end")
             .sort_values(["storm_id", "fips", "time"]).reset_index(drop=True))
    # Doubled readings: a snapshot 1.9-2.1x BOTH neighbours is replaced by the larger neighbour.
    g = win.groupby(["storm_id", "fips"]).customers_out
    prev, nxt = g.shift(1), g.shift(-1)
    nbr = np.fmax(prev, nxt)
    doubled = prev.notna() & nxt.notna() & (win.customers_out / nbr).between(1.9, 2.1)
    win["clean"] = win.customers_out.where(~doubled, nbr)
    g = win.groupby(["storm_id", "fips"])
    agg = g.agg(peak_customers_out=("clean", "max"), peak_customers_out_raw=("customers_out", "max"),
                n_eaglei_rows=("clean", "size"))
    agg["peak_time"] = win.loc[g.clean.idxmax(), "time"].values

    lab = (pairs.merge(agg.reset_index(), on=["storm_id", "fips"], how="left")
                .merge(denom[["fips", "customers", "customers_source", "pop"]], on="fips", how="left"))
    lab["n_eaglei_rows"] = lab.n_eaglei_rows.fillna(0).astype(int)
    lab["peak_frac"] = lab.peak_customers_out / lab.customers
    f0 = pd.to_datetime(lab.year.map(lambda y: file_range[y][0] if y in file_range else None))
    f1 = pd.to_datetime(lab.year.map(lambda y: file_range[y][1] if y in file_range else None))
    no_data = f0.isna() | (f0 > lab.win_end)
    seen = np.array([f in fips_seen.get(y, ()) for y, f in zip(lab.year, lab.fips)])
    lab["label_status"] = np.select([no_data, lab.n_eaglei_rows > 0, seen],
                                    ["no_data", "observed", "likely_zero"], "likely_uncovered")
    lab.loc[lab.label_status == "likely_zero", "peak_frac"] = 0.0
    lab["window_truncated"] = ~no_data & ((f1 < lab.win_end) | (f0 > lab.win_start))
    lab.attrs["n_doubled_fixed"] = int(doubled.sum())
    lab.attrs["n_blank_dropped"] = int(eaglei.customers_out.isna().sum())
    return lab
