"""Extra county and county-storm features from free public sources.

County features (one row per county, data/processed/cnn/extra_county.parquet):
    EIA-861 (2020)   utilities serving the county (Service Territory), their ownership type and
                     size, and their reliability record (SAIDI / SAIFI without major events):
                     n_utilities, frac_coop, frac_public, iou_present, log_max_utility_customers,
                     saidi_nomed, saifi_nomed (customer-weighted means over the county's utilities)
    CDC SVI (2020)   social vulnerability and housing: svi_overall, pct_mobile_homes, pct_poverty150,
                     pct_age65, pct_no_vehicle, log_housing_density
    HIFLD            transmission lines clipped to the county: tx_km_per_100km2, tx_hv_km_per_100km2
                     (>= 230 kV)
    Census coastline distance from the county centroid to the coast: coast_km
    Copernicus DEM   elevation at 25 random points in the county (90 m DEM): elev_mean_m, elev_min_m,
                     frac_below_10m

County-storm features (data/processed/cnn/extra_storm_county.parquet):
    NHC wind-speed probabilities from the advisory issued about 36 hours before landfall: the
        forecast chance of >= 34 / 50 / 64 kt winds at the county centroid within 120 hours
        (nhc_p34, nhc_p50, nhc_p64). Unlike HRRR, this is information a forecaster had in advance.
    HRRR moisture availability (MSTAV, 0-100%) 24 hours before landfall, averaged over the county:
        soil_moisture. Wet ground lets trees uproot more easily.

    .venv/bin/python cnn/extra_data.py
"""
import io
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import shapely
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op

CNN = op.PROC / "cnn"
RAW = op.RAW
EIA_ZIP = "https://www.eia.gov/electricity/data/eia861/archive/zip/f8612020.zip"
SVI_CSV = "https://svi.cdc.gov/Documents/Data/2020/csv/states_counties/SVI_2020_US_county.csv"
COAST_ZIP = "https://www2.census.gov/geo/tiger/TIGER2022/COASTLINE/tl_2022_us_coastline.zip"
HIFLD_TX = ("https://services1.arcgis.com/Hp6G80Pky0om7QvQ/arcgis/rest/services/"
            "Electric_Power_Transmission_Lines/FeatureServer/0/query")
DEM_URL = ("https://copernicus-dem-90m.s3.amazonaws.com/Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
           "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")
WSP_URL = "https://www.nhc.noaa.gov/gis/forecast/archive/{t}_wsp_120hrtenthDeg.zip"


def norm_name(s):
    s = str(s).lower().replace("saint ", "st ").replace("st. ", "st ").replace("ste. ", "ste ")
    s = re.sub(r"\b(county|parish|city and borough|borough|census area|municipality)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


# ------------------------------------------------------------------ county features

def eia_features(counties):
    z = op.download(EIA_ZIP, RAW / "eia/f8612020.zip")
    with zipfile.ZipFile(z) as zf:
        st = pd.read_excel(io.BytesIO(zf.read("Service_Territory_2020.xlsx")))
        ud = pd.read_excel(io.BytesIO(zf.read("Utility_Data_2020.xlsx")), header=1)
        sales = pd.read_excel(io.BytesIO(zf.read("Sales_Ult_Cust_2020.xlsx")), header=2)
        rel = pd.read_excel(io.BytesIO(zf.read("Reliability_2020.xlsx")), header=1)
    own = ud.groupby("Utility Number")["Ownership Type"].first()
    cust = sales.groupby(["Utility Number", "State"])["Count.4"].sum(min_count=1).rename("customers")
    for c in ("SAIDI Without MED", "SAIFI Without MED"):
        rel[c] = pd.to_numeric(rel[c], errors="coerce")
    rel = rel.groupby(["Utility Number", "State"])[["SAIDI Without MED", "SAIFI Without MED"]].mean()

    st = st.assign(key=st.State + "|" + st.County.map(norm_name))
    st["ownership"] = st["Utility Number"].map(own)
    st = st.join(cust, on=["Utility Number", "State"]).join(rel, on=["Utility Number", "State"])
    c = counties.assign(key=counties.state + "|" + counties.county.map(norm_name))
    m = c[["fips", "key"]].merge(st, on="key")
    print(f"EIA-861: matched {m.fips.nunique()} of {len(c)} counties by name")

    def agg(g):
        w = g.customers.fillna(g.customers.median() if g.customers.notna().any() else 1).clip(lower=1)
        ok = g["SAIDI Without MED"].notna()
        return pd.Series({
            "n_utilities": g["Utility Number"].nunique(),
            "frac_coop": (g.ownership == "Cooperative").mean(),
            "frac_public": g.ownership.isin(["Municipal", "Political Subdivision", "State", "Federal",
                                             "Municipal Marketing Authority"]).mean(),
            "iou_present": float((g.ownership == "Investor Owned").any()),
            "log_max_utility_customers": np.log10(w.max()),
            "saidi_nomed": np.average(g.loc[ok, "SAIDI Without MED"], weights=w[ok]) if ok.any() else np.nan,
            "saifi_nomed": np.average(g.loc[ok, "SAIFI Without MED"], weights=w[ok]) if ok.any() else np.nan})
    return m.groupby("fips").apply(agg, include_groups=False)


def svi_features():
    s = pd.read_csv(op.download(SVI_CSV, RAW / "svi/SVI_2020_US_county.csv"), dtype={"FIPS": str})
    s["fips"] = s.FIPS.str.zfill(5)
    s = s.replace(-999, np.nan)
    return pd.DataFrame({"fips": s.fips, "svi_overall": s.RPL_THEMES, "pct_mobile_homes": s.EP_MOBILE,
                         "pct_poverty150": s.EP_POV150, "pct_age65": s.EP_AGE65, "pct_no_vehicle": s.EP_NOVEH,
                         "log_housing_density": np.log10(s.E_HU / s.AREA_SQMI + 1)}).set_index("fips")


def hifld_lines(bounds4326):
    path = RAW / "hifld/transmission_lines.parquet"
    if path.exists():
        return gpd.read_parquet(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = bounds4326
    parts, offset = [], 0
    while True:
        r = requests.get(HIFLD_TX, params={
            "where": "1=1", "outFields": "VOLTAGE", "geometry": f"{x0},{y0},{x1},{y1}",
            "geometryType": "esriGeometryEnvelope", "inSR": 4326, "outSR": 4326, "spatialRel": "esriSpatialRelIntersects",
            "f": "geojson", "resultOffset": offset, "resultRecordCount": 2000}, timeout=120)
        r.raise_for_status()
        g = gpd.read_file(io.StringIO(r.text))
        if len(g) == 0:
            break
        parts.append(g)
        offset += len(g)
        if offset % 20000 < 2000:
            print(f"  HIFLD: {offset} lines", flush=True)
    lines = pd.concat(parts, ignore_index=True).set_crs(4326, allow_override=True)
    lines.to_parquet(path)
    return lines


def transmission_features(counties):
    lines = hifld_lines(counties.to_crs(4326).total_bounds).to_crs(op.CRS_M)
    lines["VOLTAGE"] = pd.to_numeric(lines.VOLTAGE, errors="coerce")
    inter = gpd.overlay(lines[["VOLTAGE", "geometry"]], counties[["fips", "geometry"]], how="intersection",
                        keep_geom_type=True)
    inter["km"] = inter.length / 1000
    area = counties.set_index("fips").geometry.area / 1e8                    # 100 km^2
    tot = inter.groupby("fips").km.sum()
    hv = inter[inter.VOLTAGE >= 230].groupby("fips").km.sum()
    print(f"HIFLD: {len(lines):,} lines, {tot.size} counties with lines")
    return pd.DataFrame({"tx_km_per_100km2": (tot / area).fillna(0),
                         "tx_hv_km_per_100km2": (hv / area).fillna(0)}).loc[counties.fips]


def coast_features(counties):
    coast = gpd.read_file(op.download(COAST_ZIP, RAW / "census/tl_2022_us_coastline.zip")).to_crs(op.CRS_M)
    tree = shapely.STRtree(coast.geometry.values)
    cen = shapely.points(counties["cx"].to_numpy(), counties["cy"].to_numpy())
    _, dist = tree.query_nearest(cen, return_distance=True, all_matches=False)
    return pd.Series(dist / 1000, index=counties.fips.values, name="coast_km")


def dem_features(counties, n=25):
    from s2_tiles import sample_centres
    pts = []
    for f, g in zip(counties.fips, counties.geometry):
        p = sample_centres(g, n, seed=int(f) + 7)
        lon, lat = Transformer.from_crs(op.CRS_M, 4326, always_xy=True).transform(p[:, 0], p[:, 1])
        pts.append(pd.DataFrame({"fips": f, "lon": lon, "lat": lat}))
    pts = pd.concat(pts, ignore_index=True)
    pts["tile"] = list(zip(np.floor(pts.lat).astype(int), np.floor(pts.lon).astype(int)))

    def sample(tile_rows):
        (la, lo), rows = tile_rows
        url = DEM_URL.format(ns="N" if la >= 0 else "S", lat=abs(la), ew="E" if lo >= 0 else "W", lon=abs(lo))
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(url) as src:
                v = np.array([x[0] for x in src.sample(zip(rows.lon, rows.lat))], float)
        except rasterio.errors.RasterioIOError:                     # all-ocean tiles do not exist
            v = np.zeros(len(rows))
        return pd.Series(v, index=rows.index)
    with ThreadPoolExecutor(16) as ex:
        pts["elev"] = pd.concat(list(ex.map(sample, pts.groupby("tile"))))
    g = pts.groupby("fips").elev
    return pd.DataFrame({"elev_mean_m": g.mean(), "elev_min_m": g.min(),
                         "frac_below_10m": g.apply(lambda e: (e < 10).mean())})


# ------------------------------------------------------------------ county-storm features

def wsp_archive():
    """advisory time (YYYYMMDDHH) -> best available resolution, from NHC's archive listing."""
    html = requests.get("https://www.nhc.noaa.gov/gis/archive_wsp.php", timeout=60).text
    found = {}
    for t, res in re.findall(r"forecast/archive/(\d{10})_wsp_120hr(tenthDeg|halfDeg)\.zip", html):
        if found.get(t) != "tenthDeg":
            found[t] = res
    return found


def wsp_probs(zpath, tt, res, kt, centroids):
    """Forecast probability (%) of >= kt winds within 120 h at each centroid (EPSG:4326 points)."""
    layer = f"{tt}_wsp{kt}knt120hr_{res}.shp"
    with zipfile.ZipFile(zpath) as zf:
        if layer not in zf.namelist():                 # no storm reached this probability anywhere
            return np.zeros(len(centroids))
    g = gpd.read_file(f"zip://{zpath}!{layer}")
    g = g.set_crs(4326, allow_override=True)
    pw = g.PWIND120.astype(float).to_numpy()
    if (g.geom_type == "Point").all():                  # grid points: nearest within one cell
        xy = np.c_[g.geometry.x, g.geometry.y]
        xy[:, 0] = np.where(xy[:, 0] > 180, xy[:, 0] - 360, xy[:, 0])
        tree = shapely.STRtree(shapely.points(xy))
        idx, dist = tree.query_nearest(centroids, return_distance=True, all_matches=False)
        cell = 0.1 if res == "tenthDeg" else 0.5
        return np.where(dist <= 1.5 * cell, pw[idx[1]], 0.0)
    tree = shapely.STRtree(g.geometry.values)          # polygons of equal probability: take the max
    out = np.zeros(len(centroids))
    pi, gi = tree.query(centroids, predicate="within")
    np.maximum.at(out, pi, pw[gi])
    return out


def nhc_features(d, counties):
    times = wsp_archive()
    cen = counties.set_index("fips").to_crs(4326).geometry.centroid
    rows = []
    for sid, g in d.groupby("storm_id"):
        lf = pd.Timestamp(g.landfall_time.iloc[0])
        target = (lf - pd.Timedelta(hours=36)).strftime("%Y%m%d%H")
        cands = sorted(t for t in times if t <= target)
        if not cands:
            print(f"NHC: no advisory before {target} for {sid}")
            continue
        tt = cands[-1]
        res = times[tt]
        z = op.download(f"https://www.nhc.noaa.gov/gis/forecast/archive/{tt}_wsp_120hr{res}.zip",
                        RAW / f"nhc_wsp/{tt}_wsp_120hr{res}.zip")
        fips = g.fips.unique()
        c = cen.loc[fips].values
        pr = {kt: wsp_probs(z, tt, res, kt, c) for kt in (34, 50, 64)}
        lead = (lf - pd.Timestamp(tt[:8] + " " + tt[8:] + ":00")).total_seconds() / 3600
        for i, f in enumerate(fips):
            rows.append({"storm_id": sid, "fips": f, "nhc_advisory": tt, "nhc_lead_h": lead,
                         "nhc_p34": pr[34][i], "nhc_p50": pr[50][i], "nhc_p64": pr[64][i]})
        print(f"NHC {sid} {g.name.iloc[0]}: advisory {tt} ({res}, {lead:.0f} h before landfall), "
              f"max p34 {pr[34].max():.0f}%", flush=True)
    return pd.DataFrame(rows)


def soil_features(d):
    from herbie import Herbie
    from evaluate import hrrr_pixels
    pix = hrrr_pixels(d)
    rows = []
    for sid, g in d.groupby("storm_id"):
        t = pd.Timestamp(g.landfall_time.iloc[0]).floor("h") - pd.Timedelta(hours=24)
        H = Herbie(t, model="hrrr", product="sfc", fxx=0, verbose=False, save_dir=RAW / "hrrr")
        m = H.xarray(":MSTAV:0 m underground", remove_grib=True)
        v = m[list(m.data_vars)[0]].values.ravel()
        for f in g.fips.unique():
            rows.append({"storm_id": sid, "fips": f, "soil_moisture": float(np.nanmean(v[pix[f]]))})
    return pd.DataFrame(rows)


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    counties = op.load_counties()
    counties = counties[counties.fips.isin(d.fips.unique())].reset_index(drop=True)

    out_c = CNN / "extra_county.parquet"
    if not out_c.exists():
        parts = [eia_features(counties), svi_features(), transmission_features(counties),
                 coast_features(counties), dem_features(counties)]
        ec = pd.DataFrame(index=counties.fips.values)
        for p in parts:
            ec = ec.join(p)
        ec.index.name = "fips"
        ec.reset_index().to_parquet(out_c, index=False)
        print(f"county features: {ec.shape}; missing share by column:\n{ec.isna().mean().round(3).to_string()}")

    out_s = CNN / "extra_storm_county.parquet"
    if not out_s.exists():
        es = nhc_features(d, counties).merge(soil_features(d), on=["storm_id", "fips"], how="outer")
        es.to_parquet(out_s, index=False)
        print(f"storm-county features: {es.shape}\n{es.describe().round(2).to_string()}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
