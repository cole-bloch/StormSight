"""Download pre-storm Sentinel-2 L2A tiles for every county in the modeling table.

For each county, N_TILES tile centres are drawn uniformly inside the county polygon (fixed seed per
county). Each tile is 256 x 256 pixels at 10 m (2.56 km) in the scene's UTM grid. The image is the
least-cloudy Sentinel-2 L2A scene in the 60 days before the
county's FIRST modeling storm, so one image per county is valid as a pre-storm input for every
storm that county appears in. If a tile has no clear scene (< 5% cloud, shadow or no-data pixels by
the scene classification layer), the window widens to 120 and then 365 days before that storm,
and failing that the least-cloudy candidate is kept and flagged.

Sources: the AWS open-data copy (Element84 earth-search, no access tokens or rate limits) is used
whenever it has scenes; it starts in 2017, so counties whose first storm was in 2016 fall back to
Microsoft Planetary Computer (--source pc, run with few workers to stay under its rate limits).
Both are ESA's Sen2Cor L2A product; each tile records its source.

Outputs, under data/processed/cnn/tiles/:
    <fips>_<k>.npz   x: (12, 256, 256) uint16 surface reflectance x 10000 (B01..B12 without B10,
                     baseline-04 offset removed), scl: (256, 256) uint8 scene classes
    index.parquet    one row per tile: fips, k, item id, date, UTM EPSG, bounds, cloud fraction

Resumable: tiles already on disk are skipped.

    .venv/bin/python cnn/s2_tiles.py [--tiles 8] [--workers 24] [--limit-counties N]
"""
import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_sign import sign

warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
OUT = op.PROC / "cnn/tiles"
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
PX, RES = 256, 10
BAD_SCL = {0, 1, 3, 8, 9, 10}          # no data, saturated, cloud shadow, cloud medium/high, cirrus
WINDOWS_DAYS = (60, 120, 365)
MAX_TRIES = 4
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")

CATALOGS = {"aws": pystac_client.Client.open("https://earth-search.aws.element84.com/v1", timeout=60),
            "pc": pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", timeout=60)}
AWS_ASSETS = dict(zip(BANDS + ["SCL"], ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3",
                                        "nir", "nir08", "nir09", "swir16", "swir22", "scl"]))


def sample_centres(geom, n, seed):
    """n points uniformly inside geom (EPSG:5070 metres)."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = geom.bounds
    pts = []
    while len(pts) < n:
        cand = np.c_[rng.uniform(x0, x1, 4 * n), rng.uniform(y0, y1, 4 * n)]
        ok = shapely.contains_xy(geom, cand[:, 0], cand[:, 1])
        pts.extend(cand[ok].tolist())
    return np.array(pts[:n])


def href(it, band, source):
    if source == "aws":
        return it.assets[AWS_ASSETS[band]].href
    return sign(it.assets[band].href, "sentinel-2-l2a")


def needs_offset(it, source):
    """Baseline >= 04.00 adds 1000 to reflectance; AWS has already removed it for most such scenes."""
    p = it.properties
    if source == "aws" and p.get("earthsearch:boa_offset_applied", False):
        return False
    return float(p.get("s2:processing_baseline", "0")) >= 4.0


def search(bbox, t_end, days, source):
    t0 = (t_end - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    t1 = (t_end - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d")
    for attempt in range(5):
        try:
            items = list(CATALOGS[source].search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{t0}/{t1}",
                                        query={"eo:cloud_cover": {"lt": 60}}).items())
            if source == "aws":                  # some items point SCL at a requester-pays JP2 copy
                items = [i for i in items if all(a in i.assets and i.assets[a].href.startswith("https://")
                                                 and i.assets[a].href.endswith(".tif") for a in AWS_ASSETS.values())]
            return sorted(items, key=lambda i: i.properties["eo:cloud_cover"])
        except Exception:
            time.sleep(5 * 2 ** attempt)
    raise RuntimeError(f"STAC search failed for {bbox}")


def item_epsg(it):
    p = it.properties
    return int(p["proj:epsg"]) if "proj:epsg" in p else int(str(p["proj:code"]).split(":")[1])


def utm_box(lon, lat, epsg):
    """256 x 256 px box at 10 m, snapped to the 10 m grid, centred on lon/lat in UTM epsg."""
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    x0 = np.floor(x / RES) * RES - PX * RES / 2
    y0 = np.floor(y / RES) * RES - PX * RES / 2
    return x0, y0, x0 + PX * RES, y0 + PX * RES


def read(href, box, out_shape, resampling):
    for attempt in range(4):
        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
                return src.read(1, window=from_bounds(*box, src.transform), out_shape=out_shape,
                                resampling=resampling, boundless=True, fill_value=0)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


BAND_POOL = ThreadPoolExecutor(96)


def fetch_tile(fips, k, lon, lat, searches, source):
    """searches: callable days -> items (cached per county), tried in order of WINDOWS_DAYS."""
    pt = shapely.Point(lon, lat)
    best = None
    for days in WINDOWS_DAYS:
        tried = 0
        for it in searches(days):
            if tried >= MAX_TRIES:
                break
            if not shapely.geometry.shape(it.geometry).buffer(-0.02).contains(pt):
                continue
            tried += 1
            epsg = item_epsg(it)
            box = utm_box(lon, lat, epsg)
            scl = read(href(it, "SCL", source), box, (PX, PX), Resampling.nearest).astype(np.uint8)
            bad = float(np.isin(scl, list(BAD_SCL)).mean())
            if best is None or bad < best[0]:
                best = (bad, it, epsg, box, scl, days)
            if bad < 0.05:
                break
        if best is not None and best[0] < 0.05:
            break
    if best is None:
        return None
    bad, it, epsg, box, scl, days = best
    x = np.stack(list(BAND_POOL.map(lambda b: read(href(it, b, source), box, (PX, PX), Resampling.bilinear), BANDS)))
    if needs_offset(it, source):                                         # BOA_ADD_OFFSET = -1000
        x = np.clip(x.astype(np.int32) - 1000, 0, None).astype(np.uint16)
    meta = {"fips": fips, "k": k, "lon": lon, "lat": lat, "item": it.id, "date": it.datetime.date().isoformat(),
            "epsg": epsg, "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3], "bad_frac": bad,
            "window_days": days, "clear": bad < 0.05, "source": source}
    np.savez_compressed(OUT / f"{fips}_{k}.npz", x=x.astype(np.uint16), scl=scl, meta=json.dumps(meta))
    return meta


def do_county(fips, geom, t_end, n, source):
    pts5070 = sample_centres(geom, n, seed=int(fips))
    lon, lat = Transformer.from_crs(op.CRS_M, 4326, always_xy=True).transform(pts5070[:, 0], pts5070[:, 1])
    todo = [k for k in range(n) if not (OUT / f"{fips}_{k}.npz").exists()]
    pad = 0.05
    bbox = [float(lon.min() - pad), float(lat.min() - pad), float(lon.max() + pad), float(lat.max() + pad)]
    cache = {}

    def searches(days):
        if days not in cache:
            cache[days] = search(bbox, t_end, days, source)
        return cache[days]
    out = []
    for k in todo:
        try:
            r = fetch_tile(fips, k, float(lon[k]), float(lat[k]), searches, source)
        except Exception as e:
            print(f"tile {fips}_{k} failed:", repr(e)[:200], flush=True)
            r = None
        if r:
            out.append(r)
    return out


def build_index():
    rows = []
    for f in sorted(OUT.glob("*.npz")):
        with np.load(f) as z:
            if "meta" in z:
                rows.append(json.loads(str(z["meta"])))
    idx = pd.DataFrame(rows)
    if "source" in idx:
        idx["source"] = idx.source.fillna("pc")
    else:
        idx["source"] = "pc"
    idx.to_parquet(OUT / "index.parquet", index=False)
    return idx


def main(n_tiles, workers, limit, source, fill=False):
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    first = d.groupby("fips").landfall_time.min()
    counties = op.load_counties().set_index("fips").loc[first.index]
    # AWS has no scenes before 2017: those counties are left to the Planetary Computer pass.
    is_2016 = first.dt.year.loc[counties.index] < 2017
    if source == "aws":
        counties = counties[~is_2016]
    else:                                   # 2016 counties (or, with --fill, any county still missing tiles)
        pool = counties.index if fill else counties.index[is_2016]
        missing = [f for f in pool if any(not (OUT / f"{f}_{k}.npz").exists() for k in range(n_tiles))]
        counties = counties.loc[missing]
    if limit:
        counties = counties.iloc[:limit]
    t0, n_done, n_tiles_done = time.time(), 0, 0
    print(f"{len(counties)} counties x {n_tiles} tiles", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(do_county, f, g, first[f], n_tiles, source) for f, g in zip(counties.index, counties.geometry)]
        for f in as_completed(futs):
            n_tiles_done += len(f.result())
            n_done += 1
            if n_done % 50 == 0 or n_done == len(futs):
                el = time.time() - t0
                print(f"{n_done}/{len(futs)} counties, {n_tiles_done} new tiles, {el / 60:.1f} min, "
                      f"{n_tiles_done / el:.2f} tiles/s", flush=True)
    idx = build_index()
    print(f"done: {len(idx)} tiles, {idx.clear.mean():.1%} clear, window days: "
          f"{idx.window_days.value_counts().to_dict()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=int, default=8)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit-counties", type=int, default=0)
    ap.add_argument("--source", choices=["aws", "pc"], default="aws")
    ap.add_argument("--fill", action="store_true", help="with --source pc: every county still missing tiles")
    a = ap.parse_args()
    main(a.tiles, a.workers, a.limit_counties, a.source, a.fill)
