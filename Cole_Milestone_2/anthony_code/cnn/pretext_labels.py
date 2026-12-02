"""Free per-pixel labels for every Sentinel-2 tile, on the tile's own 256 x 256 x 10 m grid.

    worldcover  ESA WorldCover 2021 v200 land cover (10 m), from ESA's AWS bucket, nearest
                neighbour. Classes: 10 tree, 20 shrub, 30 grass, 40 crop, 50 built-up, 60 bare,
                70 snow/ice, 80 water, 90 herbaceous wetland, 95 mangrove, 100 moss; 0 = no data.
    canopy      Meta / WRI global canopy height (1 m, imagery ~2018-2020), averaged to 10 m, in
                metres; 255 = no data. Files are whole 1 m zoom-9 tiles (~20 MB each, not tiled),
                so each is downloaded once, all tiles inside it are cut out, and it is deleted.

Note: both label maps are single snapshots (2021 and ~2018-2020), while the imagery dates range
from 2016 to 2025, so some labels will be out of date for some tiles.

Output: data/processed/cnn/labels/<fips>_<k>.npz with lc (256, 256) uint8 and chm (256, 256) uint8.

    .venv/bin/python cnn/pretext_labels.py [--workers 16]
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import requests
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pc_sign import sign

TILES = op.PROC / "cnn/tiles"
OUT = op.PROC / "cnn/labels"
CHM_DIR = op.RAW / "canopy"
CHM_URL = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/"
PX, RES = 256, 10
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
                GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")
LOCK = Lock()
catalog = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")


def save_atomic(path, **arrays):
    """Write to a temporary file and rename, so a reader never sees a half-written label file."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def tile_grid(r):
    return CRS.from_epsg(int(r.epsg)), from_origin(r.x0, r.y1, RES, RES)


def warp(src, dst_crs, dst_tf, resampling, src_nodata, dst_nodata, dtype):
    """Reproject only the part of src under the tile (plus a margin) onto the tile grid."""
    x0, y1 = dst_tf * (0, 0)
    x1, y0 = dst_tf * (PX, PX)
    bb = transform_bounds(dst_crs, src.crs, x0 - 200, y0 - 200, x1 + 200, y1 + 200)
    win = from_bounds(*bb, src.transform).round_offsets().round_lengths()
    win = win.intersection(Window(0, 0, src.width, src.height))
    a = src.read(1, window=win)
    dst = np.full((PX, PX), dst_nodata, dtype)
    reproject(a, dst, src_transform=src.window_transform(win), src_crs=src.crs, dst_transform=dst_tf,
              dst_crs=dst_crs, resampling=resampling, src_nodata=src_nodata, dst_nodata=dst_nodata)
    return dst


WC_URL = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{}_Map.tif"


def worldcover_names(bb):
    """WorldCover files are 3 x 3 degree tiles named by their south-west corner, e.g. N24W084."""
    lon0, lat0, lon1, lat1 = bb
    names = []
    for la in range(int(np.floor(lat0 / 3) * 3), int(np.floor(lat1 / 3) * 3) + 1, 3):
        for lo in range(int(np.floor(lon0 / 3) * 3), int(np.floor(lon1 / 3) * 3) + 1, 3):
            names.append(f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}")
    return names


def worldcover(r):
    dst_crs, dst_tf = tile_grid(r)
    bb = transform_bounds(dst_crs, "EPSG:4326", r.x0, r.y0, r.x1, r.y1)
    out = np.zeros((PX, PX), np.uint8)
    for name in worldcover_names(bb):                 # a tile can straddle two 3-degree files
        for attempt in range(4):
            try:
                with rasterio.Env(**GDAL_ENV), rasterio.open(WC_URL.format(name)) as src:
                    part = warp(src, dst_crs, dst_tf, Resampling.nearest, 0, 0, np.uint8)
                break
            except rasterio.errors.WindowError:
                part = np.zeros((PX, PX), np.uint8)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        out = np.where(out == 0, part, out)
    return out


def chm_tiles_for(idx):
    """quadkey -> list of tile rows whose footprint touches it."""
    q = gpd.read_file(op.download(CHM_URL + "tiles.geojson", CHM_DIR / "tiles.geojson"))
    pts = gpd.GeoDataFrame(idx, geometry=gpd.points_from_xy(idx.lon, idx.lat).buffer(0.02), crs=4326)
    hit = gpd.sjoin(pts, q[["tile", "geometry"]], predicate="intersects")
    groups = defaultdict(list)
    for key, g in hit.groupby("tile"):
        groups[key] = g.index.tolist()
    return groups


CHM_DECIMATE = 8          # read each 1.2 m file once at ~9.6 m, then place it on each 10 m tile


def canopy_quadkey(quadkey, rows):
    """Download one canopy file, read it once at reduced resolution (average of 8 x 8 pixels),
    and fill in the tree-height label of every tile that overlaps it."""
    path = CHM_DIR / f"{quadkey}.tif"
    for attempt in range(4):
        try:
            with requests.get(f"{CHM_URL}chm/{quadkey}.tif", stream=True, timeout=300) as resp:
                resp.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in resp.iter_content(1 << 22):
                        f.write(chunk)
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    with rasterio.open(path) as src:
        h, w = src.height // CHM_DECIMATE, src.width // CHM_DECIMATE
        small = src.read(1, out_shape=(h, w), resampling=Resampling.average)
        tf = src.transform * src.transform.scale(src.width / w, src.height / h)
        crs = src.crs
    path.unlink()
    for _, r in rows.iterrows():
        dst_crs, dst_tf = tile_grid(r)
        part = np.full((PX, PX), 255, np.uint8)
        reproject(small, part, src_transform=tf, src_crs=crs, dst_transform=dst_tf, dst_crs=dst_crs,
                  resampling=Resampling.bilinear, src_nodata=255, dst_nodata=255)
        if (part != 255).any():
            with LOCK:
                f = OUT / f"{r.fips}_{r.k}.npz"
                z = dict(np.load(f))
                z["chm"] = np.where(z["chm"] == 255, part, z["chm"])
                save_atomic(f, **z)


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    CHM_DIR.mkdir(parents=True, exist_ok=True)
    from s2_tiles import build_index                      # tiles downloaded so far (safe to rerun)
    idx = build_index().reset_index(drop=True)
    todo = idx[[not (OUT / f"{f}_{k}.npz").exists() for f, k in zip(idx.fips, idx.k)]].reset_index(drop=True)
    print(f"{len(todo)} tiles need land cover", flush=True)
    t0 = time.time()

    def lc_one(r):
        save_atomic(OUT / f"{r.fips}_{r.k}.npz", lc=worldcover(r), chm=np.full((PX, PX), 255, np.uint8),
                    chm_done=False)
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(lc_one, r): (r.fips, r.k) for r in todo.itertuples()}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                print("worldcover failed", futs[f], repr(e)[:150], flush=True)
            if n % 1000 == 0:
                print(f"worldcover {n}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    need = [(f, k) for f, k in zip(idx.fips, idx.k) if (OUT / f"{f}_{k}.npz").exists()
            and not bool(np.load(OUT / f"{f}_{k}.npz")["chm_done"])]
    todo = idx.set_index(["fips", "k"]).loc[need].reset_index()
    groups = chm_tiles_for(todo)
    print(f"canopy: {len(groups)} source files", flush=True)
    failed = 0
    with ThreadPoolExecutor(max(4, workers // 2)) as ex:
        futs = [ex.submit(canopy_quadkey, q, todo.loc[rows]) for q, rows in groups.items()]
        for n, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:
                failed += 1
                print("canopy failed", repr(e)[:150], flush=True)
            if n % 50 == 0:
                print(f"canopy {n}/{len(groups)} files ({(time.time() - t0) / 60:.1f} min)", flush=True)

    if not failed:
        for r in todo.itertuples():
            f = OUT / f"{r.fips}_{r.k}.npz"
            z = dict(np.load(f)); z["chm_done"] = True
            save_atomic(f, **z)
    print(f"labels done for {len(idx)} tiles in {(time.time() - t0) / 60:.1f} min"
          + (f" ({failed} canopy files failed; rerun to retry)" if failed else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(ap.parse_args().workers)
