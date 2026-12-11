"""Cached Sentinel-2 previews for visualizations.ipynb (needs Earth Engine once; the notebook reads the PNGs).

    .venv/bin/python imagery_preview.py

- Lee County FL (12071), 60 days before Ian's landfall: cloud-masked (Cloud Score+) median L2A true-colour composite.
- Three 2.56 km x 2.56 km patches at 10 m (256 x 256 px, the CNN tile size from data_sufficiency.ipynb).
Writes data/processed/imagery/*.png and previews.json (bounds and settings).
"""
import json

import numpy as np
import pandas as pd
import requests

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root (this file now lives in side_projects/)
import inputs_pipeline as ip
import outage_pipeline as op

IMG = ip.PROC / "imagery"
LANDFALL = pd.Timestamp("2022-09-28 19:05")          # Ian, Cayo Costa (HURDAT2)
DAYS_BEFORE = 60
CS_THRESHOLD = 0.60                                    # Cloud Score+ cs_cdf: keep pixels at least this clear
VIS = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 2500, "gamma": 1.3}
PATCHES = {"Downtown Fort Myers": (26.640, -81.872), "Fort Myers Beach": (26.452, -81.950),
           "Lehigh Acres": (26.610, -81.640)}
PATCH_KM = 2.56


def composite(ee, region):
    start, end = (LANDFALL - pd.Timedelta(days=DAYS_BEFORE)).strftime("%Y-%m-%d"), LANDFALL.strftime("%Y-%m-%d")
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED").filterBounds(region).filterDate(start, end)
    s2 = s2.linkCollection(cs, ["cs_cdf"]).map(lambda im: im.updateMask(im.select("cs_cdf").gte(CS_THRESHOLD)))
    return s2.select(["B4", "B3", "B2"]).median(), s2.size().getInfo()


def thumb(ee, img, region, dest, dims):
    url = img.visualize(**VIS).getThumbURL({"region": region, "dimensions": dims, "format": "png"})
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    dest.write_bytes(r.content)


def main():
    ee = ip.ee_init()
    IMG.mkdir(parents=True, exist_ok=True)
    c = op.load_counties()
    lee = c[c["fips"] == "12071"].to_crs(4326)
    geom = lee.geometry.iloc[0].simplify(0.002)
    region = ee.Geometry(geom.__geo_interface__)
    img, n = composite(ee, region.bounds())
    x0, y0, x1, y1 = geom.bounds
    thumb(ee, img.clip(region), ee.Geometry.Rectangle([x0, y0, x1, y1]), IMG / "lee_pre_ian_rgb.png", 1400)
    meta = {"county": "Lee County, FL (12071)", "bounds": [x0, y0, x1, y1], "scenes": n,
            "window": [str(LANDFALL - pd.Timedelta(days=DAYS_BEFORE)), str(LANDFALL)], "collection": "COPERNICUS/S2_SR_HARMONIZED",
            "cloud_mask": f"Cloud Score+ cs_cdf >= {CS_THRESHOLD}", "vis": VIS, "patches": {}}
    for name, (lat, lon) in PATCHES.items():
        dlat = PATCH_KM / 2 / 111.32
        dlon = dlat / np.cos(np.deg2rad(lat))
        b = [lon - dlon, lat - dlat, lon + dlon, lat + dlat]
        f = IMG / f"patch_{name.lower().replace(' ', '_')}.png"
        thumb(ee, img, ee.Geometry.Rectangle(b), f, 256)
        meta["patches"][name] = {"file": f.name, "bounds": b}
    (IMG / "previews.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
