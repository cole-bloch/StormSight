"""Training labels for the boundary model, made automatically for every frame.

Nobody draws hurricane outlines by hand, so the two targets are built from what exists:

1. Cloud shield (what the eye calls "the hurricane" in an infrared picture), by classical computer
   vision around the best-track centre of every cyclone alive at that time:
     a. smooth the cloud-top temperature and keep cold cloud by hysteresis thresholding
        (seeds colder than 230 K, grown through anything colder than 250 K);
     b. cut it off 700 km from the centre, open it (removes thin bridges to other weather) and keep
        the pieces that reach within 150 km of the centre (for a sheared storm with none, the
        nearest piece within 350 km); fill holes (the eye);
     c. edge detection: Sobel gradient of the temperature, then a marker-controlled watershed between
        the eroded inside and the dilated outside, so the outline sits on the sharpest temperature
        edge instead of on an arbitrary threshold.
2. Wind fields: the HURDAT2 wind radii at 34 kt (tropical-storm force), 50 kt and 64 kt (hurricane
   force), four quadrants each, interpolated in time and smoothly around the compass. These are
   independent of the picture, and nested: 64 inside 50 inside 34.

The labelling uses the best track; the model that learns from it sees only the pictures.

Output: data/processed/boundary/labels/YYYYMMDDHH.npz (shield, wind34, wind50, wind64: 0 / 1 / 255 = don't score) and
labels.parquet with one row per frame and cyclone.

    .venv/bin/python boundary/labels.py
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation

from common import FRAMES, NM_KM, OUT, active, best_tracks, grid, kelvin

LAB = OUT / "labels"
T_SEED, T_GROW = 230.0, 250.0
R_MAX, R_CORE, R_NEAR = 700.0, 150.0, 350.0
WINDS = (34, 50, 64)
TROPICAL = {"TD", "TS", "HU", "SS", "SD", "EX"}
LAT, LON, _ = grid()
LON2, LAT2 = np.meshgrid(LON, LAT)
CELL_KM2 = (111.19 * 0.07) ** 2 * np.cos(np.radians(LAT2))


def polar(lat, lon):
    """Distance (km) and compass bearing (degrees) of every pixel from a point."""
    p1, p2 = np.radians(lat), np.radians(LAT2)
    dl = np.radians(LON2 - lon)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    brg = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))
    return dist, brg % 360


def smooth_ir(code):
    t = kelvin(code)
    bad = np.isnan(t)
    if bad.any():  # fill gaps with the nearest valid pixel
        idx = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
        t = t[tuple(idx)]
    return filters.gaussian(t, sigma=1.5, preserve_range=True), bad


def shield_mask(ts, grad, dist):
    cold = filters.apply_hysteresis_threshold(-ts, -T_GROW, -T_SEED) & (dist < R_MAX)
    cold = ndi.binary_opening(cold, morphology.disk(2))
    lab, n = ndi.label(cold)
    if n == 0:
        return np.zeros_like(cold)
    keep = np.unique(lab[(dist < R_CORE) & (lab > 0)])
    if keep.size == 0:  # sheared storm: the cloud sits off the centre, so take the nearest piece
        near = ndi.minimum(dist, lab, np.arange(1, n + 1))
        if near.min() > R_NEAR:
            return np.zeros_like(cold)
        keep = np.array([1 + int(np.argmin(near))])
    m = ndi.binary_fill_holes(np.isin(lab, keep))
    inner = ndi.binary_erosion(m, morphology.disk(3))
    if inner.any():
        markers = np.zeros(m.shape, np.int32)
        markers[~ndi.binary_dilation(m, morphology.disk(4))] = 2
        markers[inner] = 1
        m = ndi.binary_fill_holes(segmentation.watershed(grad, markers) == 1)
    return m


def wind_mask(s, dist, brg, kt):
    r = np.array([s[f"r{kt}_{q}"] for q in ("ne", "se", "sw", "nw")], float)
    r = np.nan_to_num(r) * NM_KM
    if r.max() <= 0:
        return np.zeros(dist.shape, bool)
    radius = np.interp(brg, [-45, 45, 135, 225, 315, 405], [r[3], r[0], r[1], r[2], r[3], r[0]])
    return dist < radius


def one(args):
    t, cyclones = args
    f = FRAMES / f"{t:%Y%m%d%H}.npz"
    if not f.exists():
        return []
    ts, bad = smooth_ir(np.load(f)["ir"])
    grad = filters.sobel(ts)
    shield = np.zeros(ts.shape, np.uint8)
    wind = {kt: np.zeros(ts.shape, np.uint8) for kt in WINDS}
    ignore = np.zeros(ts.shape, bool)
    rows = []
    for s in cyclones:
        if not (LAT[-1] - 8 < s["lat"] < LAT[0] + 8 and LON[0] - 10 < s["lon"] < LON[-1] + 10):
            continue
        dist, brg = polar(s["lat"], s["lon"])
        if s["status"] not in TROPICAL:  # lows and waves: no clear answer, so don't score them
            ignore |= dist < R_MAX
            continue
        m = shield_mask(ts, grad, dist)
        shield[m] = 1
        area = {}
        for kt in WINDS:
            w = wind_mask(s, dist, brg, kt)
            wind[kt][w] = 1
            area[f"wind{kt}_km2"] = float(CELL_KM2[w].sum())
        rows.append({"time": t, "storm_id": s["storm_id"], "name": s["name"], "status": s["status"],
                     "lat": s["lat"], "lon": s["lon"], "vmax_kt": s["vmax_kt"],
                     "shield_km2": float(CELL_KM2[m].sum()), **area})
    shield[(ignore & (shield == 0)) | bad] = 255
    for kt in WINDS:
        wind[kt][ignore & (wind[kt] == 0)] = 255
    np.savez_compressed(LAB / f"{t:%Y%m%d%H}.npz", shield=shield, **{f"wind{kt}": wind[kt] for kt in WINDS})
    return rows


def main():
    LAB.mkdir(parents=True, exist_ok=True)
    tracks = best_tracks()
    times = sorted(pd.to_datetime(p.stem, format="%Y%m%d%H") for p in FRAMES.glob("*.npz") if ".tmp" not in p.name)
    jobs = [(t, active(tracks, t)) for t in times]
    with ProcessPoolExecutor(8) as ex:
        rows = [r for rs in ex.map(one, jobs, chunksize=8) for r in rs]
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "labels.parquet")
    print(f"{len(times)} frames, {len(df)} cyclone outlines, {df.storm_id.nunique()} cyclones")
    print(df[["shield_km2", "wind34_km2", "wind50_km2", "wind64_km2", "vmax_kt"]].describe().round(0).to_string())
    print("frames with an empty shield:", int((df.shield_km2 == 0).sum()))


if __name__ == "__main__":
    main()
