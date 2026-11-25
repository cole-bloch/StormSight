"""Trees along roads, across every whole county, from the map for the year before each storm.

The U-Net check (cnn/land_features.py) found that, in the windiest counties, taller trees go with
more outage than the honest model predicts. But it only saw 8 small tiles per county (about 5% of
a typical county), and it could not tell which trees stand next to power lines. This script fixes
both:

  canopy    USFS Science Tree Canopy Cover (TCC, v2025-6), percent tree cover at 30 m for the whole
            US, one map per year. For a storm in year Y we use the year Y-1 map, so the trees are
            measured before the storm (no leaking of storm damage backwards). The maps are read
            remotely, county window by county window, without downloading the 6 GB yearly files.
  roads     Census TIGER/Line 2020 roads (every road, down to local streets), because most
            distribution lines run along roads. A 30 m pixel counts as "roadside" if a road passes
            through it or through one of its 8 neighbours (roughly within 30-45 m of the road).

Per county and year, the county is cut into blocks of 3 km x 3 km and each block keeps: county
pixels, total canopy, roadside pixels, roadside canopy and heavily treed roadside pixels (canopy at
least 50%). For each storm, blocks are then weighted by the honest forecast chance of 50 / 64 kt
winds at the block's own location, so that trees in the part of the county facing the strongest
forecast winds count most.

    .venv/bin/python cnn/roadside_canopy.py --stage blocks     (remote reads; about an hour)
    .venv/bin/python cnn/roadside_canopy.py --stage eval
Outputs in data/processed/cnn/: canopy_blocks.parquet, canopy_storm_county.parquet,
canopy_eval_summary.csv, canopy_eval_per_storm.parquet, canopy_residuals.csv
"""
import argparse
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

warnings.filterwarnings("ignore")
CNN = op.PROC / "cnn"
ROADS = op.RAW / "tiger_roads"
BLOCKS = CNN / "canopy_blocks.parquet"
TCC = ("/vsizip/{{/vsicurl/https://data.fs.usda.gov/geodata/rastergateway/treecanopycover/docs/v2025-6/"
       "science_tcc_conus_{y}_v2025-6_wgs84.zip}}/science_tcc_conus_wgs84_v2025-6_{y}0101_{y}1231.tif")
ROAD_URL = "https://www2.census.gov/geo/tiger/TIGER2020/ROADS/tl_2020_{}_roads.zip"
BLOCK_PX = 100                      # 100 x 30 m = 3 km
DENSE = 50                          # "heavily treed" roadside: canopy >= 50%
COUNTY_FEATS = ["c_tcc", "c_tcc_road", "c_road_dense", "c_road_km_per_1k"]
WIND_FEATS = ["w_dense_p64", "w_dense_p50", "w_tccroad_p64", "w_tccroad_p50"]
_local = threading.local()


def tcc(year):
    import rasterio
    cache = getattr(_local, "tcc", None)
    if cache is None:
        cache = _local.tcc = {}
    if year not in cache:
        cache[year] = rasterio.open(TCC.format(y=year))
    return cache[year]


def roads(fips):
    import geopandas as gpd
    import requests
    ROADS.mkdir(parents=True, exist_ok=True)
    f = ROADS / f"tl_2020_{fips}_roads.zip"
    if not f.exists():
        for attempt in range(4):
            try:
                r = requests.get(ROAD_URL.format(fips), timeout=120)
                r.raise_for_status()
                tmp = f.with_suffix(".tmp")
                tmp.write_bytes(r.content)
                tmp.rename(f)
                break
            except Exception:
                if attempt == 3:
                    raise
    return gpd.read_file(f"zip://{f}")


def county_blocks(fips, geom, years):
    """geom: county polygon in the TCC map's projection. Returns one row per block and year."""
    from rasterio.features import geometry_mask, rasterize
    from rasterio.windows import from_bounds, transform as win_transform
    from scipy.ndimage import maximum_filter
    r0 = tcc(years[0])
    rd = roads(fips).to_crs(r0.crs)
    win = from_bounds(*geom.bounds, r0.transform).round_offsets().round_lengths()
    tr = win_transform(win, r0.transform)
    shape = (int(win.height), int(win.width))
    inside = ~geometry_mask([geom], shape, tr)
    line = rasterize(((g, 1) for g in rd.geometry if g is not None and not g.is_empty), shape, transform=tr,
                     all_touched=True, dtype="uint8") if len(rd) else np.zeros(shape, np.uint8)
    roadside = (maximum_filter(line, 3) > 0) & inside
    road_km = rd.length.sum() / 1000
    by, bx = np.indices(shape)
    blk = (by // BLOCK_PX) * ((shape[1] + BLOCK_PX - 1) // BLOCK_PX) + bx // BLOCK_PX
    nb = blk.max() + 1
    cy = np.bincount(blk.ravel(), by.ravel() * inside.ravel(), nb) / np.maximum(np.bincount(blk.ravel(), inside.ravel(), nb), 1)
    cx = np.bincount(blk.ravel(), bx.ravel() * inside.ravel(), nb) / np.maximum(np.bincount(blk.ravel(), inside.ravel(), nb), 1)
    xs, ys = tr * (cx + 0.5, cy + 0.5)
    out = []
    for y in years:
        a = tcc(y).read(1, window=win, boundless=True, fill_value=255).astype(np.float32)
        ok = inside & (a <= 100)
        rs = roadside & ok
        b = blk.ravel()
        f = lambda w: np.bincount(b, w.ravel().astype(np.float64), nb)
        out.append(pd.DataFrame({"fips": fips, "year": y, "block": np.arange(nb), "x": xs, "y": ys,
                                 "n_px": f(ok), "sum_tcc": f(np.where(ok, a, 0)), "n_road": f(rs),
                                 "sum_tcc_road": f(np.where(rs, a, 0)), "n_dense": f(rs & (a >= DENSE)),
                                 "road_km": road_km}).query("n_px > 0"))
    return pd.concat(out, ignore_index=True)


def stage_blocks(workers=12):
    import os
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "60")
    os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
    os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "5")
    os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    os.environ.setdefault("VSI_CACHE", "TRUE")
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    need = d.assign(tcc_year=d.year - 1).groupby("fips").tcc_year.apply(lambda s: sorted(set(s))).to_dict()
    part_dir = CNN / "canopy_parts"
    part_dir.mkdir(exist_ok=True)
    crs = tcc(2019).crs
    counties = op.load_counties().to_crs(crs).set_index("fips")
    todo = [f for f in need if not (part_dir / f"{f}.parquet").exists()]
    print(f"{len(todo)} of {len(need)} counties to do", flush=True)

    def job(f):
        b = county_blocks(f, counties.geometry[f], need[f])
        tmp = part_dir / f"{f}.tmp.parquet"
        b.to_parquet(tmp, index=False)
        tmp.rename(part_dir / f"{f}.parquet")
        return f

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, f): f for f in todo}
        for fu in as_completed(futs):
            done += 1
            try:
                fu.result()
            except Exception as e:
                print(f"{futs[fu]} failed: {e!r}", flush=True)
            if done % 50 == 0:
                print(f"{done}/{len(todo)} counties", flush=True)
    parts = sorted(part_dir.glob("[0-9]*.parquet"))
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(BLOCKS, index=False)
    print(f"{len(parts)} counties -> {BLOCKS}")


def storm_county_canopy(d, blocks):
    """Whole-county canopy measures and forecast-wind-weighted roadside measures per storm-county."""
    from pyproj import Transformer
    from scipy.spatial import cKDTree
    import rasterio
    with rasterio.open(TCC.format(y=2019)) as r:
        crs = r.crs
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(blocks.x.values, blocks.y.values)
    blocks = blocks.assign(lon=lon, lat=lat)
    g = np.load(CNN / "hrrr/grid.npz")
    glat, glon = g["lat"].ravel(), g["lon"].ravel()
    glon = np.where(glon > 180, glon - 360, glon)
    c = np.cos(np.radians(32))
    _, blocks["cell"] = cKDTree(np.c_[glat, glon * c]).query(np.c_[blocks.lat, blocks.lon * c])
    cust = d.drop_duplicates("fips").set_index("fips").customers
    rows = []
    for sid, g in d.groupby("storm_id"):
        yr = int(g.year.iloc[0]) - 1
        fm = CNN / f"fcmaps/{sid}.npz"
        if fm.exists():
            with np.load(fm) as z:
                p50, p64 = np.nan_to_num(z["p50"].ravel()) / 100, np.nan_to_num(z["p64"].ravel()) / 100
        else:
            p50 = p64 = np.zeros(glat.size)
        b = blocks[(blocks.year == yr) & blocks.fips.isin(g.fips)]
        b = b.assign(p50=p50[b.cell.values], p64=p64[b.cell.values])
        b = b.assign(dense_p64=b.n_dense * b.p64, dense_p50=b.n_dense * b.p50,
                     tr_p64=b.sum_tcc_road / 100 * b.p64, tr_p50=b.sum_tcc_road / 100 * b.p50)
        s = b.groupby("fips")[["n_px", "sum_tcc", "n_road", "sum_tcc_road", "n_dense", "dense_p64", "dense_p50",
                               "tr_p64", "tr_p50"]].sum()
        nr = s.n_road.where(s.n_road > 0)
        km = b.groupby("fips").road_km.first()
        rows.append(pd.DataFrame({"storm_id": sid, "fips": s.index, "c_tcc": s.sum_tcc / s.n_px,
                                  "c_tcc_road": s.sum_tcc_road / nr, "c_road_dense": s.n_dense / nr,
                                  "c_road_km_per_1k": km.reindex(s.index) / s.index.map(cust) * 1000,
                                  "w_dense_p64": s.dense_p64 / nr, "w_dense_p50": s.dense_p50 / nr,
                                  "w_tccroad_p64": s.tr_p64 / nr, "w_tccroad_p50": s.tr_p50 / nr}))
    return pd.concat(rows, ignore_index=True)


def residual_check(d, cols):
    from scipy.stats import spearmanr
    p = pd.read_parquet(CNN / "eval_predictions.parquet").query("features == 'F'")[["storm_id", "fips", "pred"]]
    r = d.merge(p, on=["storm_id", "fips"])
    r["resid"] = np.log10(r.y + 1e-3) - np.log10(r.pred + 1e-3)
    windy = r.fc_p50 >= r.fc_p50.quantile(0.75)
    rng = np.random.default_rng(0)
    rows = []
    for subset, rr in (("all counties", r), ("windiest quarter (forecast p50)", r[windy])):
        for c in cols:
            per = np.array([spearmanr(g.resid, g[c], nan_policy="omit").statistic for _, g in rr.groupby("storm_id")
                            if len(g) >= 10 and g[c].nunique() > 1])
            per = per[np.isfinite(per)]
            bs = rng.choice(per, (2000, len(per))).mean(1)
            rows.append({"subset": subset, "measure": c, "rho_mean": per.mean(), "ci_lo": np.percentile(bs, 2.5),
                         "ci_hi": np.percentile(bs, 97.5), "storms": len(per), "storms_positive": int((per > 0).sum())})
    return pd.DataFrame(rows)


def stage_eval():
    from joblib import Parallel, delayed
    from evaluate import boot_diff, feature_sets, load_extras, run_fold
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    sc = storm_county_canopy(d, pd.read_parquet(BLOCKS))
    sc.to_parquet(CNN / "canopy_storm_county.parquet", index=False)
    d, extra = load_extras(d)
    d = d.merge(sc, on=["storm_id", "fips"], how="left")
    print(f"{d.c_tcc.notna().mean():.1%} of pairs have canopy measures", flush=True)
    res = residual_check(d, COUNTY_FEATS + WIND_FEATS)
    res.to_csv(CNN / "canopy_residuals.csv", index=False)
    print(res.round(3).to_string(), flush=True)

    F = feature_sets(extra, {})["F"]["feats"]
    sets = {"F": F, "F+CANOPY": F + COUNTY_FEATS, "F+CANOPYxWIND": F + WIND_FEATS,
            "F+CANOPY+WIND": F + COUNTY_FEATS + WIND_FEATS}
    hist = CNN / "history_storm_county.parquet"
    if hist.exists():
        from history_features import HIST, PAST
        d = d.merge(pd.read_parquet(hist), on=["storm_id", "fips"], how="left")
        sets["F+HISTORY"] = F + HIST + PAST
        sets["F+HISTORY+CANOPY+WIND"] = F + HIST + PAST + COUNTY_FEATS + WIND_FEATS
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=8)(delayed(run_fold)(d, s, n, {"feats": f}, {}) for n, f in sets.items() for s in storms)
    per = pd.DataFrame([r[0] for r in res])
    per.to_parquet(CNN / "canopy_eval_per_storm.parquet", index=False)
    pd.concat([r[1] for r in res]).to_parquet(CNN / "canopy_eval_predictions.parquet", index=False)
    rows = []
    for n in sets:
        g = per[per.features == n]
        row = {"features": n, "spearman": g.spearman.mean(), "mae": g.mae.mean(),
               "severe_pred_over_actual": (g.mean_pred_severe / g.mean_y_severe).mean()}
        if n != "F":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, n, "F", m)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(CNN / "canopy_eval_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["blocks", "eval"], required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    stage_blocks(a.workers) if a.stage == "blocks" else stage_eval()
