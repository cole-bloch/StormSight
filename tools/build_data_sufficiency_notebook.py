"""Builds data_sufficiency.ipynb."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Data sufficiency for the outage CNN

**Question.** Is there enough data to train the models planned for this project?
- **(a)** XGBoost baselines on tabular features.
- **(b)** A CNN built on a pretrained Sentinel-2 backbone (SSL4EO-S12 via TorchGeo), with image patches tiled per county.
- **(c)** A CNN trained from scratch.

Train and test are split **by storm** (leave-one-storm-out), so the effective sample size is the number of storms, not the number of county-storm pairs.

**Contents**
1. **Clean up the existing data.** Trim tracks to ≥ 34 kt, fix the Connecticut FIPS mismatch, and recount.
2. **Expand the data.** Add 2014–2016 and 2023–2025, check Sentinel-2 availability per storm, and estimate patch counts.
3. **Is it enough?** Learning curves over the number of training storms, error for each held-out storm, and label balance.

The shared pipeline lives in `outage_pipeline.py`. All times are UTC.
""")

code(r"""
import json, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import requests
import shapely
from scipy.stats import spearmanr
from joblib import Parallel, delayed
import xgboost as xgb
import ee

import outage_pipeline as op

pd.set_option("display.width", 170); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 80)
FIG, PROC, RAW = Path("figures/data_sufficiency"), op.PROC, op.RAW
FIG.mkdir(parents=True, exist_ok=True)
YEARS_ALL = range(2014, 2026)
EE_PROJECT = "cole-stat4243"
SEVERE = 0.20

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

hurdat, n_bad = op.parse_hurdat2(op.latest_hurdat2())
counties = op.load_counties()
fixes = op.track_fixes(hurdat)
storms_all = op.select_storms(fixes, counties, YEARS_ALL)
denom, mcc_ratio = op.load_denominators()
print(f"{len(storms_all)} US-landfalling storms (TS/HU, >=34 kt) in {YEARS_ALL.start}-{YEARS_ALL.stop - 1}")
print(f"Connecticut uses legacy counties: {sorted(counties.loc[counties.state == 'CT', 'fips'])}")
""")

md(r"""
## Part 1 — Clean up the existing 2017–2022 data

### 1.1 Trimming tracks to tropical-storm strength

In Milestone 1, a county was paired with a storm if its centroid was within 300 km of **any** track fix inside the label window (landfall − 1 d to landfall + 7 d). That included weak remnant lows days after landfall.

Now only fixes with `vmax ≥ 34 kt` count. Segments join consecutive qualifying fixes only, so a storm that weakens and re-intensifies does not get a straight line drawn across the gap.
""")

code(r"""
st17 = storms_all[storms_all.year.between(2017, 2022)]
pairs_untrimmed = op.build_pairs(st17, fixes, counties, min_kt=None)
pairs_trimmed = op.build_pairs(st17, fixes, counties, min_kt=34)
trim = (pd.DataFrame({"before": pairs_untrimmed.groupby("storm_id").size(),
                      "after": pairs_trimmed.groupby("storm_id").size()})
          .join(st17[["name", "year", "landfall_vmax_kt"]]).sort_values(["year", "before"]))
trim["removed_pct"] = (1 - trim.after / trim.before).mul(100).round(0)
print(f"pairs before trimming: {trim.before.sum():,}  ->  after: {trim.after.sum():,} "
      f"({1 - trim.after.sum() / trim.before.sum():.0%} removed)")
trim[["name", "year", "landfall_vmax_kt", "before", "after", "removed_pct"]]
""")

code(r"""
t = trim.sort_values("before")
fig, ax = plt.subplots(figsize=(8, 8.5))
y = np.arange(len(t))
ax.hlines(y, t.after, t.before, color=GRID, linewidth=2.5, zorder=1)
ax.scatter(t.before, y, s=34, color=BLUE_RAMP[1], label="all fixes in window (Milestone 1)", zorder=2)
ax.scatter(t.after, y, s=34, color=BLUE, label="fixes ≥ 34 kt only", zorder=3)
ax.set_yticks(y, [f"{n} ({yr})" for n, yr in zip(t.name, t.year)], fontsize=8)
ax.set_xlabel("county–storm pairs (centroid ≤ 300 km of track)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
ax.set_title(f"Trimming tracks to ≥34 kt removes {1 - t.after.sum() / t.before.sum():.0%} of pairs", loc="left")
fig.savefig(FIG / "p1_trim_before_after.png"); plt.show()
""")

md(r"""
### 1.2 EAGLE-I file registry and label construction

Two sources of yearly EAGLE-I files are used:
- `data/raw/eaglei/`: extracted from the local zip, covering 2014 to 12 Nov 2022.
- `data/raw/eaglei_figshare/`: the public ORNL figshare release, which needs no login.

A figshare file is used only if its size matches the size published by the figshare API. That prevents a half-downloaded file from being read. Set `DOWNLOAD_MISSING = True` to fetch any missing figshare file from this notebook; it streams to disk and checks the MD5.
""")

code(r"""
DOWNLOAD_MISSING = False
api = requests.get("https://api.figshare.com/v2/articles/24237376", timeout=60).json()
fs = pd.DataFrame([{"name": f["name"], "size": f["size"], "url": f["download_url"],
                    "md5": f.get("computed_md5")} for f in api["files"]])
fs = fs[fs.name.str.match(r"eaglei_outages_\d{4}\.csv|coverage_history\.csv|MCC\.csv|DQI\.csv")]
FS_DIR = RAW / "eaglei_figshare"

def fetch(row):
    import hashlib
    dest = FS_DIR / row["name"]
    h = hashlib.md5()
    with requests.get(row["url"], stream=True, timeout=600) as r, open(dest, "wb") as f:
        for chunk in r.iter_content(1 << 22):
            f.write(chunk); h.update(chunk)
    assert h.hexdigest() == row["md5"], f"MD5 mismatch for {dest}"

fs["local_size"] = [(FS_DIR / n).stat().st_size if (FS_DIR / n).exists() else 0 for n in fs.name]
fs["complete"] = fs.local_size == fs["size"]
if DOWNLOAD_MISSING:
    for _, r in fs[~fs.complete].iterrows():
        fetch(r)
    fs["complete"] = [(FS_DIR / n).exists() and (FS_DIR / n).stat().st_size == s for n, s in zip(fs.name, fs["size"])]
print(f"figshare record version {api.get('version')}, modified {api.get('modified_date')}")
fs[["name", "size", "local_size", "complete"]]
""")

code(r"""
def eaglei_registry(use_figshare=True):
    files = op.eaglei_files(dirs=(RAW / "eaglei",))
    src = {y: "local zip" for y in files}
    if use_figshare:
        for n in fs.loc[fs.complete & fs.name.str.startswith("eaglei_outages_"), "name"]:
            y = int(n[15:19]); files[y] = FS_DIR / n; src[y] = "figshare"
    return files, src

def make_labels(storms, pairs, files):
    # Scan each year's EAGLE-I file (cached) and build cleaned labels for `pairs`.
    rows, seen, rng, meta_all = [], {}, {}, []
    for y in sorted(set(storms.year)):
        if y not in files:
            continue
        ys, yp = storms[storms.year == y], pairs[pairs.year == y]
        r, meta = op.scan_eaglei(y, files[y], set(yp.fips), list(zip(ys.win_start, ys.win_end)))
        rows.append(r); seen[y] = set(meta["fips_seen"]); rng[y] = (meta["first_time"], meta["last_time"])
        meta_all.append({k: v for k, v in meta.items() if k != "fips_seen"})
    lab = op.build_labels(pairs, pd.concat(rows, ignore_index=True), seen, rng, denom)
    return lab, pd.DataFrame(meta_all).set_index("year"), seen

USABLE = ["observed", "likely_zero"]

def count_table(lab, by):
    u = lab[lab.label_status.isin(USABLE) & ~lab.window_truncated]
    t = u.groupby(by, sort=False).agg(pairs=("fips", "size"),
                                      gt_1pct=("peak_frac", lambda s: int((s > .01).sum())),
                                      gt_5pct=("peak_frac", lambda s: int((s > .05).sum())),
                                      gt_20pct=("peak_frac", lambda s: int((s > .20).sum())))
    t.insert(0, "storms", u.groupby(by, sort=False).storm_id.nunique())
    return t
""")

code(r"""
files_local, _ = eaglei_registry(use_figshare=False)
lab1, meta1, _ = make_labels(st17, pairs_trimmed, files_local)
print(f"blank rows dropped: {lab1.attrs['n_blank_dropped']:,}; doubled readings fixed: {lab1.attrs['n_doubled_fixed']:,}")
print("label status:\n" + lab1.label_status.value_counts().to_string())
ct = lab1[lab1.state == "CT"]
print(f"\nConnecticut: {len(ct)} pairs, {(ct.label_status == 'observed').sum()} with EAGLE-I rows "
      f"(Milestone 1: 0 of 82, because the FIPS codes never joined)")
print(f"truncated windows: {lab1.loc[lab1.window_truncated, 'name'].unique().tolist()}")
""")

code(r"""
t1_year = count_table(lab1, "year")
t1_year.loc["total"] = t1_year.sum()
print("Usable pairs (observed or likely-zero label, untruncated window), 2017-2022, local EAGLE-I files")
t1_year
""")

code(r"""
count_table(lab1, ["year", "name"])
""")

md(r"""
## Part 2 — Getting more data

### 2.1 How EAGLE-I coverage changes over the years

EAGLE-I only reports counties that have customers out, so coverage is measured in three ways:
1. how many distinct counties appear anywhere in each yearly file;
2. the customer-weighted share of lower-48 customers living in those counties;
3. the state-level `coverage_history.csv`, using the newest copy available.
""")

code(r"""
files, src = eaglei_registry(use_figshare=True)
cov_rows = []
lower48 = set(counties.fips)
den_l48 = denom[denom.fips.isin(lower48)]
for y in YEARS_ALL:
    if y not in files:
        cov_rows.append({"year": y, "source": "missing"}); continue
    ys = storms_all[storms_all.year == y]
    _, meta = op.scan_eaglei(y, files[y], set(), list(zip(ys.win_start, ys.win_end)))   # stats only
    seen = set(meta["fips_seen"]) & lower48
    cov_rows.append({"year": y, "source": src[y], "first_time": meta["first_time"], "last_time": meta["last_time"],
                     "rows_M": round(meta["rows"] / 1e6, 1), "lower48_counties_reporting": len(seen),
                     "customer_weighted_cov": round(den_l48.loc[den_l48.fips.isin(seen), "customers"].sum()
                                                    / den_l48.customers.sum(), 3)})
coverage = pd.DataFrame(cov_rows).set_index("year")

ch_path = FS_DIR / "coverage_history.csv" if (FS_DIR / "coverage_history.csv").exists() else RAW / "eaglei/coverage_history.csv"
ch = pd.read_csv(ch_path)
ch["year"] = pd.to_datetime(ch.year, format="%m/%d/%y").dt.year
ch_us = ch.groupby("year").apply(lambda d: d.max_covered.sum() / d.total_customers.sum(), include_groups=False)
coverage["coverage_history_us"] = ch_us.round(3)
coverage
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 3.6))
cv = coverage.dropna(subset=["customer_weighted_cov"])
ax.bar(cv.index, cv.customer_weighted_cov, color=BLUE, width=0.62, edgecolor=SURFACE, linewidth=2)
for yv, v in cv.customer_weighted_cov.items():
    ax.text(yv, v + 0.015, f"{v:.0%}", ha="center", fontsize=8, color=INK2)
ax.set_ylim(0, 1.08); ax.set_xticks(list(YEARS_ALL))
ax.set_ylabel("share of US customers in counties\nthat appear in EAGLE-I that year")
ax.set_title("EAGLE-I county coverage is lower before 2017 (2014 file starts in November)", loc="left")
fig.savefig(FIG / "p2_eaglei_coverage_by_year.png"); plt.show()
""")

md(r"""
### 2.2 Labels for the expanded storm set (2014–2025)

The cleaning rules are the same as in Part 1 and Milestone 1:
- track trimmed to fixes ≥ 34 kt, counties within 300 km;
- blank EAGLE-I rows dropped;
- doubled readings replaced;
- MCC customer totals, with a Census-population fallback where MCC is implausible or missing;
- Connecticut mapped to its legacy counties.
""")

code(r"""
pairs_all = op.build_pairs(storms_all, fixes, counties, min_kt=34)
lab, meta_all, fips_seen = make_labels(storms_all, pairs_all, files)
clean_stats = dict(lab.attrs)          # merge() drops attrs
lab = lab.merge(counties[["fips", "cx", "cy"]], on="fips")
lab["eaglei_source"] = lab.year.map(src).fillna("missing")
print(f"blank rows dropped: {clean_stats['n_blank_dropped']:,}; doubled readings fixed: {clean_stats['n_doubled_fixed']:,}")
print(pd.crosstab(lab.year, lab.label_status, margins=True).to_string())
""")

code(r"""
by_storm = (lab.groupby("storm_id", sort=False)
              .agg(name=("name", "first"), year=("year", "first"), landfall_vmax_kt=("landfall_vmax_kt", "first"),
                   eaglei=("eaglei_source", "first"), pairs=("fips", "size"),
                   observed=("label_status", lambda s: (s == "observed").mean()),
                   truncated=("window_truncated", "any")))
by_storm["labels"] = np.where(by_storm.observed > 0, "yes", "no EAGLE-I data")
by_storm.loc[by_storm.truncated, "labels"] = "window truncated"
by_storm.round(2)
""")

md(r"""
### 2.3 Sentinel-2 availability before each landfall (Earth Engine)

For every county–storm pair, count the Sentinel-2 scenes that intersect the county in the 60 days before landfall, both in total and with granule-level `CLOUDY_PIXEL_PERCENTAGE` < 20 %.

* Landfalls from about **June 2017** on use `COPERNICUS/S2_SR_HARMONIZED` (L2A surface reflectance). In Earth Engine it starts on 2017-03-28.
* Earlier landfalls fall back to `COPERNICUS/S2_HARMONIZED` (L1C top-of-atmosphere). Sentinel-2A launched in June 2015, and Sentinel-2B only in March 2017, so 2015–2016 has one satellite and about a 10-day revisit.

The same request also returns per-county NDVI summaries from a cloud-masked median composite at 200 m: mean NDVI, the share of pixels with NDVI > 0.6 (dense vegetation or trees) and with NDVI < 0.2 (built-up, bare or water), plus the share of valid pixels. These feed the tabular baseline that uses NDVI. Results are cached per storm in `data/processed/s2_cache/`.
""")

code(r"""
ee.Initialize(project=EE_PROJECT)
S2_CACHE = PROC / "s2_cache"; S2_CACHE.mkdir(exist_ok=True)
L2A_START = pd.Timestamp("2017-03-28")

def mask_l2a(img):
    scl = img.select("SCL")
    return img.updateMask(scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11)))

def mask_l1c(img):
    qa = img.select("QA60")
    return img.updateMask(qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0)))

def s2_storm(sid):
    out = S2_CACHE / f"{sid}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    s = storms_all.loc[sid]
    t1 = s.landfall_time.normalize(); t0 = t1 - pd.Timedelta(days=60)
    product = "L2A" if t0 >= L2A_START else "L1C"
    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED" if product == "L2A" else "COPERNICUS/S2_HARMONIZED")
    col = col.filterDate(t0.strftime("%Y-%m-%d"), t1.strftime("%Y-%m-%d"))
    geo = counties[counties.fips.isin(pairs_all.loc[pairs_all.storm_id == sid, "fips"])].to_crs("EPSG:4326")
    geo = geo.assign(geometry=geo.geometry.simplify(0.01))[["fips", "geometry"]]
    fc = ee.FeatureCollection(json.loads(geo.to_json()))

    def count(f):
        c = col.filterBounds(f.geometry())
        return f.set({"n_scenes": c.size(), "n_clear20": c.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20)).size()})
    cnt = fc.map(count).select(["fips", "n_scenes", "n_clear20"], None, False).getInfo()
    df = pd.DataFrame([f["properties"] for f in cnt["features"]])

    sub = col.filterBounds(fc.geometry()).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
    if sub.size().getInfo() > 0:
        comp = sub.map(mask_l2a if product == "L2A" else mask_l1c).median()
        ndvi = comp.normalizedDifference(["B8", "B4"]).rename("ndvi")
        stack = (ndvi.addBands(ndvi.gt(0.6).rename("veg_frac")).addBands(ndvi.lt(0.2).rename("low_frac"))
                     .addBands(ndvi.mask().gt(0).rename("valid_frac").unmask(0)))
        red = stack.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=200, tileScale=4).getInfo()
        nd = pd.DataFrame([f["properties"] for f in red["features"]]).rename(columns={"ndvi": "ndvi_mean"})
        df = df.merge(nd[["fips", "ndvi_mean", "veg_frac", "low_frac", "valid_frac"]], on="fips", how="left")
    df.insert(0, "storm_id", sid); df["s2_product"] = product
    df.to_parquet(out, index=False)
    return df

t0 = time.time()
with ThreadPoolExecutor(max_workers=6) as ex:
    s2 = pd.concat(list(ex.map(s2_storm, storms_all.index)), ignore_index=True)
print(f"Sentinel-2 checks for {s2.storm_id.nunique()} storms / {len(s2):,} pairs in {time.time() - t0:.0f}s")
""")

code(r"""
S2_PASS = 0.90   # storm passes if >= 90% of its counties have >= 1 clear (<20% cloud) scene
s2_storm_tbl = (s2.groupby("storm_id")
                  .agg(product=("s2_product", "first"), scenes_median=("n_scenes", "median"),
                       clear_median=("n_clear20", "median"),
                       share_with_clear=("n_clear20", lambda s: (s >= 1).mean()),
                       share_no_scene=("n_scenes", lambda s: (s == 0).mean()))
                  .join(storms_all[["name", "year", "landfall_time"]]))
s2_storm_tbl["s2_status"] = np.select(
    [s2_storm_tbl.scenes_median == 0, s2_storm_tbl.share_with_clear >= S2_PASS],
    ["DROP: no Sentinel-2 before landfall", "pass"], "FLAG: <90% of counties have a clear pass")
s2_storm_tbl.loc[(s2_storm_tbl.s2_status == "pass") & (s2_storm_tbl["product"] == "L1C"), "s2_status"] = "pass (L1C only, 1 satellite)"
s2_storm_tbl = s2_storm_tbl.sort_values("landfall_time")
print(s2_storm_tbl.s2_status.value_counts().to_string())
s2_storm_tbl[["name", "year", "product", "scenes_median", "clear_median", "share_with_clear", "s2_status"]].round(2)
""")

code(r"""
t = s2_storm_tbl
fig, ax = plt.subplots(figsize=(11, 3.8))
x = np.arange(len(t))
colors = np.where(t.s2_status.str.startswith("pass"), BLUE, np.where(t.s2_status.str.startswith("FLAG"), ORANGE, MUTED))
ax.bar(x, t.share_with_clear, color=colors, width=0.75, edgecolor=SURFACE, linewidth=1)
ax.axhline(S2_PASS, color=INK2, linewidth=0.8, linestyle="--")
ax.text(-0.6, S2_PASS - 0.06, "90% pass line", ha="left", fontsize=8, color=INK2)
ax.set_xticks(x, [f"{n} {y}" for n, y in zip(t.name, t.year)], rotation=70, fontsize=7.5)
ax.set_ylabel("share of counties with ≥1\nclear (<20% cloud) S2 scene")
ax.set_ylim(0, 1.1); ax.grid(axis="x", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="pass"), Patch(color=ORANGE, label="flag (<90%)"),
                   Patch(color=MUTED, label="drop (no Sentinel-2 yet)")], loc="lower right", ncol=3, fontsize=8)
ax.set_title("Sentinel-2 clear-sky availability in the 60 days before landfall", loc="left")
fig.savefig(FIG / "p2_s2_availability.png"); plt.show()
""")

md(r"""
### 2.4 Estimated image patches: 256 × 256 px at 10 m (2.56 km tiles)

Each county is tiled with a fixed 2.56 km grid in the CONUS Albers projection. A tile is kept if it touches a **Census 2020 urban area** or a **TIGER 2022 primary or secondary road**. That is a stand-in for the populated areas where the power grid runs. Patches are counted, not downloaded. The same county gets the same tiles for every storm; only the imagery date changes.
""")

code(r"""
TILE = 2560
PATCH_CACHE = PROC / "patch_counts.parquet"
study_fips = sorted(set(lab.fips))
if PATCH_CACHE.exists() and set(pd.read_parquet(PATCH_CACHE).fips) >= set(study_fips):
    patches = pd.read_parquet(PATCH_CACHE)
else:
    uac = gpd.read_file(op.download("https://www2.census.gov/geo/tiger/TIGER2020/UAC/tl_2020_us_uac20.zip",
                                    RAW / "census/tl_2020_us_uac20.zip")).to_crs(op.CRS_M)
    states_fp = sorted({f[:2] for f in study_fips})
    roads = pd.concat([gpd.read_file(op.download(
        f"https://www2.census.gov/geo/tiger/TIGER2022/PRISECROADS/tl_2022_{st}_prisecroads.zip",
        RAW / f"census/roads/tl_2022_{st}_prisecroads.zip")) for st in states_fp]).to_crs(op.CRS_M)
    road_tree, urb_tree = shapely.STRtree(roads.geometry.values), shapely.STRtree(uac.geometry.values)
    recs = []
    for fips, geom in counties.loc[counties.fips.isin(study_fips), ["fips", "geometry"]].itertuples(index=False):
        x0, y0, x1, y1 = geom.bounds
        xs = np.arange(np.floor(x0 / TILE) * TILE, x1, TILE); ys = np.arange(np.floor(y0 / TILE) * TILE, y1, TILE)
        X, Y = [a.ravel() for a in np.meshgrid(xs, ys)]
        boxes = shapely.box(X, Y, X + TILE, Y + TILE)
        boxes = boxes[shapely.intersects(geom, boxes)]
        road = np.zeros(len(boxes), bool); road[np.unique(road_tree.query(boxes, predicate="intersects")[0])] = True
        urb = np.zeros(len(boxes), bool); urb[np.unique(urb_tree.query(boxes, predicate="intersects")[0])] = True
        recs.append({"fips": fips, "tiles_all": len(boxes), "tiles_urban": int(urb.sum()),
                     "tiles_road_or_urban": int((road | urb).sum())})
    patches = pd.DataFrame(recs)
    patches.to_parquet(PATCH_CACHE, index=False)
patches.describe().round(1)
""")

md(r"""
## Part 3 — Is it enough?

### 3.1 Modeling set and features

**Storms** must have EAGLE-I labels, an untruncated window, and at least a FLAG-level Sentinel-2 status (so not DROP). The same storm set is used for both feature sets so the curves can be compared.

**Pairs** must have a label status of `observed` or `likely_zero`. The target is `peak_frac` clipped to [0, 1].

* **A — storm features** (hazard at the county, plus basic exposure):
  - distance to the trimmed track, and signed distance (positive = right of track);
  - wind, pressure and 34/50/64-kt wind radii interpolated at the closest point;
  - indicators for being inside those radii;
  - forward speed;
  - storm and landfall intensity;
  - distance to landfall;
  - log customers and log population density.
* **B — A + Sentinel-2/NDVI summaries**: mean NDVI, the share of pixels with NDVI > 0.6, the share with NDVI < 0.2, and the share of valid pixels.

**Model.** XGBoost (300 trees, depth 4, learning rate 0.05) trained on `log10(peak_frac + 0.001)` and transformed back for scoring. That target gives sensible rankings and median-like predictions, which suit MAE. For each held-out storm the scores are **MAE** and **Spearman ρ** on `peak_frac`.
""")

code(r"""
model_storms = by_storm[(by_storm.labels == "yes")].index.intersection(
    s2_storm_tbl[~s2_storm_tbl.s2_status.str.startswith("DROP")].index)
d = lab[lab.storm_id.isin(model_storms) & lab.label_status.isin(USABLE) & ~lab.window_truncated].copy()
d = d.merge(s2.drop(columns=["s2_product"]), on=["storm_id", "fips"], how="left")
d["y"] = d.peak_frac.clip(0, 1)
d["signed_dist_km"] = d.side * d.dist_km
for r in ("r34", "r50", "r64"):
    d[f"in_{r}"] = (d.dist_km <= d[f"{r}_max_near"]).astype(float)
d["log_customers"] = np.log10(d.customers)
d["log_pop_density"] = np.log10(d["pop"] / (d.ALAND / 1e6) + 1)

FEAT_A = ["dist_km", "signed_dist_km", "speed_kmh", "vmax_kt_near", "pmin_mb_near", "r34_max_near", "r50_max_near",
          "r64_max_near", "in_r34", "in_r50", "in_r64", "track_vmax_kt", "landfall_vmax_kt", "landfall_pmin_mb",
          "dist_landfall_km", "log_customers", "log_pop_density"]
FEAT_B = FEAT_A + ["ndvi_mean", "veg_frac", "low_frac", "valid_frac"]
HAS_NDVI = d[FEAT_B[-4:]].notna().all(axis=1).mean() > 0.9
storm_ids = np.array(sorted(d.storm_id.unique()))
print(f"modeling set: {len(storm_ids)} storms, {len(d):,} pairs; NDVI available for {d.ndvi_mean.notna().mean():.0%} of pairs")
d.groupby("year").agg(storms=("storm_id", "nunique"), pairs=("fips", "size"), severe=("y", lambda s: int((s > SEVERE).sum())))
""")

code(r"""
XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, tree_method="hist", n_jobs=1)
EPS = 1e-3

def fit_predict(train, test, feats, seed=0):
    m = xgb.XGBRegressor(**XGB_PARAMS, random_state=seed)
    m.fit(train[feats], np.log10(train.y + EPS))
    return np.clip(10 ** m.predict(test[feats]) - EPS, 0, 1)

def score(test, pred, train_median):
    rho = spearmanr(test.y, pred).statistic if test.y.nunique() > 1 and len(test) >= 5 else np.nan
    return {"mae": np.abs(test.y - pred).mean(), "spearman": rho,
            "mae_median_baseline": np.abs(test.y - train_median).mean()}

def one_run(held, k, draw, feats, feat_name):
    others = storm_ids[storm_ids != held]
    rng = np.random.default_rng(zlib.crc32(f"{held}-{k}-{draw}".encode()))
    train_ids = others if k >= len(others) else rng.choice(others, k, replace=False)
    train, test = d[d.storm_id.isin(train_ids)], d[d.storm_id == held]
    pred = fit_predict(train, test, feats, seed=draw)
    return {"held_out": held, "k": min(k, len(others)), "draw": draw, "features": feat_name,
            "n_test": len(test), **score(test, pred, train.y.median())}

N_DRAWS = 5
K_GRID = list(range(10, len(storm_ids) - 1, 5)) + [len(storm_ids) - 1]
LC_CACHE = PROC / f"learning_curve_{len(storm_ids)}storms.parquet"

def learning_curve(feats, name):
    tasks = [(h, k, r) for h in storm_ids for k in K_GRID for r in range(N_DRAWS if k < len(storm_ids) - 1 else 1)]
    res = Parallel(n_jobs=8)(delayed(one_run)(h, k, r, feats, name) for h, k, r in tasks)
    return pd.DataFrame(res)

if LC_CACHE.exists():
    lc = pd.read_parquet(LC_CACHE)
else:
    t0 = time.time()
    lc = learning_curve(FEAT_A, "A: storm features")
    if HAS_NDVI:
        lc = pd.concat([lc, learning_curve(FEAT_B, "B: storm + NDVI")], ignore_index=True)
    lc.to_parquet(LC_CACHE, index=False)
    print(f"{len(lc):,} fits in {time.time() - t0:.0f}s")
print("k grid:", K_GRID, "| draws per k:", N_DRAWS, "| feature sets:", lc.features.unique().tolist())
""")

code(r"""
# Curve point = mean over held-out storms (each storm averaged over draws first).
# Error bar = within-storm 95% CI (Cousineau-Morey): each held-out storm's own mean across k is removed
# before taking the SE, because storm difficulty (Irma vs. Fay) is shared by every k and would otherwise
# swamp the trend. The paired test in the next cell is the formal check.
per_storm = lc.groupby(["features", "k", "held_out"])[["mae", "spearman", "mae_median_baseline"]].mean().reset_index()
n_k = per_storm.k.nunique()
for m in ("mae", "spearman"):
    g = per_storm.groupby(["features", "held_out"])[m]
    per_storm[m + "_w"] = per_storm[m] - g.transform("mean") + per_storm.groupby("features")[m].transform("mean")
cm = np.sqrt(n_k / (n_k - 1))
curve = per_storm.groupby(["features", "k"]).agg(
    mae=("mae", "mean"), mae_se=("mae_w", lambda s: cm * s.std() / np.sqrt(s.count())),
    rho=("spearman", "mean"), rho_se=("spearman_w", lambda s: cm * s.std() / np.sqrt(s.count())),
    baseline_mae=("mae_median_baseline", "mean")).reset_index()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3))
for (name, g), c in zip(curve.groupby("features"), [BLUE, ORANGE]):
    a1.errorbar(g.k, g.mae, yerr=1.96 * g.mae_se, color=c, marker="o", ms=5, lw=2, capsize=3, label=name)
    a2.errorbar(g.k, g.rho, yerr=1.96 * g.rho_se, color=c, marker="o", ms=5, lw=2, capsize=3, label=name)
a1.plot(curve.k.unique(), curve.groupby("k").baseline_mae.mean(), color=MUTED, ls="--", lw=1.2,
        label="predict training median")
a1.set_xlabel("number of training storms"); a1.set_ylabel("MAE on peak_frac (held-out storm)")
a2.set_xlabel("number of training storms"); a2.set_ylabel("Spearman ρ (held-out storm)")
a1.set_title("Mean absolute error", loc="left"); a2.set_title("Rank correlation", loc="left")
a1.legend(fontsize=8); a2.legend(fontsize=8, loc="lower right")
fig.suptitle(f"Learning curves, leave-one-storm-out ({len(storm_ids)} storms; mean ± within-storm 95% CI)",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "p3_learning_curve.png"); plt.show()
curve.round(4)
""")

code(r"""
# Is the curve still dropping? Paired comparison on the same held-out storms: all training storms vs. 10 fewer.
def still_dropping(name, metric):
    ps = per_storm[per_storm.features == name].pivot(index="held_out", columns="k", values=metric)
    kmax = ps.columns.max(); kprev = max(k for k in ps.columns if k <= kmax - 10)
    diff = ps[kmax] - ps[kprev]
    se = diff.std() / np.sqrt(diff.count())
    return {"features": name, "metric": metric, "k_from": kprev, "k_to": kmax,
            "mean_change": diff.mean(), "ci95_low": diff.mean() - 1.96 * se, "ci95_high": diff.mean() + 1.96 * se,
            "rel_change_pct": 100 * diff.mean() / ps[kprev].mean()}
trend = pd.DataFrame([still_dropping(n, m) for n in lc.features.unique() for m in ("mae", "spearman")])
trend.round(4)
""")

md(r"""
### 3.2 Error for each held-out storm (trained on all other storms)
""")

code(r"""
full = per_storm[per_storm.k == per_storm.k.max()].merge(
    storms_all[["name", "year", "landfall_vmax_kt"]], left_on="held_out", right_index=True)
sev = d.groupby("storm_id").y.apply(lambda s: int((s > SEVERE).sum())).rename("n_severe")
full = full.merge(sev, left_on="held_out", right_index=True)
fa = full[full.features == full.features.iloc[0]].sort_values("mae")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 9), sharey=True)
yy = np.arange(len(fa))
cols = [BLUE_RAMP[min(6, int(v // 20))] for v in fa.landfall_vmax_kt]
a1.barh(yy, fa.mae, color=cols, edgecolor=SURFACE, height=0.75)
a1.scatter(fa.mae_median_baseline, yy, marker="|", s=80, color=INK, label="predict training median", zorder=3)
a1.set_yticks(yy, [f"{n} {y} ({int(v)} kt)" for n, y, v in zip(fa.name, fa.year, fa.landfall_vmax_kt)], fontsize=8)
a1.set_xlabel("MAE on peak_frac"); a1.set_title("MAE by held-out storm", loc="left"); a1.legend(fontsize=8, loc="lower right")
a2.barh(yy, fa.spearman, color=cols, edgecolor=SURFACE, height=0.75)
a2.axvline(0, color=AXIS, lw=0.8)
a2.set_xlabel("Spearman ρ"); a2.set_title("Rank correlation by held-out storm", loc="left")
for a in (a1, a2):
    a.grid(axis="y", visible=False)
fig.suptitle(f"{fa.features.iloc[0]}: per-storm leave-one-out error (bar shade = landfall intensity)",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "p3_per_storm_error.png"); plt.show()

print(f"MAE across held-out storms: median {fa.mae.median():.3f}, IQR {fa.mae.quantile(.25):.3f}-{fa.mae.quantile(.75):.3f}, "
      f"max {fa.mae.max():.3f} ({fa.loc[fa.mae.idxmax(), 'name']})")
print(f"Spearman across held-out storms: median {fa.spearman.median():.2f}, IQR {fa.spearman.quantile(.25):.2f}-"
      f"{fa.spearman.quantile(.75):.2f}, min {fa.spearman.min():.2f} ({fa.loc[fa.spearman.idxmin(), 'name']})")
print(f"Correlation of per-storm MAE with landfall intensity: "
      f"{spearmanr(fa.mae, fa.landfall_vmax_kt).statistic:.2f}; with n_severe: {spearmanr(fa.mae, fa.n_severe).statistic:.2f}")
full.pivot_table(index=["name", "year"], columns="features", values=["mae", "spearman"]).round(3)
""")

md(r"""
### 3.3 Label balance
""")

code(r"""
sev_by = (d.groupby("storm_id").agg(name=("name", "first"), year=("year", "first"), pairs=("y", "size"),
                                    severe=("y", lambda s: int((s > SEVERE).sum())))
            .sort_values("severe", ascending=False))
sev_by["cum_share"] = sev_by.severe.cumsum() / sev_by.severe.sum()
top3 = sev_by.severe.head(3).sum() / sev_by.severe.sum()
n_half = int((sev_by.cum_share < 0.5).sum() + 1)
n_ge10 = int((sev_by.severe >= 10).sum())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.5]})
nz = d.y[d.y > 0]
a1.hist(np.log10(nz), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
a1.axvline(np.log10(SEVERE), color=ORANGE, lw=1.5)
a1.text(np.log10(SEVERE) + 0.05, a1.get_ylim()[1] * 0.9, f"severe > {SEVERE:.0%}\n{(d.y > SEVERE).sum():,} pairs "
        f"({(d.y > SEVERE).mean():.1%})", fontsize=8.5, color=INK2, va="top")
a1.set_xlabel("log₁₀ peak_frac (nonzero pairs)"); a1.set_ylabel("pairs")
a1.set_title(f"Cleaned label: {(d.y == 0).mean():.1%} zeros, median {d.y.median():.3f}", loc="left")
x = np.arange(len(sev_by))
a2.bar(x, sev_by.severe, color=BLUE, edgecolor=SURFACE, width=0.8)
a2.set_xticks(x, [f"{n} {y}" for n, y in zip(sev_by.name, sev_by.year)], rotation=75, fontsize=7.5)
a2.set_ylabel(f"pairs with peak_frac > {SEVERE:.0%}"); a2.grid(axis="x", visible=False)
a2.set_title(f"Top 3 storms hold {top3:.0%} of severe pairs; {n_half} storms hold half", loc="left")
fig.tight_layout(); fig.savefig(FIG / "p3_label_balance.png"); plt.show()
print(f"storms with >= 10 severe pairs: {n_ge10} of {len(sev_by)}; storms with 0 severe pairs: {(sev_by.severe == 0).sum()}")
sev_by.head(12)
""")

md(r"""
## 4. Summary numbers (used in `data_sufficiency.md`)
""")

code(r"""
d_p = d.merge(patches, on="fips", how="left")
summary = {
    "storms_selected_2014_2025": int(len(storms_all)),
    "storms_with_labels": int((by_storm.labels == "yes").sum()),
    "storms_no_eaglei": by_storm.loc[by_storm.labels == "no EAGLE-I data", "name"].tolist(),
    "storms_truncated": by_storm.loc[by_storm.labels == "window truncated", "name"].tolist(),
    "s2_status_counts": s2_storm_tbl.s2_status.value_counts().to_dict(),
    "s2_dropped": s2_storm_tbl.loc[s2_storm_tbl.s2_status.str.startswith("DROP"), "name"].tolist(),
    "s2_flagged": s2_storm_tbl.loc[s2_storm_tbl.s2_status.str.startswith("FLAG"), "name"].tolist(),
    "modeling_storms": int(len(storm_ids)), "modeling_pairs": int(len(d)),
    "modeling_distinct_counties": int(d.fips.nunique()),
    "modeling_pairs_pop_fallback": int((d.customers_source != "MCC").sum()),
    "modeling_pairs_peak_frac_gt1": int((d.peak_frac > 1).sum()),
    "modeling_storms_l1c_only": s2_storm_tbl.loc[s2_storm_tbl.index.isin(storm_ids) & (s2_storm_tbl["product"] == "L1C"), "name"].tolist(),
    "severe_pairs_2024": int(d.loc[d.year == 2024, "y"].gt(SEVERE).sum()),
    "severe_pairs_l1c_storms": int(d.loc[d.storm_id.isin(s2_storm_tbl.index[s2_storm_tbl["product"] == "L1C"]), "y"].gt(SEVERE).sum()),
    "per_storm_mae_median_iqr": [round(float(fa.mae.median()), 3), round(float(fa.mae.quantile(.25)), 3), round(float(fa.mae.quantile(.75)), 3)],
    "per_storm_rho_median_iqr": [round(float(fa.spearman.median()), 2), round(float(fa.spearman.quantile(.25)), 2), round(float(fa.spearman.quantile(.75)), 2)],
    "modeling_pairs_gt1": int((d.y > .01).sum()), "modeling_pairs_gt5": int((d.y > .05).sum()),
    "modeling_pairs_gt20": int((d.y > .20).sum()),
    "severe_top3_share": round(float(top3), 3), "storms_with_ge10_severe": n_ge10,
    "patches_per_pair_median": float(d_p.tiles_road_or_urban.median()),
    "patches_per_pair_p10_p90": [float(d_p.tiles_road_or_urban.quantile(.1)), float(d_p.tiles_road_or_urban.quantile(.9))],
    "patches_total_road_or_urban": int(d_p.tiles_road_or_urban.sum()),
    "patches_total_urban_only": int(d_p.tiles_urban.sum()),
    "patches_total_all_tiles": int(d_p.tiles_all.sum()),
    "patches_total_cap64": int(d_p.tiles_road_or_urban.clip(upper=64).sum()),
    "pairs_trim_before_after_2017_2022": [int(trim.before.sum()), int(trim.after.sum())],
    "lc_trend": trend.round(4).to_dict("records"),
    "lc_full": curve[curve.k == curve.k.max()].round(4).to_dict("records"),
    "lc_k10": curve[curve.k == curve.k.min()].round(4).to_dict("records"),
    "eaglei_sources": {int(k): v for k, v in src.items()},
}
(PROC / "data_sufficiency_summary.json").write_text(json.dumps(summary, indent=1, default=str))
for k, v in summary.items():
    print(f"{k:34s} {v}")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "stat4243-m1", "display_name": "Python (stat4243-m1)", "language": "python"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
