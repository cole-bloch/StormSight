"""Builds milestone1.ipynb from the cell list below."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# STAT 4243 — Milestone 1: Hurricane power-outage data

**Goal of the project.** Predict county-level power-outage severity from pre-storm data for US-landfalling Atlantic tropical cyclones.

**Scope.** Atlantic storms with a US (lower-48) landfall at tropical-storm strength or stronger (status TS/HU, ≥ 34 kt), 2017–2022.
**Unit of analysis.** County × storm pair.

**This notebook covers four things:**
1. Downloading and parsing the data: HURDAT2 tracks, Census county boundaries, EAGLE-I outages, and a Sentinel-2 preview.
2. Building the label: peak fraction of customers out in each county during each storm.
3. Visualizing the data.
4. A summary table for the Data Description section.

All times are UTC.
""")

code(r"""
import io, re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.compute as pc
import requests
from bs4 import BeautifulSoup
from shapely.geometry import LineString, Point

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

ROOT = Path.cwd()
RAW, PROC, FIG = ROOT / "data/raw", ROOT / "data/processed", ROOT / "figures"
for d in (RAW / "hurdat2", RAW / "census", RAW / "eaglei", PROC, FIG):
    d.mkdir(parents=True, exist_ok=True)

YEARS = range(2017, 2023)
MIN_KT = 34                      # tropical-storm strength
BUFFER_KM = 300                  # county centroid -> track distance for inclusion
WIN_BEFORE, WIN_AFTER = pd.Timedelta(days=1), pd.Timedelta(days=7)
CRS_M = "EPSG:5070"              # CONUS Albers equal-area, metres
EE_PROJECT = "cole-stat4243"

# Chart styling (light surface, recessive axes, one sequential blue ramp)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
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

def download(url, dest):
    # Download url to dest unless it is already cached.
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"cached: {dest.relative_to(ROOT)}")
        return dest
    print(f"downloading {url}")
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    dest.write_bytes(r.content)
    print(f"saved {dest.relative_to(ROOT)} ({len(r.content)/1e6:.1f} MB)")
    return dest
""")

md(r"""
## 1. HURDAT2 storm tracks (NOAA NHC)

The NHC directory listing has many revisions of the Atlantic file, and their date suffixes are inconsistent (MMDDYY or MMDDYYYY). The code picks the newest one by last season covered, then by revision date.
""")

code(r"""
HURDAT_INDEX = "https://www.nhc.noaa.gov/data/hurdat/"

def revision_key(fname):
    m = re.match(r"hurdat2-1851-(\d{4})-(\d{6,8})\.txt$", fname)
    if not m:
        return None
    end_year, stamp = int(m.group(1)), m.group(2)
    fmt = "%m%d%y" if len(stamp) == 6 else "%m%d%Y"
    try:
        return (end_year, pd.to_datetime(stamp, format=fmt))
    except ValueError:
        return None

html = requests.get(HURDAT_INDEX, timeout=60).text
links = {a["href"].split("/")[-1] for a in BeautifulSoup(html, "html.parser").find_all("a", href=True)}
candidates = {f: revision_key(f) for f in links if revision_key(f)}
latest = max(candidates, key=candidates.get)
print(f"{len(candidates)} Atlantic HURDAT2 revisions listed; latest = {latest}")
hurdat_path = download(HURDAT_INDEX + latest, RAW / "hurdat2" / latest)
""")

code(r"""
def parse_hurdat2(path):
    # Parse HURDAT2 into one row per track fix; malformed lines are counted and skipped.
    rows, n_bad = [], 0
    storm_id = name = None
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if re.fullmatch(r"AL\d{6}", parts[0]):                     # header line
            storm_id, name = parts[0], parts[1]
            continue
        try:
            date, hhmm, rec, status, lat, lon, vmax, pmin = parts[:8]
            lat_v = float(lat[:-1]) * (1 if lat[-1] == "N" else -1)
            lon_v = float(lon[:-1]) * (-1 if lon[-1] == "W" else 1)
            rows.append((storm_id, name,
                         datetime.strptime(date + hhmm.zfill(4), "%Y%m%d%H%M"),
                         rec, status, lat_v, lon_v, int(vmax), int(pmin)))
        except (ValueError, IndexError):
            n_bad += 1
    df = pd.DataFrame(rows, columns=["storm_id", "name", "time", "record_id", "status",
                                     "lat", "lon", "vmax_kt", "pmin_mb"])
    df = df[df.storm_id.notna()]
    df["vmax_kt"] = df.vmax_kt.where(df.vmax_kt >= 0).astype("Int64")   # -99 = missing
    df["pmin_mb"] = df.pmin_mb.where(df.pmin_mb > 0).astype("Int64")    # -999 = missing
    return df, n_bad

hurdat, n_bad = parse_hurdat2(hurdat_path)
print(f"{len(hurdat):,} track fixes, {hurdat.storm_id.nunique():,} storms, "
      f"{hurdat.time.min():%Y}–{hurdat.time.max():%Y}; skipped {n_bad} malformed lines")
hurdat.tail()
""")

md(r"""
## 2. US county boundaries (Census cartographic boundary file, 2022, 1:500k)

Only the lower 48 states and DC are kept.
""")

code(r"""
CENSUS_URL = "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_500k.zip"
county_zip = download(CENSUS_URL, RAW / "census" / "cb_2022_us_county_500k.zip")

NON_CONUS = {"02", "15", "60", "66", "69", "72", "78"}
counties = gpd.read_file(county_zip)
counties = counties[~counties.STATEFP.isin(NON_CONUS)].to_crs(CRS_M).reset_index(drop=True)
counties = counties[["GEOID", "NAME", "STUSPS", "STATE_NAME", "ALAND", "geometry"]].rename(
    columns={"GEOID": "fips", "NAME": "county", "STUSPS": "state"})
counties["centroid"] = counties.geometry.centroid
states = counties.dissolve(by="state")[["geometry"]]
print(f"{len(counties):,} lower-48 counties (+DC) in {counties.state.nunique()} states")
counties.drop(columns=["geometry", "centroid"]).head()
""")

md(r"""
## 3. Storm selection: US landfalls 2017–2022 at ≥ 34 kt

A landfall counts if it meets all of these:
- it is a HURDAT2 `L` record,
- its status is `TS` or `HU` and its wind is ≥ 34 kt,
- it is within 25 km of a lower-48 county polygon.

The 25 km test drops landfalls in Cuba, Mexico and the Bahamas. Each storm's reference time is its **first** qualifying US landfall. The label window runs from 1 day before to 7 days after that time.
""")

code(r"""
fixes = gpd.GeoDataFrame(hurdat, geometry=gpd.points_from_xy(hurdat.lon, hurdat.lat), crs="EPSG:4326").to_crs(CRS_M)

lf = fixes[(fixes.record_id == "L") & fixes.time.dt.year.isin(YEARS)
           & fixes.status.isin(["TS", "HU"]) & (fixes.vmax_kt >= MIN_KT)]
lf = gpd.sjoin_nearest(lf, counties[["fips", "state", "geometry"]], how="left",
                       distance_col="dist_to_us_m")
lf = lf[lf.dist_to_us_m <= 25_000].sort_values("time")

storms = (lf.groupby("storm_id")
            .agg(name=("name", "first"), landfall_time=("time", "first"),
                 landfall_state=("state", "first"), landfall_vmax_kt=("vmax_kt", "first"),
                 landfall_pmin_mb=("pmin_mb", "first"), n_us_landfalls=("time", "size"))
            .sort_values("landfall_time"))
storms["name"] = storms.name.str.title()
storms["year"] = storms.landfall_time.dt.year
storms["win_start"] = storms.landfall_time - WIN_BEFORE
storms["win_end"] = storms.landfall_time + WIN_AFTER
storms["lifetime_vmax_kt"] = hurdat.groupby("storm_id").vmax_kt.max().reindex(storms.index)

# Track segment inside each storm's label window (used for county selection and distance)
def window_track(sid):
    s = storms.loc[sid]
    seg = fixes[(fixes.storm_id == sid) & fixes.time.between(s.win_start, s.win_end)].sort_values("time")
    return seg

storms["window_vmax_kt"] = [window_track(s).vmax_kt.max() for s in storms.index]
storms["track_window"] = [LineString(window_track(s).geometry.tolist()) for s in storms.index]
print(f"{len(storms)} storms selected")
storms.drop(columns=["track_window"])
""")

md(r"""
## 4. County × storm pairs (county centroid within 300 km of the window track)
""")

code(r"""
cent = gpd.GeoSeries(counties.centroid.values, crs=CRS_M)
pair_rows = []
for sid, s in storms.iterrows():
    d_km = cent.distance(s.track_window).values / 1000
    for i in np.flatnonzero(d_km <= BUFFER_KM):
        pair_rows.append((sid, counties.fips[i], d_km[i]))

pairs = (pd.DataFrame(pair_rows, columns=["storm_id", "fips", "dist_km"])
           .merge(storms[["name", "year", "landfall_time", "win_start", "win_end",
                          "landfall_vmax_kt", "window_vmax_kt", "lifetime_vmax_kt"]],
                  left_on="storm_id", right_index=True)
           .merge(counties[["fips", "county", "state"]], on="fips"))
storms["n_counties"] = pairs.groupby("storm_id").size()
print(f"{len(pairs):,} county-storm pairs over {pairs.fips.nunique():,} distinct counties")
storms[["name", "landfall_state", "landfall_vmax_kt", "n_counties"]]
""")

md(r"""
## 5. EAGLE-I outage data (ORNL)

These files were downloaded manually from the EAGLE-I figshare record and placed in `data/raw/eaglei/`. First the real files are inspected: their names, headers, sizes and time coverage.
""")

code(r"""
EAGLEI = RAW / "eaglei"
year_files = {int(re.search(r"(\d{4})", p.stem).group(1)): p
              for p in sorted(EAGLEI.glob("eaglei_outages_*.csv"))}
year_files = {y: p for y, p in year_files.items() if y in YEARS}
missing = sorted(set(YEARS) - set(year_files))
assert not missing, f"Missing EAGLE-I files for {missing} in {EAGLEI}"

def last_line(path, nbytes=4096):
    with open(path, "rb") as f:
        f.seek(-nbytes, 2)
        return f.read().decode().strip().splitlines()[-1]

info = []
for y, p in year_files.items():
    with open(p) as f:
        header, first = f.readline().strip(), f.readline().strip()
    info.append({"year": y, "file": p.name, "size_GB": round(p.stat().st_size / 1e9, 2),
                 "header": header, "first_time": first.split(",")[-1],
                 "last_time": last_line(p).split(",")[-1]})
eaglei_files = pd.DataFrame(info).set_index("year")
eaglei_files
""")

code(r"""
# The outage column is "sum" in these releases; fall back to "customers_out" if a file differs.
def outage_col(header):
    cols = header.split(",")
    return next(c for c in ("sum", "customers_out") if c in cols)

OUT_COLS = {y: outage_col(h) for y, h in eaglei_files.header.items()}
file_end = pd.to_datetime(eaglei_files.last_time)
print("outage column per year:", OUT_COLS)
print("\nData end per file:\n" + file_end.to_string())
""")

md(r"""
### Denominators and coverage metadata

* **`MCC.csv`** (Modeled County Customers) gives the total customers per county, which is the denominator for `peak_frac`. It is not in the yearly zip, so it is downloaded from the public EAGLE-I figshare record (no login needed).
* **`coverage_history.csv`** gives the share of customers that EAGLE-I tracked in each state, for 2018–2022.
* **Denominator check.** Some MCC values are clearly wrong: Henderson County, NC has 24 customers and Buena Vista, VA has 1. Many other NC counties are 10–50× too small (Wake County: 46k customers for 1.2M residents), and a few CT/NC/VA counties are missing from MCC. MCC is therefore compared with the Census 2022 county population estimates, which need no API key and include the new CT planning regions. MCC is used when its customers-per-resident ratio is between 0.2 and 2.0. Otherwise the denominator is population × the national median ratio, and `customers_source` records which was used.
""")

code(r"""
mcc_path = download("https://ndownloader.figshare.com/files/42547708", EAGLEI / "MCC.csv")
mcc = pd.read_csv(mcc_path, encoding="utf-8-sig")
mcc = pd.DataFrame({"fips": mcc.County_FIPS.astype(str).str.zfill(5), "customers": mcc.Customers})
print(f"MCC: {len(mcc):,} counties, {mcc.customers.sum()/1e6:.1f} M customers")

cov = pd.read_csv(EAGLEI / "coverage_history.csv")
cov["year"] = pd.to_datetime(cov.year, format="%m/%d/%y").dt.year
print(f"coverage_history: years {sorted(cov.year.unique())}, {cov.state.nunique()} states")
cov.head()
""")

code(r"""
POP_URL = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/counties/totals/co-est2023-alldata.csv"
pop = pd.read_csv(download(POP_URL, RAW / "census" / "co-est2023-alldata.csv"), encoding="latin-1",
                  dtype={"STATE": str, "COUNTY": str})
pop = pop[pop.SUMLEV == 50].assign(fips=lambda d: d.STATE + d.COUNTY)[["fips", "POPESTIMATE2022"]]
pop = pop.rename(columns={"POPESTIMATE2022": "pop2022"})

RATIO_OK = (0.2, 2.0)
denom = pop.merge(mcc.rename(columns={"customers": "customers_mcc"}), on="fips", how="outer")
denom["mcc_per_person"] = denom.customers_mcc / denom.pop2022
median_ratio = denom.mcc_per_person.median()
mcc_ok = denom.mcc_per_person.between(*RATIO_OK)
denom["customers"] = np.where(mcc_ok, denom.customers_mcc, denom.pop2022 * median_ratio)
denom["customers_source"] = np.where(mcc_ok, "MCC", np.where(denom.customers_mcc.isna(), "pop_fallback_missing_mcc",
                                                             "pop_fallback_implausible_mcc"))
print(f"median MCC customers per resident = {median_ratio:.3f}")
print(denom.customers_source.value_counts().to_string())
denom.loc[~mcc_ok & denom.customers_mcc.notna()].sort_values("mcc_per_person").head(10)
""")

md(r"""
### Chunked filter of the outage files (cached to parquet)

The yearly files are about 1 GB each, so each one is streamed in 64 MB blocks with `pyarrow`. A row is kept only if both conditions hold:
- its county is in a study pair for a storm that year, and
- its timestamp falls inside one of that year's storm windows.

The scan also records every county FIPS that shows up anywhere in each year. EAGLE-I has no rows for zero outages, so a county that is missing all year is probably not covered at all.
""")

code(r"""
CACHE = PROC / "eaglei_filtered.parquet"
SEEN_CACHE = PROC / "eaglei_fips_seen_by_year.parquet"

def scan_year(year, path, out_col):
    yr_pairs = pairs[pairs.year == year]
    fips_set = pa.array(sorted(yr_pairs.fips.unique()))
    windows = [(pa.scalar(w0.to_pydatetime(), pa.timestamp("s")), pa.scalar(w1.to_pydatetime(), pa.timestamp("s")))
               for w0, w1 in storms.loc[storms.year == year, ["win_start", "win_end"]].itertuples(index=False)]
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=64 << 20),
        convert_options=pacsv.ConvertOptions(
            include_columns=["fips_code", out_col, "run_start_time"],
            column_types={"fips_code": pa.string(), out_col: pa.float64(),
                          "run_start_time": pa.timestamp("s")}))
    kept, seen, n_rows = [], set(), 0
    for batch in reader:
        n_rows += batch.num_rows
        fips = pc.utf8_lpad(batch["fips_code"], 5, "0")
        seen.update(pc.unique(fips).to_pylist())
        t = batch["run_start_time"]
        in_time = None
        for w0, w1 in windows:
            m = pc.and_(pc.greater_equal(t, w0), pc.less_equal(t, w1))
            in_time = m if in_time is None else pc.or_(in_time, m)
        mask = pc.and_(pc.is_in(fips, value_set=fips_set), in_time)
        if pc.any(mask).as_py():
            kept.append(pa.table({"fips": fips, "customers_out": batch[out_col],
                                  "time": t}).filter(mask))
    out = pa.concat_tables(kept).to_pandas() if kept else pd.DataFrame(columns=["fips", "customers_out", "time"])
    print(f"{year}: scanned {n_rows:,} rows -> kept {len(out):,}; {len(seen):,} distinct FIPS in file")
    return out, pd.DataFrame({"year": year, "fips": sorted(seen)})

if CACHE.exists() and SEEN_CACHE.exists():
    eaglei = pd.read_parquet(CACHE)
    fips_seen = pd.read_parquet(SEEN_CACHE)
    print(f"loaded cache: {len(eaglei):,} rows")
else:
    parts, seen_parts = [], []
    for y, p in year_files.items():
        o, s = scan_year(y, p, OUT_COLS[y])
        parts.append(o); seen_parts.append(s)
    eaglei = pd.concat(parts, ignore_index=True)
    fips_seen = pd.concat(seen_parts, ignore_index=True)
    eaglei.to_parquet(CACHE, index=False)
    fips_seen.to_parquet(SEEN_CACHE, index=False)
    print(f"cached {len(eaglei):,} rows -> {CACHE.relative_to(ROOT)}")

eaglei["year"] = eaglei.time.dt.year
print(eaglei.dtypes.to_string())
eaglei.groupby("year").agg(rows=("fips", "size"), counties=("fips", "nunique"), max_out=("customers_out", "max"))
""")

md(r"""
## 6. Label construction

For each county × storm pair:

| column | definition |
|---|---|
| `peak_customers_out` | the largest EAGLE-I `sum` (customers out) in [landfall − 1 d, landfall + 7 d], after replacing "doubled" snapshots: points 1.9–2.1× **both** neighbors, a utility-feed artifact. `peak_customers_out_raw` keeps the unfiltered max. |
| `customers` | total customers in the county: MCC, or the population-based fallback (see `customers_source`) |
| `peak_frac` | `peak_customers_out / customers` |
| `no_eaglei_rows` | True if there are no EAGLE-I rows in the window. This is ambiguous: it means either zero outage or no coverage, so `peak_frac` is left as NaN. |
| `fips_in_eaglei_year` | True if the county appears anywhere in that year's EAGLE-I file. If it does, a missing window is probably a true zero; if it does not, the county was probably not covered. |
| `window_truncated` | True if the EAGLE-I file ends before the window does |
| `ct_fips_mismatch` | True for Connecticut. The 2022 Census file uses CT planning regions, but EAGLE-I uses the legacy CT county FIPS codes, so the two never join. |
| `state_cov_max_pct` | the share of the state's customers covered by EAGLE-I that year, from `coverage_history`. Missing for 2017. |
""")

code(r"""
# Some EAGLE-I rows have an empty "sum" field; they carry no outage information, so drop them.
n_blank = int(eaglei.customers_out.isna().sum())
print(f"dropping {n_blank:,} EAGLE-I rows with blank customers_out ({n_blank/len(eaglei):.1%})")
win = (eaglei.dropna(subset=["customers_out"]).merge(pairs[["storm_id", "fips", "year", "win_start", "win_end"]], on=["fips", "year"])
             .query("win_start <= time <= win_end").reset_index(drop=True))
win = win.sort_values(["storm_id", "fips", "time"]).reset_index(drop=True)

# Despike: some utility feeds briefly report exactly double, e.g. Miami-Dade during Irma
# 898k -> 1.78M -> 879k, and alternating 809k -> 1.62M -> 808k -> 1.62M -> 812k. A snapshot
# that is 1.9-2.1x BOTH neighbours is replaced by the larger neighbour; real peaks are untouched.
g = win.groupby(["storm_id", "fips"]).customers_out
prev, nxt = g.shift(1), g.shift(-1)
nbr = np.fmax(prev, nxt)
win["doubled"] = prev.notna() & nxt.notna() & (win.customers_out / nbr).between(1.9, 2.1)
win["customers_out_clean"] = win.customers_out.where(~win.doubled, nbr)
print(f"replaced {win.doubled.sum():,} doubled snapshots in {win.loc[win.doubled, 'fips'].nunique()} counties")

g = win.groupby(["storm_id", "fips"])
agg = g.agg(peak_customers_out=("customers_out_clean", "max"),
            peak_customers_out_raw=("customers_out", "max"),
            n_eaglei_rows=("customers_out", "size"))
agg["peak_time"] = win.loc[g.customers_out_clean.idxmax(), "time"].values

labels = (pairs.merge(agg, on=["storm_id", "fips"], how="left")
               .merge(denom[["fips", "customers", "customers_source", "customers_mcc", "pop2022"]], on="fips", how="left"))
labels["n_eaglei_rows"] = labels.n_eaglei_rows.fillna(0).astype(int)
labels["no_eaglei_rows"] = labels.n_eaglei_rows == 0
labels["peak_frac"] = labels.peak_customers_out / labels.customers
labels["peak_frac_zerofill"] = labels.peak_frac.fillna(0)   # treats "no rows" as zero; use with care

seen_keys = set(zip(fips_seen.year, fips_seen.fips))
labels["fips_in_eaglei_year"] = [(y, f) in seen_keys for y, f in zip(labels.year, labels.fips)]
labels["window_truncated"] = labels.win_end > labels.year.map(file_end)
labels["ct_fips_mismatch"] = labels.state == "CT"
labels = labels.merge(cov.rename(columns={"max_pct_covered": "state_cov_max_pct"})[["year", "state", "state_cov_max_pct"]],
                      on=["year", "state"], how="left")

labels.to_parquet(PROC / "labels_county_storm.parquet", index=False)
print(f"{len(labels):,} county-storm pairs; saved to data/processed/labels_county_storm.parquet")
labels[["storm_id", "name", "fips", "county", "state", "dist_km", "customers",
        "peak_customers_out", "peak_frac", "no_eaglei_rows", "fips_in_eaglei_year"]].sort_values(
    "peak_frac", ascending=False).head(10)
""")

code(r"""
# Sanity checks
print("pairs with no denominator:", labels.customers.isna().sum())
print("denominator source:\n" + labels.customers_source.value_counts().to_string())
print("pairs where despiking lowered the peak:", (labels.peak_customers_out < labels.peak_customers_out_raw).sum())
print("pairs with peak_frac > 1:", (labels.peak_frac > 1).sum())
print("pairs with truncated windows:", labels.window_truncated.sum(),
      "->", labels.loc[labels.window_truncated, "name"].unique())
labels.loc[labels.peak_frac > 1, ["name", "county", "state", "customers", "peak_customers_out", "peak_frac"]]
""")

md(r"""
## 7. Visualizations
""")

md(r"""
### 7.1 Storm tracks over the study counties (one panel per season)

In each panel:
- Grey counties are within 300 km of that season's window tracks.
- The faint line is the full HURDAT2 track. The solid line is the part inside the label window.
- Dots mark the first US landfall.
""")

code(r"""
study = counties[counties.fips.isin(pairs.fips)]
xmin, ymin, xmax, ymax = study.total_bounds
pad = 150_000

fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
for ax, year in zip(axes.flat, YEARS):
    yr = storms[storms.year == year]
    states.boundary.plot(ax=ax, color=AXIS, linewidth=0.5)
    counties[counties.fips.isin(pairs.loc[pairs.year == year, "fips"])].plot(
        ax=ax, color=GRID, edgecolor=SURFACE, linewidth=0.15)
    for k, (sid, s) in enumerate(yr.iterrows()):
        full = fixes[fixes.storm_id == sid].sort_values("time")
        ax.plot(full.geometry.x, full.geometry.y, color=BLUE_RAMP[1], linewidth=1)
        x, y = s.track_window.xy
        ax.plot(x, y, color=BLUE, linewidth=2)
        lp = fixes[(fixes.storm_id == sid) & (fixes.time == s.landfall_time) & (fixes.record_id == "L")].geometry.iloc[0]
        ax.plot(lp.x, lp.y, "o", color=BLUE_RAMP[5], markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.annotate(s["name"], (lp.x, lp.y), xytext=(4, -10 - 9 * (k % 3) if lp.y < 3.3e6 else 4),
                    textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlim(xmin - pad, xmax + pad); ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_title(f"{year}  ·  {len(yr)} storms", loc="left", fontsize=11)
    ax.set_axis_off()
fig.suptitle(f"US-landfalling Atlantic tropical cyclones, 2017–2022 ({len(storms)} storms, {len(pairs):,} county–storm pairs)",
             x=0.02, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig1_storm_tracks.png")
plt.show()
""")

md(r"""
### 7.2 Distribution of the label `peak_frac`

* **Left:** all pairs on a linear scale, with "no EAGLE-I rows" counted as 0.
* **Right:** nonzero values only, on a log₁₀ scale.

Together they show the zero-inflation and the strong right skew.
""")

code(r"""
pf = labels.peak_frac_zerofill
nz = labels.peak_frac[labels.peak_frac > 0]
share_zero = (pf == 0).mean()

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
a1.hist(pf.clip(upper=1), bins=np.linspace(0, 1, 41), color=BLUE, edgecolor=SURFACE, linewidth=0.6)
a1.set_xlabel("peak fraction of customers out (no rows → 0, clipped at 1)")
a1.set_ylabel("county–storm pairs")
a1.set_title("Raw scale", loc="left")
a1.text(0.97, 0.92, f"{share_zero:.1%} of pairs have no EAGLE-I rows (plotted as 0)\n"
         f"median = {labels.peak_frac.median():.3f}, 90th pct = {labels.peak_frac.quantile(.9):.2f}",
         transform=a1.transAxes, ha="right", va="top", fontsize=9, color=INK2)

a2.hist(np.log10(nz), bins=40, color=BLUE, edgecolor=SURFACE, linewidth=0.6)
a2.set_xlabel("log₁₀(peak fraction of customers out), nonzero pairs only")
a2.set_title(f"Log scale, nonzero (n = {len(nz):,})", loc="left")
for v, lab in [(-3, "0.1%"), (-2, "1%"), (-1, "10%"), (0, "100%")]:
    a2.axvline(v, color=AXIS, linewidth=0.8, zorder=0)
    a2.text(v, a2.get_ylim()[1] * 0.97, f" {lab}", fontsize=8, color=MUTED, va="top")
fig.suptitle("Outage label is zero-inflated and heavily right-skewed", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "fig2_peak_frac_hist.png")
plt.show()
""")

md(r"""
### 7.3 `peak_frac` vs. distance to track, colored by storm max wind

The color is the storm's highest HURDAT2 wind inside the label window. That window is the part of the track near the US, so it is more relevant than the lifetime peak. The y-axis is log scale, so pairs with a zero or missing label cannot be plotted. How many are left out is noted on the chart.
""")

code(r"""
seq = mcolors.LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP[1:])
d = labels[labels.peak_frac > 0].sample(frac=1, random_state=0)   # shuffle draw order

fig, ax = plt.subplots(figsize=(9, 5.2))
sc = ax.scatter(d.dist_km, d.peak_frac.clip(upper=1), c=d.window_vmax_kt, cmap=seq,
                vmin=30, vmax=140, s=6, alpha=0.55, linewidths=0)
ax.set_yscale("log")
ax.set_ylim(1e-6, 1.3)
ax.set_xlabel("distance from county centroid to storm track (km)")
ax.set_ylabel("peak fraction of customers out (log)")
ax.set_title("Peak outage fraction vs. distance to track (nonzero pairs)", loc="left")
cb = fig.colorbar(sc, ax=ax, pad=0.01)
cb.set_label("storm max wind in label window (kt)", color=INK2)
cb.outline.set_visible(False)
n_omit = (~(labels.peak_frac > 0)).sum()
ax.text(0.99, 0.02, f"{n_omit:,} pairs with zero/missing label not shown", transform=ax.transAxes,
        ha="right", fontsize=8, color=MUTED)
fig.tight_layout()
fig.savefig(FIG / "fig3_peak_frac_vs_distance.png")
plt.show()

print("Spearman rho(dist, peak_frac | nonzero) =",
      round(d[["dist_km", "peak_frac"]].corr("spearman").iloc[0, 1], 3))
""")

md(r"""
### 7.4 Hurricane Ian (AL092022): `peak_frac` choropleth with track

Counties with no EAGLE-I rows in the window are hatched rather than colored, because their label is ambiguous.
""")

code(r"""
IAN = "AL092022"
ian = counties.merge(labels[labels.storm_id == IAN], on=["fips", "county", "state"])
bins = [0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0]
norm = mcolors.BoundaryNorm(bins, len(BLUE_RAMP))
cmap = mcolors.ListedColormap(BLUE_RAMP)

fig, ax = plt.subplots(figsize=(8.5, 8.5))
bx0, by0, bx1, by1 = ian.total_bounds
counties.plot(ax=ax, color=SURFACE, edgecolor=GRID, linewidth=0.3)
ian["pf_plot"] = ian.peak_frac.clip(upper=1)
ian[ian.peak_frac.notna()].plot(ax=ax, column="pf_plot", cmap=cmap, norm=norm,
                                 edgecolor=SURFACE, linewidth=0.3)
ian[ian.peak_frac.isna()].plot(ax=ax, facecolor=SURFACE, edgecolor=MUTED, hatch="////", linewidth=0.3)
states.boundary.plot(ax=ax, color=INK2, linewidth=0.6)
full = fixes[fixes.storm_id == IAN].sort_values("time")
ax.plot(full.geometry.x, full.geometry.y, color=INK, linewidth=1.8)
ax.plot(full.geometry.x, full.geometry.y, "o", color=INK, markersize=2.5)
last_t = full.time.min() - pd.Timedelta(days=1)
for _, r in full[full.record_id == "L"].iterrows():
    if r.time - last_t < pd.Timedelta(hours=6):   # skip near-duplicate landfalls (label overlap)
        continue
    last_t = r.time
    ax.annotate(f"landfall {r.time:%d %b %H:%M}Z\n{r.vmax_kt} kt", (r.geometry.x, r.geometry.y),
                xytext=(8, -4), textcoords="offset points", fontsize=8, color=INK)
ax.set_xlim(bx0 - 80_000, bx1 + 80_000); ax.set_ylim(by0 - 80_000, by1 + 80_000)
ax.set_axis_off()
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.01, ticks=bins)
cb.ax.set_yticklabels([f"{b:.0%}" for b in bins])
cb.set_label("peak fraction of customers out", color=INK2)
cb.outline.set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=SURFACE, edgecolor=MUTED, hatch="////", label="no EAGLE-I rows (zero or not covered)")],
          loc="lower left", fontsize=8)
ax.set_title(f"Hurricane Ian (2022): peak share of customers without power, {len(ian)} counties within {BUFFER_KM} km",
             loc="left", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "fig4_ian_choropleth.png")
plt.show()
""")

md(r"""
### 7.5 Sentinel-2 pre-storm RGB preview (Google Earth Engine)

This is a median composite of `COPERNICUS/S2_SR_HARMONIZED` over the 60 days before landfall. Scenes with more than 30 % cloud are dropped, and clouds, cirrus and shadows are masked using the scene-classification (SCL) band.

**Needs Earth Engine authentication.** Run `.venv/bin/earthengine authenticate` once in a terminal. If credentials are missing, this cell prints a message instead of starting a login flow.
""")

code(r"""
import ee

EXAMPLES = [("AL092022", "12071"),   # Lee County, FL — Hurricane Ian
            ("AL132020", "22019")]   # Calcasieu Parish, LA — Hurricane Laura

try:
    ee.Initialize(project=EE_PROJECT)
    EE_OK = True
except Exception as e:
    EE_OK = False
    print(f"Earth Engine not initialised ({type(e).__name__}: {str(e)[:200]})\n"
          "-> run `.venv/bin/earthengine authenticate` in a terminal, then re-run this cell.")

def s2_preview(sid, fips, dim=1024):
    s = storms.loc[sid]
    geom = counties.loc[counties.fips == fips].to_crs("EPSG:4326").geometry.iloc[0].simplify(0.002)
    region = ee.Geometry(geom.__geo_interface__)
    start, end = (s.landfall_time - pd.Timedelta(days=60)).strftime("%Y-%m-%d"), s.landfall_time.strftime("%Y-%m-%d")

    def mask_clouds(img):
        scl = img.select("SCL")
        clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return img.updateMask(clear)

    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
             .filterBounds(region).filterDate(start, end)
             .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)))
    n_img = col.size().getInfo()
    rgb = (col.map(mask_clouds).median().select(["B4", "B3", "B2"]).clip(region)
              .visualize(min=0, max=2500, gamma=1.2))
    url = rgb.getThumbURL({"region": region.bounds(), "dimensions": dim, "format": "png"})
    img = plt.imread(io.BytesIO(requests.get(url, timeout=300).content), format="png")
    return img, n_img, start, end

if EE_OK:
    fig, axes = plt.subplots(1, len(EXAMPLES), figsize=(7 * len(EXAMPLES), 7))
    for ax, (sid, fips) in zip(np.atleast_1d(axes), EXAMPLES):
        img, n_img, start, end = s2_preview(sid, fips)
        row = labels[(labels.storm_id == sid) & (labels.fips == fips)].iloc[0]
        ax.imshow(img); ax.set_axis_off()
        ax.set_title(f"{row.county}, {row.state} ({fips}) before {row['name']}\n"
                     f"S2 SR median, {start} → {end}, {n_img} scenes · label peak_frac = {row.peak_frac:.2f}",
                     loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_sentinel2_preview.png")
    plt.show()
""")

md(r"""
## 8. Summary for the Data Description section
""")

code(r"""
L = labels
n_nz = (L.peak_frac > 0).sum()
summary = pd.Series({
    "Storms (US landfall ≥34 kt, 2017–2022)": len(storms),
    "  of which hurricanes at first US landfall": int((storms.landfall_vmax_kt >= 64).sum()),
    "County–storm pairs (centroid ≤300 km of window track)": len(L),
    "Distinct counties": L.fips.nunique(),
    "Pairs with EAGLE-I rows in window": int((~L.no_eaglei_rows).sum()),
    "Pairs with no EAGLE-I rows (label missing)": int(L.no_eaglei_rows.sum()),
    "  …county present elsewhere in that year (likely true zero)": int((L.no_eaglei_rows & L.fips_in_eaglei_year).sum()),
    "  …county absent from whole year (likely not covered)": int((L.no_eaglei_rows & ~L.fips_in_eaglei_year).sum()),
    "Share of pairs with missing label": f"{L.no_eaglei_rows.mean():.1%}",
    "Share of pairs with peak_frac = 0 or missing": f"{(L.peak_frac_zerofill == 0).mean():.1%}",
    "peak_frac  mean (observed pairs)": f"{L.peak_frac.mean():.4f}",
    "peak_frac  median (observed pairs)": f"{L.peak_frac.median():.4f}",
    "peak_frac  std (observed pairs)": f"{L.peak_frac.std():.4f}",
    "peak_frac  90th / 99th pct (observed)": f"{L.peak_frac.quantile(.9):.3f} / {L.peak_frac.quantile(.99):.3f}",
    "peak_frac  max (observed)": f"{L.peak_frac.max():.3f}",
    "Pairs with peak_frac ≥ 10% / ≥ 50%": f"{(L.peak_frac >= .1).sum()} / {(L.peak_frac >= .5).sum()}",
    "Pairs with peak_frac > 1 (denominator issue)": int((L.peak_frac > 1).sum()),
    "Pairs using population-fallback denominator": int((L.customers_source != "MCC").sum()),
    "Pairs where despiking lowered the peak": int((L.peak_customers_out < L.peak_customers_out_raw).sum()),
    "Pairs with truncated EAGLE-I window": f"{int(L.window_truncated.sum())} ({', '.join(L.loc[L.window_truncated, 'name'].unique())})",
    "Connecticut pairs (FIPS scheme mismatch)": int(L.ct_fips_mismatch.sum()),
    "EAGLE-I rows kept after filtering": f"{len(eaglei):,}",
    "  …of which blank customers_out (dropped)": f"{n_blank:,}",
}, name="value").to_frame()
print(summary.to_string())
""")

code(r"""
# Per-storm view
by_storm = (L.groupby("storm_id")
              .agg(name=("name", "first"), landfall=("landfall_time", "first"),
                   vmax_kt=("landfall_vmax_kt", "first"), pairs=("fips", "size"),
                   share_missing=("no_eaglei_rows", "mean"),
                   median_peak_frac=("peak_frac", "median"), max_peak_frac=("peak_frac", "max"),
                   total_peak_out=("peak_customers_out", "sum"))
              .sort_values("landfall"))
by_storm["landfall"] = by_storm.landfall.dt.strftime("%Y-%m-%d %H:%M")
by_storm.round(3)
""")

code(r"""
# EAGLE-I coverage notes
cov_study = (cov[cov.state.isin(L.state.unique()) & cov.year.isin(YEARS)]
               .pivot(index="state", columns="year", values="max_pct_covered"))
print("EAGLE-I max share of state customers covered (coverage_history.csv; no 2017 entry):")
print(cov_study.round(2).to_string())
print("\nMissing-label share by year:")
print(L.groupby("year").no_eaglei_rows.mean().round(3).to_string())
print("\nEAGLE-I file end timestamps:")
print(file_end.dt.strftime("%Y-%m-%d %H:%M").to_string())
""")

md(r"""
### Coverage and data-quality notes

* **Zero-or-missing ambiguity.** EAGLE-I only has rows for counties with at least one customer out at that 15-minute snapshot. A county-storm pair with no rows is therefore either a true zero or an uncovered county. The scan checks whether the county appears anywhere in that year's file to separate the two cases.
* **Coverage changes over time.** It is lower and patchier in 2017–2018 than in later years. `coverage_history.csv` has no 2017 row.
* **Denominator.** `MCC.csv` is one modeled snapshot of customers per county, used for every year. Where it is implausible (much of NC, some VA independent cities) or missing, the denominator is population × the median customers-per-resident ratio, recorded in `customers_source`. Pairs with `peak_frac` > 1 are kept and reported, and the plots clip them at 1.
* **Doubling glitches.** Some utility feeds briefly report exactly 2× the true count. The clearest case is Florida during Irma 2017, where Miami-Dade shows 898k → 1.78M → 879k. Snapshots that are 1.9–2.1× both neighbors are replaced. Other isolated spikes are kept, since a real short outage looks the same. `peak_customers_out_raw` is kept for comparison.
* **Connecticut.** The 2022 Census file uses CT planning regions (09110–09190), while EAGLE-I uses the legacy county FIPS codes (09001–09015). CT pairs, which mostly come from Henri in 2021, therefore never join.
* **Truncated 2022 file.** The local `eaglei_outages_2022.csv` is an early snapshot ending 2022-11-12, so Hurricane Nicole's window is cut short. The figshare record now has a longer 2022 file.
* **Window anchored at first US landfall.** Storms that brushed the coast before landfall can have their peak outages before the window opens. Dorian (2019) in Florida is the main example.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "stat4243-m1", "display_name": "Python (stat4243-m1)", "language": "python"}})
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
