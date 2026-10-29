"""Builds data_inputs.ipynb."""
import sys
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Model inputs for the outage forecast (tabular side)

This notebook gathers, cleans and plots every **tabular** input for the county-level outage model. The imagery/CNN side is handled separately.

**Unit of analysis.** The county–storm pair from the cleaned label table: 46 storms (2016–2025) and 10,567 pairs. Two tables come out of it:

| Table | Key | Contents |
|---|---|---|
| `data/processed/inputs/inputs_pairs.parquet` | `(storm_id, fips)` | Label; best-track hazard (`_bt`); observed rain; soil moisture; static exposure and vulnerability; time; a ~48 h forecast snapshot (`fc48_`) |
| `data/processed/inputs/inputs_forecast.parquet` | `(storm_id, fips, advisory_time)` | NHC official forecast at each advisory (`fc_`), wind and surge probabilities, WPC rain forecast, and the matching best-track values (`_bt`) |

**Ground rules**
- **Forecast-time discipline.** Forecast columns use only what was published at that advisory. An advisory's `advisory_time` is its synoptic time + 3 h. Best-track (hindcast) versions carry a `_bt` suffix.
- **Static vintage.** Static features use **storm year − 1** (or the latest earlier release). That is never after the storm year, and it keeps post-storm damage out of same-year land-cover and canopy maps.
- **Missing data.** Missing stays `NaN`, with a flag column. A 0 appears only when it is a real value: for example, a county outside every probability band, or a county with no OSM substation.
- **Units.** Wind in kt, distance in km, rain in mm, surge depth in ft.
- **Connecticut** uses its legacy counties (09001–09015), as before.

Code is in `inputs_pipeline.py`. Each builder caches its cleaned output in `data/processed/inputs/`.
""")

code(r"""
import json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from scipy.cluster import hierarchy

import outage_pipeline as op
import inputs_pipeline as ip
import feature_sets as fs

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
pd.set_option("display.width", 180); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 120)
FIG = Path("figures/data_inputs"); FIG.mkdir(parents=True, exist_ok=True)
OUT = ip.OUT

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"
BLUE_RAMP = ["#eef5fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = mcolors.LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
SEQ.set_bad(GRID)
DIV = mcolors.LinearSegmentedColormap.from_list("div", ["#0d366b", "#3987e5", "#9ec5f4", "#ecebe6", "#f6b79a", "#eb6834", "#8f3412"])
CAT = [BLUE, ORANGE, AQUA, PURPLE, "#d4a51c", "#d6457a", "#5f6b7a", "#7fb800"]
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})

hurdat, counties, fixes, storms, denom = ip.load_context()
base = ip.base_pairs(counties, fixes, storms, denom)
base = base.merge(counties[["fips", "cx", "cy"]], on="fips")
storm_ids = sorted(base.storm_id.unique())
st = storms.loc[storm_ids]
study = counties[counties["fips"].isin(base.fips)]
pts = ip.county_points(study)
print(f"{len(storm_ids)} storms, {len(base):,} county–storm pairs, {base.fips.nunique():,} counties, "
      f"{len(pts):,} 10-km sample points; severe (>20%) pairs: {(base.peak_frac_clipped > 0.2).sum():,}")
""")

md(r"""
## A. Hazard

### A1. NHC official forecasts (ATCF a-decks, `OFCL`)

Each storm's a-deck comes from the NHC archive (`ftp.nhc.noaa.gov/atcf/archive/<year>/a<id>.dat.gz`). From it we keep every `OFCL` forecast with a synoptic time between **landfall − 120 h and landfall + 24 h**, with positions, intensity, and 34/50/64-kt quadrant radii at each lead time from 0 to 120 h.

Why +24 h: the labels are anchored at the **first** US landfall in HURDAT2, which is sometimes a brush with an island before the main hit. Ian's first US landfall is the Dry Tortugas at 02 UTC, 17 h before Cayo Costa. The 24 h margin keeps the last forecasts before the main landfall. Rows with `lead_time_h < 0` were issued after the anchor landfall; filter on `lead_time_h` or the per-county `fc_hrs_to_34kt` to keep only true pre-impact rows.

A radius is set to 0 only when the forecast intensity is below that threshold. A radius that should exist but wasn't given stays `NaN`.
""")

code(r"""
tracks = ip.ofcl_tracks(st)
errs = ip.forecast_errors(tracks, fixes)
adv = tracks.groupby("storm_id").agg(advisories=("synoptic_time", "nunique"), first=("synoptic_time", "min"))
adv = adv.join(st[["name", "year", "landfall_time"]])
adv["max_lead_h"] = ((adv.landfall_time - adv["first"]) / pd.Timedelta(hours=1) - 3).round(1)
print(f"OFCL forecasts: {tracks.groupby(['storm_id', 'synoptic_time']).ngroups:,} advisories for {tracks.storm_id.nunique()} storms; "
      f"median {adv.advisories.median():.0f} per storm")
print("Storms with < 4 advisories before the anchor landfall (formed close to the coast):")
adv[adv.max_lead_h < 18].sort_values("max_lead_h")[["name", "year", "advisories", "max_lead_h"]]
""")

code(r"""
TAUS = [0, 12, 24, 36, 48, 60, 72, 96, 120]
e = errs[errs.tau.isin(TAUS)]
g = e.groupby("tau")
track = g.track_err_km.describe(percentiles=[.25, .5, .75])
inten = pd.DataFrame({"mae": g.int_err_kt.apply(lambda s: s.abs().mean()), "bias": g.int_err_kt.mean(), "n": g.size()})

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.fill_between(track.index, track["25%"], track["75%"], color=BLUE_RAMP[2], alpha=0.6, linewidth=0, label="interquartile range")
ax.plot(track.index, track["50%"], color=BLUE, lw=2, marker="o", ms=4, label="median")
ax.plot(track.index, track["mean"], color=BLUE_RAMP[6], lw=2, ls="--", label="mean")
ax.set_xticks(TAUS); ax.set_xlabel("forecast lead time (h)"); ax.set_ylabel("track error (km)")
ax.set_title("Track error grows ~3.5 km per hour of lead", loc="left"); ax.legend(loc="upper left")
ax = axes[1]
ax.plot(inten.index, inten.mae, color=ORANGE, lw=2, marker="o", ms=4)
ax.plot(inten.index, inten.bias, color=MUTED, lw=2, marker="o", ms=4)
ax.axhline(0, color=AXIS, lw=1)
ax.text(inten.index[-1] + 3, inten.mae.iloc[-1], "mean absolute error", color=INK2, va="center", fontsize=9)
ax.text(inten.index[-1] + 3, inten.bias.iloc[-1], "bias (fcst − best track)", color=INK2, va="center", fontsize=9)
ax.set_xticks(TAUS); ax.set_xlim(-4, 160); ax.set_xlabel("forecast lead time (h)"); ax.set_ylabel("intensity error (kt)")
ax.set_title("Intensity error is ~10 kt and nearly unbiased", loc="left")
fig.suptitle(f"NHC official forecast error vs. lead time, {e.storm_id.nunique()} storms "
             f"(n = {int(track['count'].iloc[0])} at 0 h, {int(track['count'].iloc[-1])} at 120 h)", x=0.01, ha="left", color=INK2, fontsize=10, y=1.02)
fig.savefig(FIG / "forecast_error_vs_lead.png"); plt.show()
pd.concat([track[["count", "mean", "50%"]].round(0), inten.round(1)], axis=1)
""")

md(r"""
**Per-county forecast features** at each advisory. Each comes from the forecast track as it was published:
- `fc_dist_km`, `fc_side`: distance from the county centroid to the forecast track, and which side of the motion the county is on (+1 = right).
- `fc_vmax_kt_near`: forecast intensity at the closest approach.
- `fc_hrs_to_closest`: hours from the advisory until the closest approach.
- `fc_hrs_to_34kt`: hours until the county centroid first falls inside the forecast 34-kt radii. This uses quadrant radii interpolated every 30 min. It's `NaN` with `fc_34kt_never = True` when that never happens within the forecast horizon.
- `fc_closest_at_horizon`: the closest approach is the last forecast point, so the storm may come closer after 120 h.
- `lead_time_h`: anchor landfall − advisory time.
- `hrs_to_34kt_bt`: the best-track equivalent of `fc_hrs_to_34kt`, relative to the same advisory.
""")

code(r"""
fc = ip.forecast_features(base, fixes, storms, tracks, pts)
print(f"{len(fc):,} forecast rows; {fc.groupby(['storm_id', 'fips']).ngroups:,} pairs have at least one advisory; "
      f"{(fc.lead_time_h >= 0).mean():.0%} of rows are issued before the anchor landfall")
fc[["lead_time_h", "fc_dist_km", "fc_vmax_kt_near", "fc_hrs_to_closest", "fc_hrs_to_34kt", "hrs_to_34kt_bt"]].describe().round(1)
""")

md(r"""
### A2. Parametric wind field (Holland 1980-type)

The model is written from scratch here; CLIMADA wasn't needed. At every 30-min track point:
- **Radius of maximum wind:** `Rmax` from Willoughby, Darling & Rahn (2006).
- **Profile shape:** the Holland `B` parameter is fitted so the radial profile `V(r) = Vm·√((Rm/r)^B·e^(1−(Rm/r)^B))` hits 34 kt at the mean 34-kt radius. Without a radius, it falls back to Vickery & Wadhera (2008) and is clipped to [0.5, 2.5].
- **Asymmetry:** 55% of the storm's forward motion is added, scaled by the profile. The symmetric `Vm` has that translation removed first.
- **Inflow angle:** 20°.
- **Land and gusts:** a constant land-exposure factor of 0.85 and a 1-min → 3-s gust factor of 1.40.

The model runs on 10-km sample points inside each county (25,850 points). County outputs:
- `wind_peak_kt`: mean over the points of each point's peak sustained wind. `wind_peak_max_kt` is the max over the points.
- `gust_peak_kt`: the peak gust, `wind_peak_kt` × 1.40.
- `hrs_ge34kt`, `hrs_ge50kt`, `hrs_ge64kt`: mean hours at or above each threshold.

It runs on **both** the best track (`_bt`, every fix in the label window) and **every advisory's forecast track** (`fc_`, which only covers the 0–120 h horizon).
""")

code(r"""
wbt = ip.wind_bt(base, fixes, storms, pts)
wbt.drop(columns=["storm_id", "fips"]).describe().round(1)
""")

md(r"""
### A3. NHC wind speed probabilities

These come from the NHC GIS archive: the cumulative 0–120 h probability of ≥ 34/50/64-kt winds at each advisory.
- **2017+:** the 5-km banded shapefiles. Each band counts as its midpoint (e.g. 10–20% → 15).
- **2016:** the 0.1° product (`PWIND120`, in %).

For each county we take the mean and max over its 10-km points. Points outside every band are below the lowest band (< 5%) and count as 0. If NHC didn't archive the advisory, the row is `NaN` with `wsp_missing = True`.
""")

code(r"""
wsp = ip.wind_probabilities(base, tracks, pts)
print(f"advisories without an archived product: {wsp.loc[wsp.wsp_missing, ['storm_id', 'synoptic_time']].drop_duplicates().shape[0]}")
wsp.filter(like="_pct").describe().round(1)
""")

md(r"""
### A4. Rainfall — forecast (WPC QPF) and observed (GPM IMERG)

**Forecast rain: WPC 6-hourly QPF grids, summed over lead times 6 to 72 h.**
- **Through April 2018:** the WPC monthly archive (`ftp-wpc.ncep.noaa.gov/qpf_archive`).
- **May 2018 on:** the Iowa Environmental Mesonet mirror. The WPC FTP itself keeps only about a week.
- **Cycle choice:** an advisory uses the latest cycle that started at least 6 h before its synoptic time and has all 12 grids. `qpf_cycle_age_h` records the gap.
- **Per county:** mean and max over the sample points.

**Observed rain: GPM IMERG V07** (`NASA/GPM_L3/IMERG_V07`, half-hourly). Storm total from landfall − 1 day to landfall + 3 days, as county mean and max at 5 km. This is a **hindcast** column, not a forecast input.
""")

code(r"""
qpf = ip.wpc_qpf(base, tracks, pts)
print(f"advisory–county rows without QPF: {qpf.qpf_missing.mean():.1%}; cycle age (h): {qpf.qpf_cycle_age_h.value_counts().sort_index().to_dict()}")
qpf[["qpf72_mean_mm", "qpf72_max_mm"]].describe().round(0)
""")

code(r"""
arr = fc[["storm_id", "fips", "t34_arrival_bt"]].drop_duplicates(["storm_id", "fips"])
obs = ip.ee_hazard_obs(base, storms, counties, arr)
obs[["imerg_rain_mm_mean", "imerg_rain_mm_max", "soil_moisture_7d", "era5_gust_kt_mean", "era5_gust_kt_max"]].describe().round(2)
""")

md(r"""
### A5. Antecedent soil moisture

The source is ERA5-Land layer-1 volumetric soil water (0–7 cm, m³/m³; `ECMWF/ERA5_LAND/DAILY_AGGR`). For each county we average it over the **7 days before best-track 34-kt winds first reach the county centroid**. For counties that never get 34-kt winds, the window ends at the closest approach (`sm_ref` records which).

ERA5-Land is a reanalysis with about a 5-day delay. In real time you would use the operational land analysis or SMAP, but the quantity itself is observable before the storm arrives.
""")

code(r"""
obs.sm_ref.value_counts()
""")

md(r"""
### A6. Storm surge (NHC P-Surge)

The source is the NHC P-Surge GIS archive: the 78-h probability that **surge plus tide** exceeds **3 ft** and **6 ft above ground**, one shapefile per advisory at 635 m resolution. For each **coastal** county we take the mean and max probability over 2-km sample points. **Use the mean:** the max hits 100% in tidal marsh (the Georgia and South Carolina low country), where an ordinary high tide already tops 3 ft above ground.
- **Coastal** means within 5 km of the TIGER 2022 Atlantic or Gulf coastline.
- **Inland counties** are `NaN` with `psurge_inland = True`.
- **Coastal counties without an archived P-Surge run** for that advisory (no surge watch or warning) are `NaN` with `psurge_no_product = True`.

The same pass counts the **OSM substations inside the P-Surge zone**: substations where P(surge > 3 ft) ≥ 10%. The archive runs from 2014 on, which covers every modeling storm.
""")

code(r"""
subs = ip.osm_substations(set(study.state))
subs = gpd.sjoin(subs, study[["fips", "geometry"]], predicate="within").drop(columns="index_right")
ps = ip.psurge(base, tracks, pts, counties, substations=subs)
coastal = ip.coastal_counties(counties) & set(base.fips)
print(f"coastal study counties: {len(coastal)} of {base.fips.nunique()}")
c = ps[~ps.psurge_inland]
print(f"coastal advisory rows with a P-Surge product: {(~c.psurge_no_product).mean():.0%}")
no_ps = st.loc[[s for s, g in c.groupby("storm_id") if g.psurge_no_product.all()]]
print("storms with no archived P-Surge product:", sorted(no_ps.name + " " + no_ps.year.astype(str)))
c[["psurge3_max_pct", "psurge6_max_pct", "n_subst_psurge3_ge10pct"]].describe().round(1)
""")

md(r"""
### A7. Hindcast check: Holland gusts vs. ERA5 gusts

ERA5's hourly instantaneous 10-m gust is maxed over landfall − 1 day to + 3 days and averaged over each county. It is used **only to validate** the wind model, never as an input. ERA5 is known to under-resolve the core of a hurricane (31 km grid), so the useful check is **rank agreement** and the size of the bias, not a 1:1 fit.
""")

code(r"""
v = obs.merge(wbt, on=["storm_id", "fips"]).merge(base[["storm_id", "fips", "dist_km_bt"]], on=["storm_id", "fips"])
rho = spearmanr(v.era5_gust_kt_mean, v.gust_peak_kt_bt).statistic
core = v[v.dist_km_bt <= 100]
fig, ax = plt.subplots(figsize=(6, 5.6))
ax.scatter(v.era5_gust_kt_mean, v.gust_peak_kt_bt, s=6, color=BLUE, alpha=0.25, linewidth=0)
lim = [0, max(v.era5_gust_kt_mean.max(), v.gust_peak_kt_bt.max()) * 1.05]
ax.plot(lim, lim, color=MUTED, lw=1, ls="--"); ax.text(lim[1] * 0.96, lim[1] * 0.88, "1:1", color=MUTED, ha="left", va="top")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("ERA5 peak gust, county mean (kt)"); ax.set_ylabel("Holland model peak gust, best track (kt)")
ax.set_title(f"Model gusts track ERA5 (Spearman ρ = {rho:.2f})", loc="left")
ax.text(0.02, 0.98, f"median (model − ERA5):\nall pairs {np.median(v.gust_peak_kt_bt - v.era5_gust_kt_mean):+.1f} kt\n"
        f"within 100 km of track {np.median(core.gust_peak_kt_bt - core.era5_gust_kt_mean):+.1f} kt",
        transform=ax.transAxes, va="top", fontsize=9, color=INK2)
fig.savefig(FIG / "wind_model_vs_era5_gust.png"); plt.show()
""")

md(r"""
## B. Exposure

- **Customers.** MCC, with a Census-population fallback where MCC is implausible. These are already in the label table.
- **Population and density.** Census Population Estimates (no key needed), July 1 of the vintage year. Connecticut's legacy counties stop at 2020.
- **ACS 5-year.** Housing and social variables, covered in C13.
- **Grid infrastructure:**
  - OSM `power=substation` (current snapshot, via Overpass). HIFLD pulled substations from public release.
  - HIFLD transmission lines (current snapshot): total km, km ≥ 230 kV, and km per km².
- **Roads.** TIGER/Line 2015 all-roads, as a proxy for distribution lines. 2015 comes before every modeling storm.
""")

code(r"""
popd = ip.population(base, counties)
grid = ip.grid_infrastructure(counties, base.fips.unique())
rd = ip.roads(base.fips.unique())
print(f"OSM substations in study counties: {grid.n_substations.sum():,}; counties with none: {(grid.n_substations == 0).sum()}")
print(f"HIFLD transmission km in study counties: {grid.tx_line_km.sum():,.0f}; road km (TIGER 2015): {rd.road_km.sum():,.0f}; "
      f"counties missing a roads file: {rd.roads_missing.sum()}")
grid.drop(columns="fips").describe().round(2)
""")

md(r"""
## C. Vulnerability

- **C11. Land cover and canopy (vintage = storm year − 1):**
  - Annual NLCD (`projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER`): % forest, developed and wetland, as a share of land with open water excluded.
  - USFS Tree Canopy Cover, `TCC/Product_Version/2025-6` (1985–2025): % canopy.
  - Both at 90 m.
- **C12. Canopy height:** mean height from the Meta/WRI 1 m canopy height map (imagery from 2009–2020, a single vintage), at 100 m.
- **C13. Housing and social:**
  - ACS 5-year: % mobile homes, median year built, % aged 65+, median household income (nominal $).
  - CDC/ATSDR SVI overall percentile (latest release ≤ vintage; releases in 2014, 2016, 2018, 2020 and 2022).
- **C14. Utility (EIA-861):** see the section below.
- **C15. Elevation:** USGS 3DEP 10 m (`USGS/3DEP/10m_collection`), mean elevation and % of land below 3 m, with open water masked, at 90 m.
""")

code(r"""
land = ip.ee_landcover(base, counties)
terr = ip.ee_terrain(study)
land.drop(columns=["fips", "vintage"]).describe().round(1).join(terr.drop(columns="fips").describe().round(1))
""")

code(r"""
acs_cached = ip.acs.path.exists() and pd.read_parquet(ip.acs.path)
refresh_acs = ip.census_key() is not None and isinstance(acs_cached, pd.DataFrame) and acs_cached.acs_missing.any()
acs_df = ip.acs(base, counties, refresh=refresh_acs)
svi_df = ip.svi(base)
need = base.assign(v=base.year - 1)[["fips", "v"]].drop_duplicates()
a = need.merge(acs_df, left_on=["fips", "v"], right_on=["fips", "acs_vintage"])
print(f"Census API key available: {ip.census_key() is not None}")
print("ACS coverage by requested vintage (share of county-vintages with data):")
print(a.groupby("v").acs_missing.apply(lambda s: f"{1 - s.mean():.0%}").to_string())
s = need.merge(svi_df, left_on=["fips", "v"], right_on=["fips", "svi_vintage"])
print(f"\nSVI: release used by requested vintage:\n{pd.crosstab(s.v, s.svi_year_used).to_string()}")
""")

md(r"""
### C14. Utilities (EIA-861)

EIA-861 is matched on the latest data year ≤ the vintage.
- **Utility–county links:** the *Service_Territory* file, matched to FIPS by normalized Census `NAMELSAD`. That keeps Virginia's independent cities separate from same-named counties.
- **Dominant utility:** among the utilities listed for a county, the one with the most bundled + delivery customers **statewide**. EIA doesn't publish customers by county, so a big IOU that serves only a corner of a county can outrank the co-op that serves most of it. This is the main caveat of the table.
- **Ownership:** collapsed to investor-owned / cooperative / municipal-public.
- **Reliability:** SAIDI and SAIFI without major event days. IEEE 1366 values when reported, otherwise the utility's own standard (`reliability_standard`).
- **ISO/RTO:** taken from the balancing authority that serves the utility's customers (`BA Code`). The Utility_Data RTO flags mark any market participation (FPL is flagged PJM and MISO), so they are not used. Utilities outside an RTO are labeled *Non-RTO Southeast* or *Non-RTO other*.
""")

code(r"""
eia = ip.eia861(base, counties)
e = base.assign(vintage=base.year - 1)[["fips", "vintage"]].drop_duplicates().merge(eia, left_on=["fips", "vintage"], right_on=["fips", "eia_vintage"])
print(f"county-vintages without an EIA match: {e.eia_missing.mean():.1%}; without reliability: {e.reliability_missing.mean():.1%}")
print(e.utility_ownership3.value_counts(dropna=False).to_string()); print(); print(e.iso_rto.value_counts().to_string())
""")

md(r"""
### C14b. Utility ownership mix (service-territory overlay)

The dominant-utility rule above favors big investor-owned utilities, so the model features use a population-weighted mix instead:
- **Territories:** HIFLD / ORNL *Electric Retail Service Territories* polygons (2022 data year).
- **Population:** 2020 Census block-group centers of population.
- **Method:** each block group's population is assigned to every territory that contains its center. Where territories overlap, the population is split equally.
- **Ownership:** taken from the territory `TYPE`. When that says "NOT AVAILABLE", it comes from EIA-861 2022 by utility number.
- **Output:** `util_share_iou`, `util_share_coop` and `util_share_public` (municipal, political subdivision, state, federal). Shares are `NaN` (with `utility_mix_missing`) where the source polygons leave more than half the county unassigned.

This is one snapshot for all storms.
""")

code(r"""
umix = ip.utility_mix(counties, sorted(base.fips.unique()))
u = base[["storm_id", "fips"]].merge(umix, on="fips")
print(f"counties without polygon coverage (shares NaN): {umix.utility_mix_missing.sum()} -> {u.utility_mix_missing.mean():.1%} of pairs")
print("mean population share over pairs:", u[["util_share_iou", "util_share_coop", "util_share_public", "util_share_unknown"]].mean().round(3).to_dict())
print(u.util_majority_type.value_counts(dropna=False).to_string())
""")

md(r"""
## D. Time

- `landfall_month`.
- `leaf_on`: True for May–October, when deciduous canopy in the study states is in leaf. November storms (Nicole, Eta) are partly leaf-off.
- `lead_time_h`: on every forecast row, hours from the advisory to the anchor (first US) landfall. `fc_hrs_to_34kt` is the county-specific lead as forecast at the time.
- **Landfall timing.** `us_mainland_landfall` is the first HURDAT2 landfall that is not in the Florida Keys or Dry Tortugas. Barrier islands count as mainland. It differs from the first landfall for 4 storms: Irma 2017 (+6.5 h), Gordon 2018 (+40 h), Eta 2020 (+77 h) and Ian 2022 (+17 h).
- **County reference clock.** `t_34kt_arrival_bt` is the first time the best-track Holland wind at the county centroid reaches 34 kt. When it never does, which is common inland, `ref_time_bt` falls back to the best-track closest approach. `ref_time_kind` records which was used. Lead buckets in `forecast_leads.parquet` are measured against `ref_time_bt`.
""")

code(r"""
timing = ip.landfall_timing(fixes, counties, st)
arr_h = ip.arrival_bt_holland(base, fixes, st)
print(timing.loc[timing.mainland_minus_first_h.ne(0), ["storm_id", "first_us_landfall", "us_mainland_landfall",
                                                       "mainland_landfall_state", "mainland_minus_first_h"]].to_string(index=False))
print(f"\npairs whose centroid reaches 34 kt in the best-track Holland run: {(arr_h.ref_time_kind == 't34_holland_bt').mean():.1%}")
""")

md("## Assemble and save")

code(r"""
fcast = ip.assemble_forecast(fc, wsp, qpf, ps, wbt, timing=timing, arrival=arr_h)
snap = ip.forecast_snapshot(fcast)
pairs = ip.assemble_pairs(base, counties, wbt, obs, land, terr, popd, acs_df, svi_df, grid, rd, eia, coastal, snap,
                          timing=timing, arrival=arr_h, umix=umix)
pairs.to_parquet(OUT / "inputs_pairs.parquet", index=False)
fcast.to_parquet(OUT / "inputs_forecast.parquet", index=False)
print(f"inputs_pairs:    {pairs.shape[0]:,} rows × {pairs.shape[1]} columns")
print(f"inputs_forecast: {fcast.shape[0]:,} rows × {fcast.shape[1]} columns "
      f"({fcast.groupby(['storm_id', 'advisory_time']).ngroups:,} advisories)")
print(f"pairs with a ~48 h forecast snapshot: {(~pairs.fc48_missing).mean():.0%} "
      f"({pairs.loc[~pairs.fc48_missing, 'storm_id'].nunique()} storms)")
""")

md(r"""
### Feature list and missingness

`FEATURES` (from `feature_sets.py`) lists the model-ready numeric columns in the pairs table. Labels, IDs, flags and the validation-only ERA5 gust are excluded, as is `customers`, the EAGLE-I label denominator. ERA5 gust is kept in the table but marked `validation_only`.
""")

code(r"""
FEATURE_GROUPS, FEATURES, VALIDATION_ONLY = fs.FEATURE_GROUPS, fs.FEATURES, fs.VALIDATION_ONLY
group_of = {c: g for g, cs in FEATURE_GROUPS.items() for c in cs}
miss = pd.DataFrame({"group": [group_of[c] for c in FEATURES], "missing_pct": pairs[FEATURES].isna().mean().mul(100).round(1).values},
                    index=FEATURES)
fmiss = fcast[[c for c in fcast.columns if c.startswith(("fc_", "wsp", "qpf72", "psurge", "n_subst"))]].isna().mean().mul(100).round(1)
miss.to_csv(OUT / "missingness_pairs.csv"); fmiss.rename("missing_pct").to_csv(OUT / "missingness_forecast.csv")
print("Pairs table — features with any missing values:")
print(miss[miss.missing_pct > 0].sort_values("missing_pct", ascending=False).to_string())
print("\nForecast table — columns with any missing values (%):")
print(fmiss[fmiss > 0].sort_values(ascending=False).to_string())
""")

code(r"""
order = st.sort_values("landfall_time").index
mm = pairs.groupby("storm_id")[FEATURES].apply(lambda d: d.isna().mean()).reindex(order).T
fig, ax = plt.subplots(figsize=(14, 13))
im = ax.imshow(mm.values, aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=7.5)
ax.set_xticks(range(len(order)), [f"{st.at[s, 'name']} {st.at[s, 'year']}" for s in order], rotation=90, fontsize=7.5)
ax.grid(False)
y = 0
for g, cs in FEATURE_GROUPS.items():
    ax.axhline(y - 0.5, color=SURFACE, lw=2.5)
    ax.text(len(order) + 0.3, y + len(cs) / 2 - 0.5, g, va="center", fontsize=8.5, color=INK2)
    y += len(cs)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.17); cb.set_label("share of the storm's pairs missing")
ax.set_title("Missingness by feature and storm: the forecast-snapshot gaps are whole storms", loc="left")
fig.savefig(FIG / "missingness_heatmap.png"); plt.show()
""")

md(r"""
## Visualizations
### Static features over the study counties

Each county shows its most recent vintage. Color limits are the 2nd–98th percentiles; skewed counts use a log scale.
""")

code(r"""
STATIC = ["customers", "population", "pop_density_per_km2", "substations_per_1000km2", "tx_line_km_per_km2",
          "road_km_per_km2", "tree_canopy_pct", "nlcd_forest_pct", "nlcd_developed_pct", "nlcd_wetland_pct",
          "canopy_height_m", "elev_mean_m", "pct_below_3m", "pct_mobile_homes", "median_year_built", "pct_age65plus",
          "median_hh_income", "svi_overall", "saidi_noMED", "saifi_noMED", "n_utilities", "n_substations"]
LOG = {"customers", "population", "pop_density_per_km2", "substations_per_1000km2", "n_substations", "tx_line_km_per_km2"}
latest = pairs.sort_values("vintage").groupby("fips")[STATIC].last()
gmap = study.set_index("fips")[["geometry"]].join(latest)
states = counties.dissolve("state")
xmin, ymin, xmax, ymax = gmap.total_bounds
ncol = 4; nrow = int(np.ceil(len(STATIC) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.3 * nrow))
for ax, col in zip(axes.flat, STATIC):
    vals = gmap[col]
    lo, hi = np.nanpercentile(vals, [2, 98])
    norm = mcolors.LogNorm(max(lo, 1e-3), hi) if col in LOG and (vals > 0).any() else mcolors.Normalize(lo, hi)
    states.boundary.plot(ax=ax, color=GRID, lw=0.4)
    gmap.plot(column=col, ax=ax, cmap=SEQ, norm=norm, linewidth=0, missing_kwds={"color": GRID})
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal", adjustable="box"); ax.set_axis_off()
    ax.set_title(col + (" (log)" if col in LOG else ""), fontsize=9.5, loc="left")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=SEQ)
    fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.01).ax.tick_params(labelsize=7)
for ax in axes.flat[len(STATIC):]:
    ax.set_axis_off()
fig.suptitle(f"Static exposure and vulnerability features, {len(gmap):,} study counties (latest vintage)", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.975]); fig.savefig(FIG / "static_feature_maps.png"); plt.show()
""")

code(r"""
cats = pairs.sort_values("vintage").groupby("fips")[["utility_ownership3", "iso_rto"]].last()
gcat = study.set_index("fips")[["geometry"]].join(cats)
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for ax, col, levels in [(axes[0], "utility_ownership3", ["investor-owned", "cooperative", "municipal/public"]),
                        (axes[1], "iso_rto", ["Non-RTO Southeast", "MISO", "PJM", "ERCOT", "SPP", "NYISO", "ISO-NE", "Non-RTO other"])]:
    states.boundary.plot(ax=ax, color=GRID, lw=0.4)
    handles = []
    for lev, colr in zip(levels, CAT):
        sub = gcat[gcat[col] == lev]
        if len(sub):
            sub.plot(ax=ax, color=colr, linewidth=0.15, edgecolor=SURFACE)
            handles.append(Line2D([], [], marker="s", ls="", color=colr, ms=9, label=f"{lev} ({len(sub)})"))
    if gcat[col].isna().any():
        gcat[gcat[col].isna()].plot(ax=ax, color=GRID); handles.append(Line2D([], [], marker="s", ls="", color=GRID, ms=9, label="no match"))
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_axis_off()
    ax.legend(handles=handles, loc="lower left", fontsize=8.5); ax.set_title(col, loc="left")
fig.suptitle("Dominant utility ownership and ISO/RTO region (EIA-861, latest vintage)", x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.savefig(FIG / "utility_maps.png"); plt.show()
""")

md(r"""
### Feature distributions

Each histogram covers all pairs. Positive features with a skew above 2 use log-spaced bins on a log x-axis, and the number of zeros is listed in the title.
""")

code(r"""
def hist_grid(df, cols, fname, title, ncol=6):
    nrow = int(np.ceil(len(cols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(17, 2.35 * nrow))
    for ax, c in zip(axes.flat, cols):
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        x = x[np.isfinite(x)]
        pos = x[x > 0]
        log = len(pos) > 20 and x.min() >= 0 and x.skew() > 2 and pos.max() / pos.min() >= 30
        if log:
            bins = np.logspace(np.log10(pos.min()), np.log10(pos.max()), 30)
            ax.hist(pos, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=0.4); ax.set_xscale("log")
        else:
            ax.hist(x, bins=30, color=BLUE, edgecolor=SURFACE, linewidth=0.4)
        nz = int((x == 0).sum())
        ax.set_title(f"{c}{' (log x)' if log else ''}" + (f"\nzeros: {nz:,}" if log and nz else ""), fontsize=8, loc="left", fontweight="normal")
        ax.tick_params(labelsize=7); ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(cols):]:
        ax.set_axis_off()
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 1 - 0.5 / fig.get_figheight()]); fig.savefig(FIG / fname); plt.show()

hist_grid(pairs, FEATURES + ["peak_frac_clipped"], "histograms_pairs.png", f"Pair-level features and label, n = {len(pairs):,} county–storm pairs")
FC_COLS = ["lead_time_h", "fc_dist_km", "fc_vmax_kt_near", "fc_hrs_to_closest", "fc_hrs_to_34kt", "hrs_to_34kt_bt",
           "fc_wind_peak_kt", "fc_gust_peak_kt", "fc_hrs_ge34kt", "fc_hrs_ge50kt", "fc_hrs_ge64kt",
           "wsp34_mean_pct", "wsp50_mean_pct", "wsp64_mean_pct", "wsp34_max_pct", "qpf72_mean_mm", "qpf72_max_mm",
           "psurge3_mean_pct", "psurge6_mean_pct", "psurge3_max_pct", "psurge6_max_pct", "n_subst_psurge3_ge10pct"]
hist_grid(fcast, FC_COLS, "histograms_forecast.png", f"Forecast features, all advisories, n = {len(fcast):,} rows")
""")

md(r"""
### Spearman correlations: all features and `peak_frac`

Rank correlation over pairs, using pairwise-complete observations. Features are ordered by hierarchical clustering on 1 − |ρ|, so related features sit together.
""")

code(r"""
cols = FEATURES + ["peak_frac_clipped"]
R = pairs[cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")
keep = R.columns[R.notna().sum() > 1]
R = R.loc[keep, keep]
Z = hierarchy.linkage(1 - R.abs().fillna(0).values[np.triu_indices(len(R), 1)], "average")
o = hierarchy.leaves_list(Z)
R = R.iloc[o, o]
fig, ax = plt.subplots(figsize=(15, 13.5))
im = ax.imshow(R.values, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
lab = [("▶ " if c == "peak_frac_clipped" else "") + c for c in R.columns]
ax.set_xticks(range(len(R)), lab, rotation=90, fontsize=7); ax.set_yticks(range(len(R)), lab, fontsize=7)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label("Spearman ρ")
ax.set_title("Spearman correlation of all pair-level features with peak_frac", loc="left")
fig.savefig(FIG / "spearman_heatmap.png"); plt.show()
top = R["peak_frac_clipped"].drop("peak_frac_clipped").sort_values(key=np.abs, ascending=False)
print("Strongest rank correlations with peak_frac:"); print(top.head(15).round(3).to_string())
""")

md(r"""
### Hurricane Ian: best track vs. the ~48 h forecast

The forecast is the advisory issued about 48 h before the **Cayo Costa** landfall (HURDAT2: 19:05 UTC on 28 Sep 2022). Its synoptic time is 18 UTC on 26 Sep, and it was issued at 21 UTC. Wind fields are county means from the Holland model. Grey marks the observed peak share of customers out (EAGLE-I).
""")

code(r"""
IAN = "AL092022"
main_lf = pd.Timestamp("2022-09-28 19:05")
syn48 = (main_lf - pd.Timedelta(hours=48)).floor("6h")
ian = study.merge(pairs[pairs.storm_id == IAN][["fips", "wind_peak_kt_bt", "hrs_ge64kt_bt", "peak_frac_clipped"]], on="fips")
f48 = fcast[(fcast.storm_id == IAN) & (fcast.synoptic_time == syn48)][["fips", "fc_wind_peak_kt", "fc_hrs_ge64kt"]]
ian = ian.merge(f48, on="fips", how="left")
bt_tr = fixes[(fixes.storm_id == IAN) & fixes.time.between("2022-09-26", "2022-10-01")].sort_values("time")
fc_tr = tracks[(tracks.storm_id == IAN) & (tracks.synoptic_time == syn48)].sort_values("tau")
fc_xy = ip._to_xy(fc_tr.lon, fc_tr.lat)
x0, y0, x1, _ = ian[ian.state == "FL"].total_bounds
x0, x1, y0, y1 = x0 - 30e3, x1 + 150e3, y0 - 30e3, y0 + 1000e3      # Florida and south Georgia, room for the track

fig, axes = plt.subplots(2, 3, figsize=(14, 11))
wnorm = mcolors.Normalize(20, 110); hnorm = mcolors.Normalize(0, 12); pnorm = mcolors.Normalize(0, 1)
panels = [(axes[0, 0], "wind_peak_kt_bt", wnorm, "Best track: peak sustained wind (kt)"),
          (axes[0, 1], "fc_wind_peak_kt", wnorm, f"Forecast from {syn48:%d %b %H}Z: peak wind (kt)"),
          (axes[0, 2], "peak_frac_clipped", pnorm, "Observed: peak share of customers out"),
          (axes[1, 0], "hrs_ge64kt_bt", hnorm, "Best track: hours ≥ 64 kt"),
          (axes[1, 1], "fc_hrs_ge64kt", hnorm, f"Forecast from {syn48:%d %b %H}Z: hours ≥ 64 kt")]
for ax, col, norm, title in panels:
    states.boundary.plot(ax=ax, color=AXIS, lw=0.5)
    ian.plot(column=col, ax=ax, cmap=SEQ, norm=norm, linewidth=0.1, edgecolor=SURFACE, missing_kwds={"color": GRID})
    ax.plot(bt_tr.x, bt_tr.y, color=INK, lw=1.6)
    if col.startswith("fc_"):
        ax.plot(fc_xy[:, 0], fc_xy[:, 1], color=ORANGE, lw=1.6, ls="--")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal", adjustable="box"); ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=10.5)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=ax, orientation="horizontal", fraction=0.04, pad=0.01)
ax = axes[1, 2]
ok = ian.dropna(subset=["wind_peak_kt_bt", "fc_wind_peak_kt"])
ax.scatter(ok.wind_peak_kt_bt, ok.fc_wind_peak_kt, s=14, color=BLUE, alpha=0.7, linewidth=0)
ax.plot([20, 110], [20, 110], color=MUTED, ls="--", lw=1)
ax.set_xlabel("best-track peak wind (kt)"); ax.set_ylabel("~48 h forecast peak wind (kt)")
ax.set_title("Forecast vs. best track, per county", loc="left", fontsize=10.5)
fig.legend(handles=[Line2D([], [], color=INK, lw=1.6, label="best track"),
                    Line2D([], [], color=ORANGE, lw=1.6, ls="--", label="48 h official forecast track")],
           loc="upper right", ncol=2)
fig.suptitle("Hurricane Ian (2022): the 48 h forecast put the core near Tampa; the storm hit Lee and Charlotte",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.savefig(FIG / "ian_bt_vs_48h_forecast.png"); plt.show()
""")

md(r"""
### `peak_frac` vs. modeled hours of ≥ 50 kt wind, colored by tree canopy
""")

code(r"""
d = pairs.dropna(subset=["hrs_ge50kt_bt", "tree_canopy_pct"]).sort_values("tree_canopy_pct")
fig, ax = plt.subplots(figsize=(8.5, 5.2))
norm = mcolors.Normalize(*np.nanpercentile(d.tree_canopy_pct, [2, 98]))
sc = ax.scatter(d.hrs_ge50kt_bt, d.peak_frac_clipped, c=d.tree_canopy_pct, cmap=SEQ, norm=norm, s=9, alpha=0.8, linewidth=0)
cb = fig.colorbar(sc, ax=ax); cb.set_label("tree canopy cover (%)")
ax.set_xlabel("modeled hours of sustained wind ≥ 50 kt (best track)"); ax.set_ylabel("peak share of customers out")
r_all = spearmanr(d.hrs_ge50kt_bt, d.peak_frac_clipped).statistic
exp = d[d.hrs_ge50kt_bt > 0]
med = exp.tree_canopy_pct.median()
hi, lo = exp[exp.tree_canopy_pct >= med], exp[exp.tree_canopy_pct < med]
ax.set_title(f"Outages rise with hours of damaging wind (ρ = {r_all:.2f})", loc="left")
ax.text(0.99, 0.04, f"pairs with any ≥50 kt hours: median peak_frac\n"
        f"canopy ≥ {med:.0f}%: {hi.peak_frac_clipped.median():.2f} (n={len(hi)})   canopy < {med:.0f}%: {lo.peak_frac_clipped.median():.2f} (n={len(lo)})",
        transform=ax.transAxes, ha="right", fontsize=8.5, color=INK2)
fig.savefig(FIG / "peak_frac_vs_hrs50_canopy.png"); plt.show()
""")

md(r"""
### `peak_frac` by ISO/RTO region and by utility ownership

Only pairs that the best-track wind model puts at **≥ 34 kt for at least one hour** are included, so that the groups are compared at similar hazard levels.
""")

code(r"""
d = pairs[pairs.hrs_ge34kt_bt > 0]
MIN_N = 10
small = {c: d[c].value_counts()[lambda s: s < MIN_N].to_dict() for c in ("iso_rto", "utility_ownership3")}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True, gridspec_kw={"width_ratios": [1.6, 1]})
for ax, col in [(axes[0], "iso_rto"), (axes[1], "utility_ownership3")]:
    g = d.dropna(subset=[col]).groupby(col).peak_frac_clipped
    levels = g.median()[g.size() >= MIN_N].sort_values(ascending=False).index
    data = [d.loc[d[col] == l, "peak_frac_clipped"] for l in levels]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=True,
                    flierprops=dict(marker="o", ms=2.5, mfc=MUTED, mec="none", alpha=0.5),
                    medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=AXIS), capprops=dict(color=AXIS))
    for b in bp["boxes"]:
        b.set(facecolor=BLUE_RAMP[2], edgecolor=BLUE)
    ax.set_xticks(range(1, len(levels) + 1), [f"{l.replace('Non-RTO ', 'Non-RTO\n')}\n(n={len(x):,})" for l, x in zip(levels, data)], fontsize=8.5)
    ax.grid(axis="x", visible=False); ax.set_title(f"by {col}", loc="left")
axes[0].set_ylabel("peak share of customers out")
fig.suptitle(f"peak_frac for pairs with ≥ 34 kt modeled winds (n = {len(d):,})", x=0.01, ha="left", fontsize=13, fontweight="bold")
dropped = "; ".join(f"{k} {n}" for c in small.values() for k, n in c.items())
if dropped:
    fig.text(0.01, -0.06, f"Groups with fewer than {MIN_N} pairs not shown: {dropped}.", fontsize=8.5, color=INK2)
fig.savefig(FIG / "peak_frac_by_rto_ownership.png"); plt.show()
""")

md(r"""
### Summary numbers (used in `data_inputs.md`)
""")

code(r"""
ws = wsp[["storm_id", "synoptic_time", "wsp_missing"]].drop_duplicates(["storm_id", "synoptic_time"])
pc = ps[~ps.psurge_inland]
summary = {
    "storms": len(storm_ids), "pairs": len(pairs), "counties": int(pairs.fips.nunique()),
    "forecast_rows": len(fcast), "advisories": int(fcast.groupby(["storm_id", "advisory_time"]).ngroups),
    "advisories_per_storm_median": float(adv.advisories.median()),
    "storms_short_forecast_history": adv[adv.max_lead_h < 18].assign(label=lambda x: x.name + " " + x.year.astype(str)).label.tolist(),
    "track_err_km": track["mean"].round(0).to_dict(), "int_mae_kt": inten.mae.round(1).to_dict(),
    "wsp_advisories_missing": int(ws.wsp_missing.sum()),
    "qpf_rows_missing_pct": round(100 * qpf.qpf_missing.mean(), 1),
    "coastal_counties": len(coastal), "psurge_coastal_rows_with_product_pct": round(100 * (~pc.psurge_no_product).mean(), 1),
    "psurge_storms_without_product": sorted(no_ps.name + " " + no_ps.year.astype(str)),
    "era5_gust_spearman": round(float(rho), 3),
    "era5_gust_median_bias_kt": round(float(np.median(v.gust_peak_kt_bt - v.era5_gust_kt_mean)), 1),
    "era5_gust_median_bias_core_kt": round(float(np.median(core.gust_peak_kt_bt - core.era5_gust_kt_mean)), 1),
    "substations": int(grid.n_substations.sum()), "tx_km": round(float(grid.tx_line_km.sum())),
    "road_km": round(float(rd.road_km.sum())), "roads_missing": int(rd.roads_missing.sum()),
    "census_key": ip.census_key() is not None,
    "acs_missing_pct": round(100 * pairs.acs_missing.mean(), 1),
    "eia_missing_pct": round(100 * pairs.eia_missing.mean(), 1),
    "reliability_missing_pct": round(100 * pairs.reliability_missing.mean(), 1),
    "utility_mix_missing_pct": round(100 * pairs.utility_mix_missing.mean(), 1),
    "util_share_mean": pairs[["util_share_iou", "util_share_coop", "util_share_public"]].mean().round(3).to_dict(),
    "ref_time_t34_pct": round(100 * (pairs.ref_time_kind == "t34_holland_bt").mean(), 1),
    "fc48_pairs_pct": round(100 * (~pairs.fc48_missing).mean(), 1),
    "fc48_storms": int(pairs.loc[~pairs.fc48_missing, "storm_id"].nunique()),
    "missing_pct": miss.missing_pct[miss.missing_pct > 0].sort_values(ascending=False).to_dict(),
    "forecast_missing_pct": fmiss[fmiss > 0].sort_values(ascending=False).to_dict(),
    "top_spearman": top.head(12).round(3).to_dict(),
    "n_features": len(FEATURES),
}
(OUT / "data_inputs_summary.json").write_text(json.dumps(summary, indent=1, default=str))
{k: v for k, v in summary.items() if k not in ("missing_pct", "forecast_missing_pct")}
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python (stat4243-m1)", "language": "python", "name": "stat4243-m1"}
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "data_inputs.ipynb")
