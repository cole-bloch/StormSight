"""Builds visualizations.ipynb, the Milestone 1 data description and visualization tour.

    .venv/bin/python tools/build_visualizations_notebook.py && \
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace visualizations.ipynb

The takeaways in TAKE were written after reading the executed outputs; rerun and re-read them if the data change.
"""
import sys

import nbformat as nbf

TAKE = {
    'sources': '19 of the 26 sources are available at forecast time. The other 7 are the label and its denominator, the best track and the wind model run on it, observed rain and soil moisture, and ERA5 gusts. Those 7 can only feed the hindcast upper bound or validation.',
    'tracks': 'Most landfalls are on the Gulf coast and in the Southeast, but several storms recurve up the East Coast into New England and the Midwest. That is why the study area covers 34 states. Of the 46 storms, 21 were tropical storms at mainland landfall and 10 were major hurricanes; Michael 2018 is the only Cat 5.',
    'per_year': '2020 alone supplies 11 storms and 2025 just one, so the 2022–2025 temporal holdout tests on only 12 storms. The 10 major hurricanes contribute 3,729 of the 10,567 pairs (35%), so a few storms carry much of the severe tail.',
    'label_hist': 'The label is strongly right-skewed (skewness 2.7). Only 2.9% of pairs are exact zeros, but 31% are below 1% and the median is 2.7%. At the other end, 7.2% of pairs (762, from 36 storms) reach at least 50% out. The spike at 1.0 is mostly the 250 pairs above 100% that were clipped. Any loss has to handle both the mass near zero and that cluster at full outage.',
    'cleaning': 'Each rule fixes a specific failure:\n- The doubled-reading fix lowers 122 pair peaks, cutting the summed peak customers out by 5.8%.\n- The denominator fallback removes 125 spurious values of `peak_frac` > 1.\n- The Connecticut fix and the full 2022 file recover 57 and 146 pairs that would otherwise be lost.',
    'sanity': "14 of the 18 state comparisons are within 25% of DOE, and several match exactly, because DOE builds its tables from EAGLE-I. Ian VA and Helene VA are flagged because only 12–14 Virginia counties fall inside our 300-km buffer. Michael AL is a snapshot lower bound. Michael GA (−35%) is the one real mismatch: DOE's Georgia figure came from the state EOC, and even our sum of county peaks (428k) is below it. EAGLE-I probably under-covered Georgia in 2018.",
    'ian': 'On the best track, modeled hours of ≥ 50-kt wind track the observed outages across Florida (Spearman 0.64 over FL counties). The advisory issued 46 h before mainland landfall put the track about 110 km too far north, toward Tampa Bay. Its wind field misses the hardest-hit counties (ρ 0.12), which is the forecast-error problem in a single picture.',
    'hrs50': 'Only 549 pairs (5%) see any modeled ≥ 50-kt wind. Their median peak share is 0.56, against 0.024 for everything else, and the median keeps rising with duration. Canopy adds little on its own: among those pairs, counties above the median canopy have a median of 0.59 against 0.54 below (ρ = 0.11).',
    'era5': "The wind model ranks counties much as ERA5 does (Spearman 0.74), but runs high: by a median of +4.9 kt overall and +9.6 kt within 100 km of the track, where ERA5's 0.25° grid smooths the core. Use the model's ranking and durations with confidence. Its absolute speeds are uncertain by about 10 kt.",
    'obs': 'Observed rain is right-skewed (median 64 mm, 90th percentile 137 mm) and correlates with outages (ρ 0.38), partly because heavy rain arrives with strong wind. Antecedent soil moisture shows no marginal signal (ρ −0.05). Surge probability is near zero for most coastal pairs, but where it is issued it correlates 0.36 with outages.',
    'nhc_err': 'Mean track error grows from 64 km at 24 h to 118 km at 48 h, 184 km at 72 h and 429 km at 120 h. Intensity error levels off near 10 kt MAE with almost no bias. By 72 h the position error is wider than the hurricane-force wind field of most storms, so forecast-time hazard features are much blurrier than their best-track versions.',
    'decay': 'On the same 8,347 pairs, the forecast wind field 12–24 h out carries as much rank signal as the best track (ρ 0.48–0.49 vs. 0.47). It then drops to 0.44 at 48 h and 0.39 at 72 h. The storm-level bootstrap intervals are about ±0.08 wide, because 46 storms is a small sample, so differences of a few hundredths between neighboring leads are not meaningful.',
    'leads': "Requiring an advisory at least 72 h before the county's reference time keeps 79% of pairs (32 storms); at 12 h it keeps 93% (40 storms). Six storms that formed right at the coast never have a pre-impact advisory: Bertha, Colin 2022, Danny, Emily, Imelda and Mindy. Forecast-based evaluation cannot include them.",
    'maps': "Each feature has its own geography:\n- Canopy cover and height peak in the Appalachians and New England.\n- Mobile homes and SVI are highest across the Gulf and Southeast.\n- Co-op service is concentrated in rural Texas, Kentucky and parts of the Southeast.\n- Low-lying land is confined to the coasts.\n\nSAIDI shows state-shaped blocks because it comes from each county's dominant utility.",
    'own_rto': 'Among pairs with modeled ≥ 34-kt winds, IOU-majority counties have a higher median outage (0.16) than co-op (0.10) or public (0.06) counties. MISO (Louisiana, Mississippi, Arkansas) stands out at 0.31. These comparisons are marginal and confounded: most MISO pairs come from strong Louisiana landfalls (Laura, Ida, Zeta, Delta), so storm intensity is mixed in with both region and ownership.',
    'corr': 'Hazard dominates. The best-track wind features reach ρ 0.46. The ~48 h forecast versions reach 0.36, and P(surge > 6 ft) reaches 0.40 among the coastal pairs where it exists. No exposure or vulnerability feature exceeds |ρ| 0.15 on its own. Several groups are nearly redundant internally: the wind peak, maximum and gust columns, and the per-km² density columns. If static features help, it will most likely be through interactions with hazard rather than marginally.',
    's2_rgb': "Cloud Score+ masking plus a 60-day median gives a clean pre-storm image, even in Florida's wet season. At 10 m the 2.56 km tiles show street grids, tree lines along roads and barrier-island development. That is the fine-scale vulnerability a county canopy percentage cannot capture, and what a CNN would have to add.",
    's2_avail': "Imagery availability is not the constraint. Every storm except Emily 2017 (87%) has a mostly clear pass for at least 90% of its counties, and only 103 pairs (1.0%) have none. The real limits are elsewhere: the three 2016 storms have L1C imagery only, from one satellite, and a county's pre-storm imagery barely changes from one storm to the next.",
    'patches': "A pair has a median of 110 candidate tiles (10th–90th percentile 54–216): 1.32 M in total, or 644 k with a cap of 64 per pair. Every tile in a pair shares the same county label, and there are only 1,677 distinct counties, so the CNN's effective sample size is far smaller than the tile count.",
    'missing': 'With not-applicable cells excluded, almost all remaining missingness is in two places: whole storms without a ~48 h forecast snapshot (17% of pairs, the dark columns), and P-Surge archive gaps on the coast. The static features are essentially complete: reliability is missing for 1.5–2.4% of pairs, the utility mix for 1.1% and soil moisture for 0.1%.',
    'gaps': 'Most items are approximations of vintage or method, not holes in the data. The biggest gaps are on the forecast side:\n- 21% of pairs lose the 72-h lead.\n- 47% of coastal pairs have no surge forecast.\n- 79% of pairs use the closest-approach fallback clock.',
    'leak': "All 29 tests pass. One is a perturbation test: corrupting Ian's future best track and its latest advisory leaves every earlier advisory's forecast features exactly unchanged. The two failures from the first runs were fixed, as logged in `DECISIONS.md` D8.",
}

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
take = lambda k: md(f"**Takeaway.** {TAKE[k]}") if TAKE[k] else md(f"**Takeaway.** _(pending: {k})_")

md(r"""
# StormSight: data description and visualization (Milestone 1)

This notebook is a guided tour of the data behind our county-level hurricane power-outage model. It runs top to bottom in a few minutes **from cached, processed files**:
- It imports the pipeline code (`outage_pipeline.py`, `inputs_pipeline.py`, `feature_sets.py`, `modeling_prep.py`, `leakage_check.py`, `label_check.py`). It does not download raw data.
- Every figure is also saved as PDF and PNG in `figures/paper/`.

Section by section:
- **A**: what we predict and the data sources.
- **B**: the storms.
- **C**: the label.
- **D**: the hazard inputs.
- **E**: the forecast products.
- **F**: exposure and vulnerability.
- **G**: correlations.
- **H**: imagery (the CV side).
- **I**: data quality, gaps and leakage checks.

No predictive models are trained here.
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
from matplotlib.patches import Patch, Rectangle
from scipy.stats import spearmanr, skew
from IPython.display import display

import outage_pipeline as op
import inputs_pipeline as ip
import feature_sets as fs
import modeling_prep as mp
import leakage_check as lc
import paper_style as ps
from paper_style import INK, INK2, MUTED, SURFACE, GRID, LAND, LAND_EDGE, BLUE, ORANGE, AQUA, RED, SEQ, DIV

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90); pd.set_option("display.max_rows", 80)
ps.apply()
OUT, PROC = ip.OUT, ip.PROC

# cached tables (built by data_inputs.ipynb, modeling_prep.py and label_check.py)
pairs = pd.read_parquet(OUT / "inputs_pairs.parquet")
fcast = pd.read_parquet(OUT / "inputs_forecast.parquet")
leads = pd.read_parquet(mp.LEADS_PATH)
folds = json.loads(mp.FOLDS_PATH.read_text())
errs = pd.read_parquet(OUT / "nhc_forecast_errors.parquet")
tracks = pd.read_parquet(OUT / "nhc_ofcl_tracks.parquet")
timing = pd.read_parquet(OUT / "storm_landfalls.parquet")
hurdat, counties, fixes, storms, denom = ip.load_context()
st = (storms.loc[sorted(pairs.storm_id.unique())].reset_index()
      .merge(timing[["storm_id", "us_mainland_landfall", "mainland_landfall_vmax_kt", "mainland_landfall_state"]], on="storm_id")
      .sort_values("landfall_time").set_index("storm_id"))
st["label"] = st.name + " " + st.year.astype(str)
st["intensity"] = st.mainland_landfall_vmax_kt.map(ps.intensity_class)
study = counties[counties["fips"].isin(pairs.fips)]
states = counties.dissolve("state")[["geometry"]].reset_index()
label_of = st.label.to_dict()
print(f"{len(st)} storms ({st.year.min()}-{st.year.max()}), {len(pairs):,} county-storm pairs, "
      f"{pairs.fips.nunique():,} counties in {pairs.state.nunique()} states; "
      f"{len(fcast):,} forecast rows from {fcast.groupby(['storm_id', 'advisory_time']).ngroups} NHC advisories")
""")

# ------------------------------------------------------------------ A
md(r"""
## A. Overview

**What we predict.** For each US-landfalling Atlantic tropical cyclone (2016–2025) and each nearby county, we predict the **peak share of the county's electricity customers without power**: `peak_frac` = peak customers out ÷ customers. The peak comes from DOE/ORNL **EAGLE-I** 15-minute outage data, over landfall − 1 day to landfall + 7 days.

**Unit of analysis.** The **county–storm pair**. A pair is a lower-48 county within 300 km of the storm's best track while the storm is at ≥ 34 kt, with a usable EAGLE-I label. That gives 46 storms and 10,567 pairs over 1,677 counties.

**Two ways to use the inputs**, kept strictly apart:
- **Hindcast** (`_bt`): the storm as it actually happened, from the best track and observed rain. This is the "perfect forecast" upper bound.
- **Forecast** (`fc_`, `wsp`, `qpf72`, `psurge`): only what NHC and WPC had published at an advisory time, 12–72 h before the wind reached the county. This is the operational target.

Static exposure and vulnerability features are available at forecast time and go with both.

Below is every data source, and whether it would be available at forecast time.
""")

code(r"""
Y, N = "Y", "N"
sources = pd.DataFrame([
    ("EAGLE-I outages (label)", "DOE / ORNL", "county, 15 min", "2014-2025", "N (label)"),
    ("EAGLE-I modeled customer counts (MCC)", "DOE / ORNL", "county", "static", "N (label denominator)"),
    ("HURDAT2 best track", "NHC", "6-hourly fixes + landfall points", "2014-2025", "N (hindcast)"),
    ("Holland wind model on the best track", "this project", "10 km points, 30 min", "2014-2025", "N (hindcast)"),
    ("NHC official forecasts (ATCF a-deck OFCL)", "NHC", "per advisory, 0-120 h leads", "2014-2025", Y),
    ("Holland wind model on each forecast", "this project", "10 km points, 30 min", "2014-2025", Y),
    ("Wind speed probabilities (34/50/64 kt)", "NHC", "5 km bands (0.1 deg in 2016)", "2016-2025", Y),
    ("P-Surge: P(surge > 3 / 6 ft)", "NHC / MDL", "coastal grid, per advisory", "2016-2025 (when issued)", Y),
    ("WPC 72-h rain forecast (QPF)", "NOAA WPC", "~5 km, 6-h steps", "2014-2025", Y),
    ("IMERG V07 observed rain", "NASA GPM", "0.1 deg, 30 min", "2014-2025", "N (observed)"),
    ("ERA5-Land soil moisture (7 d before arrival)", "ECMWF", "0.1 deg, daily", "2014-2025", "N (as built)"),
    ("ERA5 10-m wind gust (validation only)", "ECMWF", "0.25 deg, hourly", "2014-2025", "N (not a feature)"),
    ("Population estimates", "Census PEP", "county, annual", "2014-2025", Y),
    ("ACS 5-year (mobile homes, year built, age 65+, income)", "Census", "county, annual", "2015-2024 releases", Y),
    ("Social Vulnerability Index", "CDC / ATSDR", "county, biennial", "2014-2022 releases", Y),
    ("Annual NLCD land cover", "USGS (sat-io mirror)", "30 m (reduced at 90 m)", "1985-2025", Y),
    ("Tree canopy cover", "USFS TCC 2025-6", "30 m (reduced at 90 m)", "1985-2025", Y),
    ("Canopy height", "Meta / WRI", "1 m (reduced at 100 m)", "single vintage (2009-2020 imagery)", Y),
    ("Elevation, % land below 3 m", "USGS 3DEP", "10 m (reduced at 90 m)", "static", Y),
    ("Substations", "OpenStreetMap (Overpass)", "points", "2026 snapshot", "Y (vintage approx.)"),
    ("Transmission lines", "HIFLD", "lines", "current snapshot", "Y (vintage approx.)"),
    ("Roads (distribution-line proxy)", "Census TIGER/Line", "lines", "2015", Y),
    ("Utilities: ownership, SAIDI/SAIFI, ISO/RTO", "EIA-861", "utility x state, annual", "2014-2024", Y),
    ("Retail service territories", "HIFLD / ORNL", "polygons", "2022", Y),
    ("Block-group population centers", "Census 2020", "block group", "2020", Y),
    ("Sentinel-2 imagery (CV side)", "ESA Copernicus via Earth Engine", "10 m, ~5-day revisit", "2015- (L2A from 2017)", "Y (pre-storm)"),
], columns=["source", "provider", "resolution", "years", "available at forecast time"])
display(sources.style.hide(axis="index"))
print(sources["available at forecast time"].str[0].value_counts().to_string())
""")
take("sources")

# ------------------------------------------------------------------ B
md(r"""
## B. Storms

The 46 modeling storms span 2016–2025. Each is colored by its intensity at **US mainland landfall**: the first landfall outside the Florida Keys and Dry Tortugas. For Ian that is Cayo Costa rather than the Dry Tortugas (`DECISIONS.md` D3). Only track points at ≥ 34 kt are drawn.
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 6.6))
states.plot(ax=ax, rasterized=True, color=LAND, edgecolor=LAND_EDGE, linewidth=0.5)
study.plot(ax=ax, rasterized=True, color="#dcdbd3", edgecolor="none")
states.boundary.plot(ax=ax, rasterized=True, color=SURFACE, linewidth=0.8)
colors = dict(zip([c[0] for c in ps.INTENSITY], ps.INTENSITY_COLORS))
for sid, s in st.sort_values("mainland_landfall_vmax_kt").iterrows():
    f = fixes[(fixes.storm_id == sid) & fixes.time.between(s.win_start - pd.Timedelta(days=3), s.win_end) & (fixes.vmax_kt >= 34)]
    ax.plot(f.x, f.y, color=colors[s.intensity], lw=1.6 if s.intensity in ("Cat 4", "Cat 5") else 1.1, alpha=0.95,
            solid_capstyle="round")
offsets = {"AL092022": (14, -4), "AL142018": (-78, 14), "AL092021": (-30, -22), "AL092024": (12, 10),
           "AL022024": (-60, -20), "AL112017": (16, -20)}
for sid, off in offsets.items():
    f = fixes[(fixes.storm_id == sid) & (fixes.time == st.at[sid, "us_mainland_landfall"])]
    if len(f):
        ax.annotate(st.at[sid, "label"], (f.x.iloc[0], f.y.iloc[0]), xytext=off, textcoords="offset points",
                    fontsize=8, color=INK, fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.15", "fc": SURFACE, "ec": "none", "alpha": 0.8},
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6})
x0, y0, x1, y1 = study.total_bounds
ax.set_xlim(x0 - 100e3, x1 + 150e3); ax.set_ylim(y0 - 120e3, y1 + 60e3); ps.map_axes(ax)
n_by = st.intensity.value_counts()
ax.legend(handles=[Line2D([], [], color=c, lw=2.5, label=f"{k} ({n_by.get(k, 0)})") for k, c in colors.items()],
          title="intensity at mainland landfall", loc="upper left", title_fontsize=8.5)
ax.set_title(f"{len(st)} storms and the {len(study):,} study counties (grey)")
ps.save(fig, "B1_storm_tracks"); plt.show()
""")
take("tracks")

code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [2.2, 1]})
yrs = range(st.year.min(), st.year.max() + 1)
tab = pd.crosstab(st.year, st.intensity).reindex(index=yrs, columns=[c[0] for c in ps.INTENSITY], fill_value=0)
bottom = np.zeros(len(tab))
for k, c in colors.items():
    a1.bar(tab.index, tab[k], bottom=bottom, color=c, width=0.72, edgecolor=SURFACE, linewidth=1, label=k)
    bottom += tab[k].values
for x, n in zip(tab.index, bottom):
    a1.text(x, n + 0.1, f"{int(n)}", ha="center", va="bottom", fontsize=8, color=INK2)
a1.set_xticks(list(yrs)); a1.set_ylabel("storms"); a1.grid(axis="x", visible=False)
a1.set_title("Modeling storms per landfall year")
a1.legend(ncol=5, loc="upper left", fontsize=8)
a1.set_ylim(0, bottom.max() + 2)
cnt = st.intensity.value_counts().reindex(colors.keys())
pp = pairs.merge(st[["intensity"]], left_on="storm_id", right_index=True).intensity.value_counts().reindex(colors.keys())
a2.barh(range(len(cnt)), cnt.values, color=list(colors.values()), height=0.65)
for i, (n, p) in enumerate(zip(cnt.values, pp.values)):
    a2.text(n + 0.3, i, f"{n} storm{'s' if n != 1 else ''} · {p:,} pairs", va="center", fontsize=8, color=INK2)
a2.set_yticks(range(len(cnt)), cnt.index); a2.invert_yaxis(); a2.set_xlim(0, cnt.max() * 2.1)
a2.set_xlabel("storms"); a2.grid(axis="y", visible=False); a2.set_title("By landfall category")
fig.tight_layout(); ps.save(fig, "B2_storms_per_year_category"); plt.show()
print(st[["label", "mainland_landfall_state", "mainland_landfall_vmax_kt", "intensity"]].assign(
    pairs=pairs.storm_id.value_counts()).to_string())
""")
take("per_year")

# ------------------------------------------------------------------ C
md(r"""
## C. Labels

`peak_frac` is the peak share of a county's customers out. It is the target the model has to predict. Values are clipped to [0, 1] in `peak_frac_clipped`; 250 pairs exceed 1 because of denominator noise. Its shape drives the choice of loss: many zeros, a long right tail, and a small but important set of near-total blackouts.
""")

code(r"""
y = pairs.peak_frac_clipped
pos = y[y > 0]
stats = pd.Series({
    "pairs": len(y), "share exactly 0": (y == 0).mean(), "share < 1%": (y < 0.01).mean(),
    "median": y.median(), "mean": y.mean(), "90th percentile": y.quantile(0.9), "99th percentile": y.quantile(0.99),
    "skewness": skew(y), "share >= 20%": (y >= 0.2).mean(), "share >= 50%": (y >= 0.5).mean(),
    "pairs >= 50%": int((y >= 0.5).sum()), "storms with a pair >= 50%": pairs.loc[y >= 0.5, "storm_id"].nunique(),
})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
a1.hist(y, bins=np.linspace(0, 1, 51), color=BLUE, edgecolor=SURFACE, linewidth=0.6)
a1.axvline(0.5, color=INK2, lw=0.8, ls="--"); a1.text(0.51, a1.get_ylim()[1] * 0.9, "≥ 50%", fontsize=8, color=INK2)
a1.set_xlabel("peak share of customers out"); a1.set_ylabel("pairs"); a1.set_title("Linear scale")
a2.hist(pos, bins=np.logspace(np.log10(max(pos.min(), 1e-5)), 0, 51), color=BLUE, edgecolor=SURFACE, linewidth=0.6)
a2.set_xscale("log"); a2.set_xlabel("peak share of customers out (log; zeros not shown)"); a2.set_title(
    f"Log scale: {(y == 0).sum():,} exact zeros not shown")
a2.axvline(0.5, color=INK2, lw=0.8, ls="--")
fig.tight_layout(); ps.save(fig, "C1_label_distribution"); plt.show()
stats.to_frame("value").style.format(lambda v: f"{v:,.3f}" if isinstance(v, float) and v < 10 else f"{v:,.0f}")
""")
take("label_hist")

md(r"""
### Label cleaning, before and after

Every cleaning rule was applied in `outage_pipeline.build_labels`. The counts below are recomputed over the candidate pairs of the 46 modeling storms, from the cached EAGLE-I extracts (`label_check.cleaning_summary`).
""")

code(r"""
clean = pd.read_csv(OUT / "label_cleaning_steps.csv")
display(clean.style.hide(axis="index").set_properties(**{"text-align": "left"}))
""")
take("cleaning")

md(r"""
### Label sanity check against DOE situation reports

For five major storms, we compare our EAGLE-I peaks with each state's peak in the **DOE situation reports**, read from the PDFs. Ours is the **simultaneous** state peak: the maximum over time of the summed 15-min county outages, over our modeling-pair counties only. Some DOE numbers are snapshot counts rather than peaks; those are treated as lower bounds. A pair is flagged when it is more than 25% off.
""")

code(r"""
san = pd.read_csv(OUT / "label_sanity_check.csv")
fig, ax = plt.subplots(figsize=(6.4, 5.2))
lim = [3e4, 4e6]
ax.fill_between(lim, [l * 0.75 for l in lim], [l * 1.25 for l in lim], color=GRID, alpha=0.7, lw=0, label="within ±25%")
ax.plot(lim, lim, color=INK2, lw=0.8)
for kind, m, c in [("peak", "o", BLUE), ("lower bound", "^", ORANGE)]:
    d = san[san.reference_kind == kind]
    ax.scatter(d.reference, d.simultaneous_peak, marker=m, s=46, color=c, edgecolor=SURFACE, linewidth=1.2, zorder=3,
               label=f"DOE {kind}" + (" (snapshot)" if kind != "peak" else ""))
for _, r in san.iterrows():
    if r.flag or r.reference > 2e6:
        ax.annotate(f"{r.storm.split()[0]} {r.state}", (r.reference, r.simultaneous_peak), xytext=(5, -3),
                    textcoords="offset points", fontsize=7.5, color=INK if r.flag else INK2,
                    fontweight="bold" if r.flag else "normal")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("DOE situation report: customers out"); ax.set_ylabel("ours: simultaneous state peak (EAGLE-I)")
ax.legend(loc="upper left"); ax.set_title("Our labels vs. DOE state peaks")
ps.save(fig, "C2_label_sanity_check"); plt.show()
display(san.drop(columns="source").style.hide(axis="index").format(
    {"simultaneous_peak": "{:,.0f}", "sum_county_peaks": "{:,.0f}", "reference": "{:,.0f}", "pct_diff": "{:+.1f}%"}))
""")
take("sanity")

# ------------------------------------------------------------------ D
md(r"""
## D. Hazard

The main hazard input is a **parametric (Holland-type) wind field**. We run it on the best track (hindcast) and on every NHC forecast track, at 10-km points inside each county, every 30 minutes. From it we summarize:
- the peak sustained wind and gust;
- the hours above 34, 50 and 64 kt.

Hurricane Ian shows how the label, the hindcast wind and a 2-day-ahead forecast compare county by county.
""")

code(r"""
sid = "AL092022"
ian = pairs[pairs.storm_id == sid]
adv = fcast[fcast.storm_id == sid].drop_duplicates("advisory_time")
a48 = adv.loc[(adv.lead_to_mainland_h - 48).abs().idxmin()]
f48 = fcast[(fcast.storm_id == sid) & (fcast.advisory_time == a48.advisory_time)]
g = study.merge(ian[["fips", "peak_frac_clipped", "hrs_ge50kt_bt"]], on="fips").merge(
    f48[["fips", "fc_hrs_ge50kt"]], on="fips", how="left")
bt = fixes[(fixes.storm_id == sid) & fixes.time.between(pd.Timestamp("2022-09-26"), pd.Timestamp("2022-10-01"))]
ftr = tracks[(tracks.storm_id == sid) & (tracks.synoptic_time == a48.synoptic_time)].sort_values("tau")
fxy = ip._to_xy(ftr.lon, ftr.lat)
fl = study[study.state == "FL"].total_bounds
fig, axes = plt.subplots(1, 3, figsize=(12, 5.2))
hmax = float(np.nanmax([g.hrs_ge50kt_bt.max(), g.fc_hrs_ge50kt.max()]))
panels = [("peak_frac_clipped", "Observed peak share out (EAGLE-I)", mcolors.Normalize(0, 1), "share of customers"),
          ("hrs_ge50kt_bt", "Best track: modeled hours ≥ 50 kt", mcolors.Normalize(0, hmax), "hours"),
          ("fc_hrs_ge50kt", f"Forecast issued {a48.advisory_time:%d %b %H}Z ({a48.lead_to_mainland_h:.0f} h ahead)",
           mcolors.Normalize(0, hmax), "hours")]
for ax, (col, title, norm, unit) in zip(axes, panels):
    states.plot(ax=ax, rasterized=True, color=LAND, edgecolor=LAND_EDGE, lw=0.4)
    g.plot(ax=ax, rasterized=True, column=col, cmap=SEQ, norm=norm, edgecolor=SURFACE, linewidth=0.15)
    states.boundary.plot(ax=ax, rasterized=True, color=MUTED, lw=0.4)
    if col == "hrs_ge50kt_bt":
        ax.plot(bt.x, bt.y, color=ORANGE, lw=1.8)
    if col == "fc_hrs_ge50kt":
        ax.plot(fxy[:, 0], fxy[:, 1], color=ORANGE, lw=1.8, ls="--")
        ax.plot(bt.x, bt.y, color=INK2, lw=0.9, alpha=0.7)
    ax.set_xlim(fl[0] - 60e3, fl[2] + 150e3); ax.set_ylim(fl[1] - 40e3, fl[1] + 960e3); ps.map_axes(ax)
    ax.set_title(title, fontsize=9.5)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=ax, orientation="horizontal", fraction=0.04, pad=0.02)
    cb.set_label(unit, fontsize=8); cb.outline.set_visible(False)
fig.legend(handles=[Line2D([], [], color=ORANGE, lw=1.8, label="best track"),
                    Line2D([], [], color=ORANGE, lw=1.8, ls="--", label="forecast track"),
                    Line2D([], [], color=INK2, lw=0.9, label="best track (for reference)")],
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Hurricane Ian (2022): label vs. hindcast vs. 2-day forecast wind duration", x=0.01, ha="left",
             fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 0.97)); ps.save(fig, "D1_ian_label_hindcast_forecast"); plt.show()
fl_ian = g[g.fips.str.startswith("12")]
print(f"FL counties: Spearman(peak_frac, best-track hrs≥50) = {spearmanr(fl_ian.peak_frac_clipped, fl_ian.hrs_ge50kt_bt)[0]:.2f}; "
      f"with the {a48.lead_to_mainland_h:.0f}-h forecast = {spearmanr(fl_ian.peak_frac_clipped, fl_ian.fc_hrs_ge50kt, nan_policy='omit')[0]:.2f}")
print(f"forecast track error at the mainland landfall time: "
      f"{errs[(errs.storm_id == sid) & (errs.synoptic_time == a48.synoptic_time)].set_index('tau').track_err_km.round(0).to_dict()}")
""")
take("ian")

code(r"""
d = pairs[["hrs_ge50kt_bt", "peak_frac_clipped", "tree_canopy_pct"]].dropna()
w = d[d.hrs_ge50kt_bt > 0]
z = d[d.hrs_ge50kt_bt == 0]
fig, ax = plt.subplots(figsize=(8, 4.6))
order = w.tree_canopy_pct.sort_values().index
sc = ax.scatter(w.hrs_ge50kt_bt[order], w.peak_frac_clipped[order], c=w.tree_canopy_pct[order], cmap=SEQ, s=18,
                vmin=d.tree_canopy_pct.quantile(0.02), vmax=d.tree_canopy_pct.quantile(0.98), edgecolor=SURFACE, linewidths=0.4)
bins = [0, 1, 2, 4, 6, 8, 11, 17]
mid = w.groupby(pd.cut(w.hrs_ge50kt_bt, bins), observed=True).agg(x=("hrs_ge50kt_bt", "median"), y=("peak_frac_clipped", "median"))
ax.plot(mid.x, mid.y, color=ORANGE, lw=2.2, marker="o", ms=5, label="median by duration bin")
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.set_label("tree canopy (%)"); cb.outline.set_visible(False)
ax.set_xlabel("modeled hours of sustained wind ≥ 50 kt, county mean (best track)"); ax.set_ylabel("peak share of customers out")
ax.set_xlim(0, None); ax.legend(loc="lower right")
ax.set_title(f"Outages rise with the duration of damaging wind ({len(w):,} pairs with any ≥ 50 kt;\n"
             f"the other {len(z):,} pairs have median peak share {z.peak_frac_clipped.median():.3f})", fontsize=10)
ps.save(fig, "D2_peak_frac_vs_hours50_canopy"); plt.show()
hi_c, lo_c = w.tree_canopy_pct >= w.tree_canopy_pct.median(), w.tree_canopy_pct < w.tree_canopy_pct.median()
print(f"pairs with any modeled ≥50 kt: {len(w):,} ({len(w) / len(d):.0%}); median peak_frac there {w.peak_frac_clipped.median():.2f} "
      f"vs {d[d.hrs_ge50kt_bt == 0].peak_frac_clipped.median():.3f} without")
print(f"among ≥50-kt pairs, median peak_frac: canopy above median {w[hi_c].peak_frac_clipped.median():.2f}, below {w[lo_c].peak_frac_clipped.median():.2f}")
print(f"Spearman(hrs≥50, peak_frac) = {spearmanr(d.hrs_ge50kt_bt, d.peak_frac_clipped)[0]:.2f}; "
      f"partial check, Spearman(canopy, peak_frac | hrs≥50>0) = {spearmanr(w.tree_canopy_pct, w.peak_frac_clipped)[0]:.2f}")
""")
take("hrs50")

code(r"""
v = pairs[["gust_peak_kt_bt", "era5_gust_kt_mean", "dist_km_bt"]].dropna()
rho = spearmanr(v.gust_peak_kt_bt, v.era5_gust_kt_mean)[0]
bias = np.median(v.gust_peak_kt_bt - v.era5_gust_kt_mean)
core = v[v.dist_km_bt <= 100]
fig, ax = plt.subplots(figsize=(5.6, 5.2))
far = v.dist_km_bt > 100
ax.scatter(v.era5_gust_kt_mean[far], v.gust_peak_kt_bt[far], s=6, alpha=0.35, color=BLUE, linewidths=0, label="> 100 km from track")
ax.scatter(v.era5_gust_kt_mean[~far], v.gust_peak_kt_bt[~far], s=8, alpha=0.6, color=ORANGE, linewidths=0, label="≤ 100 km from track")
m = max(v.era5_gust_kt_mean.max(), v.gust_peak_kt_bt.max()) * 1.03
ax.plot([0, m], [0, m], color=INK2, lw=0.8); ax.text(m * 0.8, m * 0.84, "1:1", fontsize=8, color=INK2)
ax.set_xlim(0, m); ax.set_ylim(0, m)
ax.set_xlabel("ERA5 peak 10-m gust, county mean (kt)"); ax.set_ylabel("Holland model peak gust, best track (kt)")
ax.legend(loc="upper left", markerscale=2.5)
ax.set_title("Wind model vs. ERA5 reanalysis gusts")
ps.save(fig, "D3_holland_vs_era5_gust"); plt.show()
print(f"n = {len(v):,}; Spearman {rho:.2f}; median bias (Holland - ERA5) {bias:+.1f} kt overall, "
      f"{np.median(core.gust_peak_kt_bt - core.era5_gust_kt_mean):+.1f} kt within 100 km")
""")
take("era5")

code(r"""
coastal_ps = pairs[pairs.coastal & pairs.fc48_psurge3_mean_pct.notna()]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
a = axes[0]; a.hist(pairs.rain_obs_mm_max.dropna(), bins=50, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
a.set_xlabel("IMERG storm-total rain, county max (mm)"); a.set_ylabel("pairs"); a.set_title("Observed rainfall")
a.set_xlim(0, pairs.rain_obs_mm_max.quantile(0.999))
a = axes[1]; a.hist(pairs.soil_moisture_7d.dropna(), bins=50, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
a.set_xlabel("ERA5-Land soil water, 7 d before (m³/m³)"); a.set_title("Antecedent soil moisture")
a = axes[2]; a.hist(coastal_ps.fc48_psurge3_mean_pct, bins=np.linspace(0, 100, 41), color=BLUE, edgecolor=SURFACE, linewidth=0.5)
a.set_yscale("log"); a.set_xlim(0, 70); a.set_xlabel("P(surge > 3 ft), county mean (%), ~48 h forecast")
a.set_title(f"Surge (coastal, n = {len(coastal_ps):,}; log count)")
fig.tight_layout(); ps.save(fig, "D4_rain_soil_surge"); plt.show()
for c in ["rain_obs_mm_max", "soil_moisture_7d"]:
    print(f"{c}: median {pairs[c].median():.3g}, 90th pct {pairs[c].quantile(.9):.3g}, Spearman with peak_frac "
          f"{spearmanr(pairs[c], pairs.peak_frac_clipped, nan_policy='omit')[0]:.2f}")
print(f"surge: {(coastal_ps.fc48_psurge3_mean_pct > 10).mean():.0%} of coastal snapshot pairs have mean P(>3 ft) > 10%; "
      f"Spearman with peak_frac {spearmanr(coastal_ps.fc48_psurge3_mean_pct, coastal_ps.peak_frac_clipped)[0]:.2f}")
""")
take("obs")

# ------------------------------------------------------------------ E
md(r"""
## E. Forecast products

What a forecaster actually has is the NHC official forecast, not the best track. This section shows three things:
- how wrong those forecasts were for our storms;
- how much of the hindcast wind signal survives at each lead time;
- how many pairs each lead time keeps.

Lead buckets are measured on each county's own clock, `ref_time_bt`. That is when best-track 34-kt wind reaches the county centroid, or its closest approach when 34 kt never arrives (`DECISIONS.md` D4–D5).
""")

code(r"""
e = errs[errs.tau.isin([12, 24, 36, 48, 72, 96, 120])]
agg = e.groupby("tau").agg(track_mean=("track_err_km", "mean"), track_q25=("track_err_km", lambda s: s.quantile(.25)),
                           track_q75=("track_err_km", lambda s: s.quantile(.75)),
                           int_mae=("int_err_kt", lambda s: s.abs().mean()), int_bias=("int_err_kt", "mean"),
                           n=("track_err_km", "size"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
a1.fill_between(agg.index, agg.track_q25, agg.track_q75, color=BLUE, alpha=0.18, lw=0, label="interquartile range")
a1.plot(agg.index, agg.track_mean, color=BLUE, marker="o", ms=5, label="mean")
for t, v in agg.track_mean.items():
    if t in (24, 48, 72, 120):
        a1.annotate(f"{v:.0f} km", (t, v), xytext=(-8, 8), textcoords="offset points", fontsize=8, color=INK2)
a1.set_xlabel("forecast lead (h)"); a1.set_ylabel("track error (km)"); a1.set_title("Track error"); a1.legend(loc="upper left")
a2.plot(agg.index, agg.int_mae, color=BLUE, marker="o", ms=5, label="mean absolute error")
a2.plot(agg.index, agg.int_bias, color=ORANGE, marker="s", ms=5, label="mean bias (forecast − best track)")
a2.axhline(0, color=INK2, lw=0.6)
a2.set_xlabel("forecast lead (h)"); a2.set_ylabel("intensity error (kt)"); a2.set_title("Intensity error")
a2.legend(loc="center right"); a2.set_ylim(-2, 13)
for a in (a1, a2):
    a.set_xticks([12, 24, 36, 48, 72, 96, 120])
fig.tight_layout(); ps.save(fig, "E1_nhc_error_vs_lead"); plt.show()
agg.round(1)
""")
take("nhc_err")

code(r"""
lab = pairs.set_index(["storm_id", "fips"])[["peak_frac_clipped", "wind_peak_kt_bt"]]
L = leads.join(lab, on=["storm_id", "fips"])
common = L.groupby(["storm_id", "fips"]).lead_bucket_h.nunique().eq(len(mp.LEAD_BUCKETS))
common = set(common[common].index)
rng = np.random.default_rng(1)

def rho_ci(df, x, n_boot=300):
    df = df[[x, "peak_frac_clipped", "storm_id"]].dropna()
    r = spearmanr(df[x], df.peak_frac_clipped)[0]
    by = {s: g for s, g in df.groupby("storm_id")}
    ids = np.array(list(by))
    boots = []
    for _ in range(n_boot):                       # storm-level (cluster) bootstrap
        b = pd.concat([by[s] for s in rng.choice(ids, len(ids))])
        boots.append(spearmanr(b[x], b.peak_frac_clipped)[0])
    return r, *np.percentile(boots, [2.5, 97.5])

rows = []
for name, keep in [("pairs available at every lead", lambda d: d[[k in common for k in zip(d.storm_id, d.fips)]]),
                   ("all pairs available at that lead", lambda d: d)]:
    base_bt = keep(L[L.lead_bucket_h == 12])
    rows.append((name, "best track", *rho_ci(base_bt, "wind_peak_kt_bt"), len(base_bt)))
    for b in sorted(mp.LEAD_BUCKETS):
        d = keep(L[L.lead_bucket_h == b])
        rows.append((name, f"{b} h", *rho_ci(d, "fc_wind_peak_kt"), len(d)))
dec = pd.DataFrame(rows, columns=["sample", "input", "rho", "lo", "hi", "n"])
fig, ax = plt.subplots(figsize=(7.5, 3.8))
xs = {k: i for i, k in enumerate(["best track", "12 h", "24 h", "48 h", "72 h"])}
for (name, g), c, m, dx in zip(dec.groupby("sample", sort=False), [BLUE, ORANGE], ["o", "s"], [-0.08, 0.08]):
    x = g.input.map(xs) + dx
    ax.errorbar(x, g.rho, yerr=[g.rho - g.lo, g.hi - g.rho], color=c, marker=m, ms=6, lw=1.8, capsize=3, label=name)
    for xi, r in zip(x, g.rho):
        ax.text(xi + (0.1 if dx > 0 else -0.1), r, f"{r:.2f}", fontsize=7.5, color=INK2, va="center",
                ha="left" if dx > 0 else "right")
ax.set_xticks(list(xs.values()), list(xs.keys()))
ax.set_xlabel("wind input (best track, or the NHC forecast issued this far before the county's reference time)")
ax.set_ylabel("Spearman ρ with peak_frac"); ax.legend(loc="lower left")
ax.set_title("How the modeled-wind signal decays with forecast lead")
ps.save(fig, "E2_spearman_decay_by_lead"); plt.show()
print("95% intervals from a storm-level bootstrap (300 resamples).")
dec.round(3)
""")
take("decay")

code(r"""
rep = mp.lead_report(leads, pairs)
fig, ax = plt.subplots(figsize=(7.5, 3.0))
ax.barh(range(len(rep)), [len(pairs)] * len(rep), color=GRID, height=0.6, label=f"all {len(pairs):,} pairs")
ax.barh(range(len(rep)), rep.pairs, color=BLUE, height=0.6, label="with an eligible advisory")
for i, r in rep.iterrows():
    ax.text(len(pairs) + 120, i, f"{r.pairs:,} pairs ({r.pairs_pct:.0f}%) · {r.storms} storms", va="center", fontsize=8, color=INK2)
ax.set_yticks(range(len(rep)), [f"≥ {b} h" for b in rep.lead_bucket_h]); ax.invert_yaxis()
ax.set_xlim(0, len(pairs) * 1.5); ax.set_xlabel("county–storm pairs with an eligible pre-impact advisory")
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
ax.grid(axis="y", visible=False); ax.set_title("Pairs available per lead bucket")
ps.save(fig, "E3_pairs_per_lead_bucket"); plt.show()
display(rep.style.hide(axis="index"))
""")
take("leads")

# ------------------------------------------------------------------ F
md(r"""
## F. Exposure and vulnerability

These static county features are available at forecast time. The maps show each county's most recent vintage, which is the year before its latest storm. The boxplots compare outage severity across utility types and grid regions. To hold the hazard roughly fixed, they use only pairs that saw modeled ≥ 34 kt winds.
""")

code(r"""
latest = pairs.sort_values("vintage").groupby("fips").last()
gm = study.merge(latest, left_on="fips", right_index=True, suffixes=("", "_p"))
maps = [("tree_canopy_pct", "Tree canopy (%)", False), ("canopy_height_m", "Mean canopy height (m)", False),
        ("pct_mobile_homes", "Housing units that are mobile homes (%)", False), ("svi_overall", "Social Vulnerability Index", False),
        ("util_share_coop", "Population served by co-ops (share)", False), ("saidi_noMED", "SAIDI without major events (min/yr)", False),
        ("pop_density_per_km2", "Population density (per km², log)", True), ("pct_below_3m", "Land below 3 m elevation (%)", False)]
fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
for ax, (col, title, log) in zip(axes.flat, maps):
    v = gm[col]
    norm = (mcolors.LogNorm(max(v.quantile(0.02), 1e-3), v.quantile(0.98)) if log
            else mcolors.PowerNorm(0.4, 0, v.quantile(0.98)) if col == "pct_below_3m"      # most counties are ~0
            else mcolors.Normalize(v.quantile(0.02), v.quantile(0.98)))
    states.plot(ax=ax, rasterized=True, color=LAND, edgecolor=LAND_EDGE, lw=0.3)
    gm.plot(ax=ax, rasterized=True, column=col, cmap=SEQ, norm=norm, edgecolor="none", missing_kwds={"color": "#c9c8c0", "hatch": "////", "edgecolor": SURFACE})
    states.boundary.plot(ax=ax, rasterized=True, color=SURFACE, lw=0.4)
    x0, y0, x1, y1 = study.total_bounds; ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ps.map_axes(ax)
    ax.set_title(title, fontsize=9.5)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=SEQ), ax=ax, orientation="horizontal", fraction=0.045, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5)
fig.suptitle("Static exposure and vulnerability features (hatched grey = missing)", x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout(); ps.save(fig, "F1_static_feature_maps"); plt.show()
print({c: f"{gm[c].isna().sum()} counties missing" for c, _, _ in maps})
""")
take("maps")

code(r"""
hz = pairs[pairs.hrs_ge34kt_bt > 0].copy()
hz["util_majority_type"] = hz.util_majority_type.map({"iou": "investor-owned", "coop": "cooperative", "public": "public / municipal"})
hz["coop_band"] = pd.cut(hz.util_share_coop, [-0.01, 0.1, 0.5, 1.0], labels=["co-op < 10%", "co-op 10–50%", "co-op > 50%"])
MIN_N = 30
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.6]})
for ax, col, title in [(axes[0], "util_majority_type", "Majority utility type (by population)"),
                       (axes[1], "coop_band", "Co-op share of population"),
                       (axes[2], "iso_rto", "ISO / RTO region")]:
    grp = hz.groupby(col, observed=True).peak_frac_clipped
    keep = [k for k, s in grp if len(s) >= MIN_N]
    if col != "coop_band":                                   # bands keep their natural order
        keep = sorted(keep, key=lambda k: grp.get_group(k).median(), reverse=True)
    data = [grp.get_group(k).values for k in keep]
    bp = ax.boxplot(data, vert=True, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops={"color": ORANGE, "lw": 2}, boxprops={"facecolor": "#cde2fb", "edgecolor": BLUE},
                    whiskerprops={"color": BLUE}, capprops={"color": BLUE})
    ax.set_xticks(range(1, len(keep) + 1), [f"{str(k).replace('Non-RTO ', 'Non-RTO\n')}\nn={len(d):,}" for k, d in zip(keep, data)], fontsize=8)
    ax.set_title(title, fontsize=10); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("peak share of customers out")
fig.suptitle(f"Outage severity by utility ownership and grid region (pairs with modeled ≥ 34 kt, n = {len(hz):,}; whiskers 1.5 IQR, outliers hidden)",
             x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fig.tight_layout(); ps.save(fig, "F2_peak_frac_by_ownership_rto"); plt.show()
print(hz.groupby("util_majority_type").peak_frac_clipped.agg(["size", "median", "mean"]).round(3).to_string())
print(hz.groupby("iso_rto").agg(n=("peak_frac_clipped", "size"), median=("peak_frac_clipped", "median"),
                                median_hrs50=("hrs_ge50kt_bt", "median")).round(3).to_string())
""")
take("own_rto")

# ------------------------------------------------------------------ G
md(r"""
## G. Correlations

Spearman rank correlations over all pairs. Features are grouped as **hazard**, **exposure** and **vulnerability**. Hazard includes the best-track, observed and ~48 h forecast groups. The bar on the right is each feature's correlation with `peak_frac`. Rank correlation is robust to the label's skew, but it is still a univariate, marginal view.
""")

code(r"""
groups = {"hazard": fs.HAZARD_BT + fs.HAZARD_OBS + fs.HAZARD_FC48, "exposure": fs.EXPOSURE,
          "vulnerability": [c for c in fs.VULNERABILITY] + fs.TIME}
feats = [c for g in groups.values() for c in g]
R = pairs[feats + ["peak_frac_clipped"]].corr("spearman")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 13), sharey=True, gridspec_kw={"width_ratios": [5, 1.1], "wspace": 0.03})
im = a1.imshow(R.loc[feats, feats].values, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest", aspect="auto")
a1.set_xticks(range(len(feats)), feats, rotation=90, fontsize=7); a1.set_yticks(range(len(feats)), feats, fontsize=7)
a1.grid(False)
pos = 0
for gname, cs in groups.items():
    a1.axhline(pos - 0.5, color=INK, lw=1.2); a1.axvline(pos - 0.5, color=INK, lw=1.2)
    a1.text(-15, pos + len(cs) / 2, gname, rotation=90, va="center", ha="center", fontsize=10, fontweight="bold")
    pos += len(cs)
r = R.loc[feats, "peak_frac_clipped"]
a2.barh(range(len(feats)), r.values, color=[BLUE if v >= 0 else RED for v in r.values], height=0.75)
a2.set_ylim(len(feats) - 0.5, -0.5); a2.tick_params(axis="y", left=False); a2.axvline(0, color=INK2, lw=0.6)
a2.set_xlim(-0.55, 0.6); a2.set_xlabel("ρ with peak_frac"); a2.grid(axis="y", visible=False)
for i, v in enumerate(r.values):
    if abs(v) >= 0.25:
        a2.text(v + (0.02 if v > 0 else -0.02), i, f"{v:.2f}", va="center", ha="left" if v > 0 else "right", fontsize=6.5, color=INK2)
cax = a1.inset_axes([0.62, 1.012, 0.38, 0.012])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("Spearman ρ", fontsize=8); cb.outline.set_visible(False)
cax.xaxis.set_ticks_position("top"); cax.xaxis.set_label_position("top"); cax.tick_params(labelsize=7)
a1.set_title("Spearman correlations between features (grouped) and with the label", fontsize=12, pad=26)
ps.save(fig, "G1_spearman_heatmap"); plt.show()
top = r.reindex(r.abs().sort_values(ascending=False).index)
print("strongest |ρ| with peak_frac:"); print(top.head(12).round(3).to_string())
print("\nby group, max |ρ|:", {g: round(float(r[cs].abs().max()), 2) for g, cs in groups.items()})
""")
take("corr")

# ------------------------------------------------------------------ H
md(r"""
## H. Imagery (the computer-vision side)

**State of the CV code (honest summary, as of 2026-10-29).** Our teammates haven't pushed any imagery or CNN code to the StormSight repo yet: their only commit is a `test.txt` (PR #1). All of the imagery work so far is in this repo and comes from the data-sufficiency study. None of it extracts patches or trains a network. Here is where things stand:
- **Availability check:** `tools/build_data_sufficiency_notebook.py` §2.3. For each county–storm pair it counts the Sentinel-2 scenes in the 60 days before landfall, and how many are mostly clear (< 20% granule cloud), via Earth Engine. Results are cached in `data/processed/s2_cache/`.
- **NDVI summaries per county:** a cloud-masked median composite at 200 m, also from §2.3. Adding them to a storm-feature baseline gave no measurable skill.
- **Patch count estimate:** `data/processed/patch_counts.parquet`. It counts 2.56 km tiles per county that touch a Census urban area or a primary/secondary road. These are counts only: **no patches have been extracted or saved.**
- **Previews:** `imagery_preview.py`, written for this notebook. It builds one Cloud Score+–masked true-color composite (Lee County before Ian) and three example tiles. It needs Earth Engine once; the notebook only reads the cached PNGs.
- **Not started:** patch extraction, the tile-to-county join, a backbone (planned: SSL4EO-S12 via TorchGeo), embeddings, and any training. `MISSING.md` lists them with owners.
""")

code(r"""
IMG = PROC / "imagery"
meta_p = IMG / "previews.json"
if not meta_p.exists():
    try:
        import imagery_preview; imagery_preview.main()      # needs Earth Engine (project cole-stat4243)
    except Exception as ex:
        print(f"Earth Engine preview unavailable ({type(ex).__name__}); placeholder for the CV team.")
if meta_p.exists():
    meta = json.loads(meta_p.read_text())
    rgb = plt.imread(IMG / "lee_pre_ian_rgb.png")
    fig = plt.figure(figsize=(12, 5.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[2.6, 1], hspace=0.25, wspace=0.03)
    ax = fig.add_subplot(gs[:, 0])
    x0, y0, x1, y1 = meta["bounds"]
    ax.imshow(rgb, extent=[x0, x1, y0, y1]); ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
    ax.set_axis_off()
    for i, (name, p) in enumerate(meta["patches"].items()):
        b = p["bounds"]
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=ORANGE, lw=1.6))
        ax.annotate(f"{i + 1}", (b[2], b[3]), xytext=(3, 3), textcoords="offset points", color=ORANGE, fontsize=10, fontweight="bold")
        a = fig.add_subplot(gs[i, 1]); a.imshow(plt.imread(IMG / p["file"])); a.set_axis_off()
        a.set_title(f"{i + 1}. {name} (2.56 km tile)", fontsize=9)
    fig.suptitle(f"Sentinel-2 L2A true color, Lee County FL, before Ian: median of {meta['scenes']} scenes in the "
                 f"60 days before landfall (Cloud Score+ masked)", x=0.01, ha="left", y=1.0, fontsize=11, fontweight="bold")
    ps.save(fig, "H1_sentinel2_lee_pre_ian"); plt.show()
    print({k: meta[k] for k in ["window", "collection", "cloud_mask"]})
""")
take("s2_rgb")

code(r"""
s2 = pd.concat([pd.read_parquet(f) for f in sorted((PROC / "s2_cache").glob("*.parquet"))], ignore_index=True)
s2 = pairs[["storm_id", "fips"]].merge(s2, on=["storm_id", "fips"], how="left")
av = (s2.groupby("storm_id").agg(product=("s2_product", "first"), share_clear=("n_clear20", lambda s: (s > 0).mean()),
                                  clear_median=("n_clear20", "median"), scenes_median=("n_scenes", "median"),
                                  pairs=("fips", "size"))
        .join(st[["label", "landfall_time"]]).sort_values("landfall_time"))
fig, ax = plt.subplots(figsize=(12, 3.6))
col = np.where(av.share_clear >= 0.9, BLUE, ORANGE)
ax.bar(range(len(av)), av.share_clear, color=col, width=0.75)
ax.axhline(0.9, color=INK2, lw=0.8, ls="--")
ax.set_xticks(range(len(av)), [f"{l}{' (L1C)' if p == 'L1C' else ''}" for l, p in zip(av.label, av["product"])], rotation=90, fontsize=7.5)
ax.set_ylim(0, 1.05); ax.set_ylabel("share of the storm's counties"); ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(color=BLUE, label="≥ 90% of counties have a clear pass"), Patch(color=ORANGE, label="< 90%"),
                   Line2D([], [], color=INK2, lw=0.8, ls="--", label="90% threshold")],
          loc="lower right", bbox_to_anchor=(1, 1.06), ncol=3)
ax.set_title("Counties with a mostly clear (< 20% cloud) Sentinel-2 pass in the 60 days before landfall")
ps.save(fig, "H2_sentinel2_clear_pass_by_storm"); plt.show()
low = av[av.share_clear < 0.9]
print(f"storms below 90%: {', '.join(f'{l} ({s:.0%})' for l, s in zip(low.label, low.share_clear)) or 'none'}")
print(f"pairs with no clear pass: {int((s2.n_clear20 == 0).sum())} ({(s2.n_clear20 == 0).mean():.1%}); "
      f"L1C-only storms (pre-2017, one satellite): {', '.join(av[av['product'] == 'L1C'].label)}")
""")
take("s2_avail")

code(r"""
pc = pd.read_parquet(PROC / "patch_counts.parquet")
pp = pairs[["storm_id", "fips"]].merge(pc, on="fips", how="left")
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.hist(pp.tiles_road_or_urban, bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
ax.axvline(pp.tiles_road_or_urban.median(), color=ORANGE, lw=1.8)
ax.text(pp.tiles_road_or_urban.median() * 1.05, ax.get_ylim()[1] * 0.85, f"median {pp.tiles_road_or_urban.median():.0f}", color=INK2, fontsize=8)
ax.set_xlabel("2.56 km tiles per county touching an urban area or primary/secondary road"); ax.set_ylabel("pairs")
ax.set_title("Candidate CNN patches per county–storm pair (estimated, not extracted)")
ps.save(fig, "H3_patches_per_pair"); plt.show()
print(f"total candidate patches over pairs: {pp.tiles_road_or_urban.sum():,.0f} (urban only {pp.tiles_urban.sum():,.0f}; "
      f"capped at 64 per pair {pp.tiles_road_or_urban.clip(upper=64).sum():,.0f}); p10-p90 per pair "
      f"{pp.tiles_road_or_urban.quantile(.1):.0f}-{pp.tiles_road_or_urban.quantile(.9):.0f}; distinct counties {pp.fips.nunique():,}")
""")
take("patches")

# ------------------------------------------------------------------ I
md(r"""
## I. Data quality and limitations

This section covers three things: where values are missing (feature × storm), every known gap and approximation, and an automated check that nothing from the future or from the label leaks into a feature set.
""")

code(r"""
order = st.index
F = fs.FEATURES
# "not applicable" by design: P-Surge for inland counties; forecast 34-kt arrival when the forecast never brings 34 kt
na = pairs[F].isna()
by_design = pd.DataFrame(False, index=pairs.index, columns=F)
for c in ["fc48_psurge3_mean_pct", "fc48_psurge6_mean_pct"]:
    by_design[c] = ~pairs.coastal & ~pairs.fc48_missing
by_design["fc48_hrs_to_34kt"] = ~pairs.fc48_missing & pairs.fc48_wind_peak_kt.notna()
real = na & ~by_design
mm = real.groupby(pairs.storm_id).mean().reindex(order).T
print(f"not-applicable cells excluded: {int((na & by_design).values.sum()):,} "
      f"(inland P-Surge; forecast never reaches 34 kt at the county)")
fig, ax = plt.subplots(figsize=(13, 12))
im = ax.imshow(mm.values, aspect="auto", cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(F)), F, fontsize=7); ax.set_xticks(range(len(order)), [label_of[s] for s in order], rotation=90, fontsize=7.5)
ax.grid(False)
yy = 0
for g, cs in fs.FEATURE_GROUPS.items():
    ax.axhline(yy - 0.5, color=SURFACE, lw=2.5)
    ax.text(len(order) + 0.4, yy + len(cs) / 2 - 0.5, g, va="center", fontsize=8.5, color=INK2)
    yy += len(cs)
cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.2); cb.set_label("share of the storm's pairs missing"); cb.outline.set_visible(False)
ax.set_title("Missing values by feature and storm (not-applicable cells excluded)")
ps.save(fig, "I1_missingness_heatmap"); plt.show()
miss = real.mean().mul(100).round(1)
print("features with any missing values (% of pairs, excluding not-applicable):"); print(miss[miss > 0].sort_values(ascending=False).to_string())
""")
take("missing")

code(r"""
fc48_lost = st.loc[sorted(set(st.index) - set(pairs.loc[~pairs.fc48_missing, "storm_id"])), "label"].tolist()
gaps = pd.DataFrame([
    ("Forecast snapshot (fc48_)", "no advisory within 48 ± 12 h of first landfall", f"{pairs.fc48_missing.mean():.0%} of pairs; {len(fc48_lost)} storms"),
    ("Lead buckets", "storms that formed at the coast have no advisory ≥ 12 h before impact",
     "; ".join(f"{r.lead_bucket_h} h: {100 - r.pairs_pct:.0f}% of pairs lost" for r in mp.lead_report(leads, pairs).itertuples())),
    ("P-Surge", "not run, or not archived, for 17 storms (e.g. Nicole 2022, Ophelia 2023); saturates in GA/SC marsh",
     f"{pairs.loc[pairs.coastal, 'fc48_psurge3_mean_pct'].isna().mean():.0%} of coastal pairs lack the ~48 h value"),
    ("Wind speed probabilities", "10 advisories not archived", f"{fcast.wsp_missing.mean():.1%} of forecast rows"),
    ("Reference clock", "best-track Holland 34 kt never reaches 79% of centroids; closest approach used instead",
     f"{(pairs.ref_time_kind != 't34_holland_bt').mean():.0%} of pairs"),
    ("Utility mix", "no service-territory polygon (Gulf Power area of NW FL, 4 LA parishes, VA cities)", f"{pairs.utility_mix_missing.mean():.1%} of pairs"),
    ("Utility mix vintage", "one snapshot (2022 territories, 2020 population) for all storms", "approximation"),
    ("ISO/RTO, SAIDI/SAIFI", "from the dominant utility (largest statewide customer count)", f"reliability missing {pairs.reliability_missing.mean():.1%}"),
    ("Substations, transmission", "2026 OSM and current HIFLD snapshots, not storm-year", "approximation"),
    ("Roads", "TIGER 2015, one vintage", "approximation"),
    ("Canopy height", "single vintage (Meta, imagery 2009-2020)", "approximation"),
    ("Soil moisture", "window ends at the best-track arrival, so it is hindcast information", "kept out of forecast sets"),
    ("Wind model", "about 5 kt high vs. ERA5 overall (10 kt near the track); constant land factor", "ranking is good (ρ ≈ 0.74)"),
    ("Label denominators", "MCC implausible or missing, so population × median ratio is used", f"{(pairs.customers_source != 'MCC').mean():.1%} of pairs"),
    ("Label > 1", "denominator noise", f"{(pairs.peak_frac > 1).sum()} pairs clipped to 1"),
    ("Label vs. DOE", "state peaks off by > 25% (see section C)", f"{int(san.flag.sum())} of {len(san)} state comparisons"),
    ("ACS income", "suppressed for Kenedy County TX", f"{pairs.median_hh_income.isna().sum()} pair"),
    ("Imagery", "2016 storms are L1C-only; no patches extracted; no backbone", "see section H and MISSING.md"),
], columns=["item", "what", "extent"])
display(gaps.style.hide(axis="index").set_properties(**{"text-align": "left"}))
""")
take("gaps")

code(r"""
lc.RESULTS.clear()
pairs_, fcast_, leads_, tracks_, folds_ = lc.load()
lc.test_a(fcast_, leads_, tracks_); lc.test_b(pairs_); lc.test_c(pairs_, leads_, folds_); lc.test_d(pairs_, leads_)
res = pd.DataFrame(lc.RESULTS)
print(f"{(res.result == 'PASS').sum()} PASS, {(res.result == 'FAIL').sum()} FAIL")
display(res.style.hide(axis="index").set_properties(**{"text-align": "left"}).map(
    lambda v: f"color: {'#0b6b0b' if v == 'PASS' else '#b02a2a'}; font-weight: bold", subset=["result"]))
""")
take("leak")

md(r"""
## Where this leaves us

- **Done:** the inputs are assembled in `inputs_pairs.parquet` (pairs), `inputs_forecast.parquet` (per advisory) and `forecast_leads.parquet` (per lead bucket), with folds in `folds.json`. The leakage tests pass.
- **Still to do:**
  - **Forecasting side:** model design and loss. That is deliberately not done here.
  - **CV side:** everything after the availability check (see `MISSING.md`).

The judgment calls behind these tables are in `DECISIONS.md`.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python (stat4243-m1)", "language": "python", "name": "stat4243-m1"}
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "visualizations.ipynb")
