# Milestone 1: what's done, what's missing

For the StormSight team (Cole on forecasting; teammates on CV / data engineering). This file is also the description of the `milestone1` draft PR. Start with `visualizations.ipynb`, the guided tour of the data. Judgment calls made along the way are in [`DECISIONS.md`](DECISIONS.md).

## 1. What's done

- **Labels:** EAGLE-I peak share of customers out for 10,567 county–storm pairs (46 storms, 2016–2025, 1,677 counties), cleaned. The before/after table is in section C of the notebook.
- **Label sanity check:** 18 state peaks compared with DOE situation reports (`label_check.py`). 14 are within 25%; the 4 flags are explained in section C.
- **Hazard inputs:**
  - Holland wind model on the best track and on all 768 NHC advisories.
  - NHC wind speed probabilities, P-Surge and WPC QPF.
  - IMERG observed rain, ERA5-Land soil moisture, and an ERA5 gust check.
- **Exposure and vulnerability:**
  - Population, substations, transmission lines and roads.
  - NLCD, tree canopy and canopy height.
  - ACS (now **0% missing**, every storm year) and SVI.
  - EIA-861 SAIDI/SAIFI and ISO/RTO, plus elevation.
- **Utility ownership mix:** population shares served by IOU, co-op and public utilities, from HIFLD/ORNL service territories × 2020 block-group population. This replaces the "dominant utility" proxy.
- **Landfall timing:** `us_mainland_landfall` (it differs from the first landfall for Irma, Gordon, Eta and Ian). Per-county `t_34kt_arrival_bt` and `ref_time_bt` from the best-track Holland run.
- **Modeling tables (no models):**
  - `inputs_pairs.parquet` (pairs), `inputs_forecast.parquet` (one row per advisory).
  - `forecast_leads.parquet` (one row per pair per lead bucket of 72/48/24/12 h, strictly pre-impact).
  - `folds.json` (46 leave-one-storm-out folds, plus a temporal holdout: train ≤ 2021, test 2022–2025).
- **Feature sets:** `feature_sets.py` defines them (hindcast / ~48 h snapshot / lead buckets), and `leakage_check.py` checks them: **29 PASS, 0 FAIL**.
- **Figures:** `visualizations.ipynb` runs top to bottom in about 1 minute from cached files. All 18 figures are also in `figures/paper/` as PDF and PNG.
- **Imagery:** one real pre-storm Sentinel-2 composite (Lee County before Ian), three example 2.56 km tiles, per-storm clear-pass availability, and patch-count estimates (section H).
- **Reruns:** every notebook and script was rerun end to end on 2026-10-29.

## 2. Missing or approximated: tabular / forecasting side

- **No model yet.** This is on purpose; Cole is designing the architecture and loss.
- **Forecast coverage:**
  - Six storms that formed right at the coast (Bertha 2020, Colin 2022, Danny 2021, Emily 2017, Imelda 2019, Mindy 2021) have no pre-impact advisory at any lead.
  - The 72 h bucket keeps 79% of pairs (32 storms); 12 h keeps 93% (40 storms).
  - The ~48 h snapshot `fc48_` is missing for 12 storms (17% of pairs).
- **P-Surge:** the NHC archive has nothing for 17 storms (including Nicole 2022 and Ophelia 2023), so 47% of coastal pairs lack the ~48 h surge value. `psurge*_max_pct` saturates in GA/SC tidal marsh; use `_mean_pct`.
- **Reference clock:** best-track Holland 34-kt wind reaches only 21% of county centroids. The other 79% use closest approach as the clock (D4).
- **Wind model:** about 5 kt high against ERA5 (about 10 kt near the track). It uses a constant land factor and has no terrain or roughness map. The ranking is good (ρ 0.74); the absolute level is not calibrated against stations.
- **Soil moisture** is hindcast as built: its window ends at the best-track arrival. A forecast-time version needs a window that ends at the advisory, and ERA5-Land's ~5-day latency.
- **Vintage approximations:**
  - Substations (OSM, 2026) and transmission lines (HIFLD, current) are current snapshots.
  - Roads are TIGER 2015.
  - Canopy height is a single Meta vintage.
  - The utility mix is one snapshot (2022 territories, 2020 population).
- **Utility mix gaps:** the source polygons don't cover 13 counties (1.1% of pairs). These are the old Gulf Power area of NW Florida, four Louisiana parishes and five Virginia cities.
- **ISO/RTO and SAIDI/SAIFI** still come from each county's dominant utility (largest statewide customer count). Reliability is missing for 1.5–2.4% of pairs.
- **Labels:**
  - 6.1% of pairs use the population denominator fallback, and 250 pairs have `peak_frac` > 1 (clipped).
  - Michael 2018 GA is 35% below the DOE figure, which suggests EAGLE-I under-covered Georgia co-ops in 2018.
  - 2016 coverage is lower (88–91% of customers).
- **Not built:** ASOS station winds for calibration, building footprints, distribution-line data, and outage duration (we model the peak only).

## 3. Missing on the CV / imagery side (in detail)

**Current state, honestly:** no teammate imagery or CNN code is in the repo yet (the only teammate commit is `test.txt`, PR #1). Everything imagery-related so far came out of the data-sufficiency study and this milestone:
- an Earth Engine availability check per pair (`data/processed/s2_cache/`, built by `tools/build_data_sufficiency_notebook.py` §2.3);
- NDVI summaries per county. Adding them to a storm-feature baseline gave no measurable skill (Spearman 0.465 vs. 0.460).
- patch-count *estimates* (`data/processed/patch_counts.parquet`);
- the preview composite and three tiles (`imagery_preview.py`).

| Item | Status | What's needed |
|---|---|---|
| **Sentinel-2 patch extraction** | **Not started.** No patch has been downloaded or saved. | Export 256×256 tiles at 10 m (2.56 km), bands B2–B4, B8, B11, B12 (or all 13 for an L1C-trained backbone). Source: a Cloud Score+–masked median over the 60 days before landfall (the recipe in `imagery_preview.py`). Use the Earth Engine `computePixels` / `getDownloadURL` per tile, or a batch export to Drive or Cloud Storage. Store as GeoTIFF/NPZ keyed by `(storm_id, fips, tile_id)`. |
| **Storms without a clear pre-storm pass** | Known | **Emily 2017**: only 87% of its counties have a < 20%-cloud pass. **103 pairs (1.0%)** across storms have no clear pass at all. **Colin, Hermine and Matthew 2016** are L1C-only (top-of-atmosphere, one satellite). Fix: Cloud Score+ masking plus a 90-day window where no pass is clear, and an L1C-capable backbone or dropping 2016 from the CNN. |
| **Patch counts per county–storm** | Estimated only | Median **110** tiles per pair (10th–90th percentile 54–216) touching an urban area or primary/secondary road. That is **1.32 M** in total (433 k urban-only; 644 k when capped at 64 per pair), over only **1,677 distinct counties**. Pre-storm imagery barely changes for a county between storms, so extract **once per county per vintage**, not once per pair. That is about 1,677 × a few vintages, not 10,567 × 110. |
| **Tile-to-county join** | Not built | Tile grid in EPSG:5070 (2.56 km cells), keeping tiles that intersect the county *and* (urban area OR primary/secondary road); use the TIGER 2020 UAC file already in `data/raw/census`. Assign a tile that straddles two counties to the county holding most of its area. Then pool tile embeddings to the county (mean, plus maybe max or attention), weighted by 2020 block-group population (the same centers used for the utility mix). |
| **Backbone choice** | Not chosen in code | Recommended: **SSL4EO-S12** pretrained weights via **TorchGeo** (`ResNet50_Weights.SENTINEL2_ALL_MOCO`, 13-band, so 2016 L1C can stay in; or the RGB/MS variants for L2A). Start **frozen**: compute embeddings once and fuse them late with the tabular features. Fine-tune at most the last block. Training from scratch was judged infeasible (data-sufficiency study, verdict (c)). |
| **Relation to the tabular canopy baseline** | Defined, not run | The tabular model already has `tree_canopy_pct`, `canopy_height_m`, `nlcd_forest_pct`/`developed`/`wetland` and `pct_mobile_homes`. The CNN's job is to add what those county averages miss: where the trees are relative to the lines and roads, plus building density and texture. **The CNN has to beat the canopy-% / canopy-height features**, so the comparison should be under the same leave-one-storm-out folds (`folds.json`): (1) tabular with canopy, (2) tabular + image embeddings, (3) tabular with the canopy features swapped for embeddings. If (2) doesn't beat (1), the imagery isn't earning its cost. Note that canopy alone barely correlates with `peak_frac` (ρ = 0.11 even among ≥ 50-kt pairs), so the bar is low but real. |
| **Data Description: imagery subsection** | Not written | Needs: the product (L2A, L1C for 2016), compositing window and cloud mask, tile size and selection rule, patch counts, per-storm availability (figure H2), the example composite (figure H1), the leakage note (pre-storm imagery only, so it is static and forecast-time safe), and the limitation that imagery barely changes between storms. |

## 4. Decisions to review

See [`DECISIONS.md`](DECISIONS.md). The most consequential:
- **D4:** the reference-clock fallback to closest approach (79% of pairs).
- **D2:** equal splitting of population across overlapping service territories.
- **D7:** `customers` and `fc48_lead_time_h` taken out of the features; soil moisture classed as hindcast.
- **D6:** the temporal split year (2021).

## 5. Suggested next steps

| # | Step | Owner |
|---|---|---|
| 1 | Design the model and loss on `inputs_pairs` / `forecast_leads`. Report the hindcast vs. forecast-lead skill gap, using `folds.json` and the `feature_sets.py` sets. | Cole (forecasting) |
| 2 | Calibrate the wind model's land and gust factors against ASOS station peak gusts, which would shrink the ~5–10 kt high bias. | Cole (forecasting) |
| 3 | Build a forecast-time soil-moisture feature (window ending at the advisory, with latency) so it can enter the forecast sets. | Cole (forecasting) |
| 4 | Implement the tile grid and the tile-to-county join; extract tiles once per county per vintage, with Cloud Score+ masking. | Teammates (CV / data eng.) |
| 5 | Compute frozen SSL4EO-S12 (TorchGeo) embeddings per tile, pooled per county; save as `(fips, vintage) → vector` parquet. | Teammates (CV) |
| 6 | Run the canopy-baseline comparison (with / without / instead of embeddings) under the same folds. | Teammates (CV) + Cole |
| 7 | Write the imagery subsection of the Data Description, using figures H1–H3. | Teammates (CV) |
| 8 | Look for storm-year infrastructure vintages (HIFLD archives, OSM history) and building footprints. | Teammates (data eng.) |
| 9 | Look into Michael 2018 GA under-coverage (EAGLE-I vs. GA EMC data) and decide whether to down-weight 2016–2018 pairs. | Teammates (data eng.) |
