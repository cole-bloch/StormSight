# Model inputs (tabular side): sources, coverage, issues

Source notebook: `data_inputs.ipynb`. Code: `inputs_pipeline.py`. Figures: `figures/data_inputs/`. Numbers: `data/processed/inputs/data_inputs_summary.json`.

## What was built

| Table | Key | Rows | Contents |
|---|---|---|---|
| `data/processed/inputs/inputs_pairs.parquet` | `(storm_id, fips)` | 10,567 (46 storms, 1,677 counties) | Label, best-track hazard (`_bt`), observed rain, soil moisture, static exposure and vulnerability, time, ~48 h forecast snapshot (`fc48_`) |
| `data/processed/inputs/inputs_forecast.parquet` | `(storm_id, fips, advisory_time)` | 194,556 (768 advisories) | NHC official forecast at each advisory (`fc_`), wind-speed probabilities, WPC rain forecast, P-Surge, and the matching best-track values (`_bt`) |

| `data/processed/inputs/forecast_leads.parquet` | `(storm_id, fips, lead_bucket_h)` | 37,053 | The latest advisory at least 72/48/24/12 h before each county's `ref_time_bt`, strictly pre-impact; forecast columns only (join static features from `inputs_pairs`). Built by `modeling_prep.py`. |
| `data/processed/folds.json` | storm | 46 + 1 | Leave-one-storm-out folds and a temporal holdout (train ≤ 2021, test 2022–2025). |

Feature sets are defined in `feature_sets.py` and checked by `leakage_check.py` (29 PASS). Update of 2026-10-29: ACS complete, utility ownership mix, landfall timing; judgment calls in `DECISIONS.md`.

Every source also has its own cleaned table in `data/processed/inputs/`, e.g. `nhc_ofcl_tracks`, `wind_bt`, `wpc_qpf`, `nhc_psurge`, `eia861_by_vintage`. Missingness per feature is in `missingness_pairs.csv` and `missingness_forecast.csv`.

**Rules applied throughout**
- **Forecast-time discipline:**
  - Forecast columns use only what was published at the advisory, where `advisory_time` = synoptic time + 3 h.
  - The WPC rain forecast uses the latest cycle that started at least 6 h before the synoptic time.
  - Best-track versions carry a `_bt` suffix.
- **Static vintage = storm year − 1**, or the latest earlier release. That satisfies "never after the storm year", and it keeps post-storm damage out of same-year land-cover and canopy maps.
- **Missing data:**
  - Missing values stay `NaN`, with a flag column (`*_missing`, `psurge_inland`, `psurge_no_product`, `fc_34kt_never`, `fc48_missing`).
  - A 0 is used only when it is a real value: a county below the lowest probability band, a county with no OSM substation, or a P-Surge run with no cell at or above 1%.
- **Units:** kt, km, mm, ft.
- **Connecticut** uses its legacy counties throughout.

## Sources and coverage

### A. Hazard

| # | Input | Source | Coverage | Notes |
|---|---|---|---|---|
| 1 | NHC official forecasts | ATCF a-decks (`OFCL`), NHC FTP archive | 46/46 storms; median 17 advisories each | Window: landfall − 120 h to landfall + 24 h (see issue 1). Per county: forecast distance and side of track, forecast vmax at closest approach, hours to closest approach, hours until forecast 34-kt winds arrive. |
| 2 | Parametric wind | Holland (1980)-type model, written here | All pairs: best track; and every advisory | Details below. Outputs per county: peak sustained wind (mean and max over 10-km points), peak gust, hours ≥ 34/50/64 kt. |
| 3 | Wind speed probabilities | NHC GIS archive (5-km bands from 2017; 0.1° grid in 2016) | 758 of 768 advisories (10 not archived) | Mean and max per county of the cumulative 120-h probability of 34/50/64-kt winds. |
| 4a | Rain forecast | WPC 6-h QPF, summed over 6–72 h. WPC monthly archive through Apr 2018; Iowa Environmental Mesonet mirror after that | 100% of forecast rows | 99.3% of rows use a cycle 6 h old; the rest are 12–18 h old. |
| 4b | Observed rain | GPM IMERG V07 (Earth Engine) | 100% | Storm total from landfall − 1 d to + 3 d. A hindcast column, not a forecast input. |
| 5 | Antecedent soil moisture | ERA5-Land layer 1, daily (Earth Engine) | 99.9% (8 island/coastal pairs fall on ERA5-Land water cells) | Mean over the 7 days before best-track 34-kt arrival, or before closest approach for the 58% of pairs that never get 34-kt winds. |
| 6 | Storm surge | NHC P-Surge archive: P(surge + tide > 3 ft / > 6 ft above ground) | 160 coastal counties; 48% of coastal advisory rows have a product | Inland counties are `NaN` + `psurge_inland`. Coastal counties without a run are `NaN` + `psurge_no_product`. |
| 7 | Wind check (validation only) | ERA5 hourly 10-m gust (Earth Engine) | 100% | Kept in the table, but not listed in `FEATURES`. |

**Wind model details**
- **Radius of maximum wind:** `Rmax` from Willoughby et al. (2006).
- **Profile shape:** the Holland `B` parameter is fitted so the profile reaches 34 kt at the mean 34-kt radius. Without a radius it falls back to Vickery & Wadhera (2008).
- **Asymmetry and inflow:** 55% of forward speed is added; inflow angle 20°.
- **Land and gusts:** land factor 0.85; gust factor 1.40.
- **Time step:** 30 min.

### B. Exposure

| # | Input | Source | Coverage |
|---|---|---|---|
| 8 | Customers | MCC with Census-population fallback, as in the label table | 100%. 640 pairs use the fallback. |
| 8 | Population and density | Census Population Estimates, no key needed | 100%. CT legacy counties carry their 2020 value for later years. |
| 9 | Substations | OpenStreetMap `power=substation` via Overpass (current snapshot). HIFLD substations are no longer public. | 37,153 in study counties; 6 counties have none |
| 9 | Transmission lines | HIFLD Electric Power Transmission Lines (current snapshot) | 308,667 km; total, ≥ 230 kV and km/km² per county |
| 9 | Substations in the surge zone | OSM substations where P(surge > 3 ft) ≥ 10%, per advisory | On every coastal P-Surge row |
| 10 | Roads (proxy for distribution lines) | TIGER/Line 2015 all-roads, one vintage that precedes every modeling storm | 1,677/1,677 counties; 6.1M km |

### C. Vulnerability

| # | Input | Source | Coverage |
|---|---|---|---|
| 11 | Tree canopy % | USFS Tree Canopy Cover, release 2025-6 (1985–2025), at 90 m | 100% |
| 11 | % forest, developed, wetland | Annual NLCD (1985–2025), share of land with open water excluded, at 90 m | 100% |
| 12 | Mean canopy height | Meta/WRI 1 m canopy height map (imagery 2009–2020, single vintage), at 100 m | 100% |
| 13 | % mobile homes, median year built, % age 65+, median household income | ACS 5-year: API for 2015–2020 releases (Census key), table-based summary files for 2021+ | **100%** (one suppressed income value, Kenedy County TX 2023) |
| 13 | Social vulnerability | CDC/ATSDR SVI overall percentile (2014/16/18/20/22 releases) | 100% |
| 14 | Utility ownership, SAIDI/SAIFI without major event days, ISO/RTO, number of utilities | EIA-861 (Service Territory, Utility Data, Sales, Reliability), data year ≤ vintage | Match 100%; reliability 98% |
| 14b | Population share served by investor-owned / co-op / public utilities (`util_share_*`) | HIFLD/ORNL Electric Retail Service Territories (2022) × 2020 Census block-group population centers; equal split where territories overlap; ownership from EIA-861 where the polygon says NOT AVAILABLE | 98.9% (13 counties have no polygon: NW Florida's old Gulf Power area, 4 LA parishes, 5 VA cities) |
| 15 | Mean elevation, % of land below 3 m | USGS 3DEP 10 m, open water masked, at 90 m | 100% |

### D. Time
- **`landfall_month`:** May–November.
- **`leaf_on`:** May–October. Only the 349 November pairs are leaf-off.
- **`lead_time_h`:** on every forecast row, measured to the first US landfall. `lead_to_mainland_h` is measured to `us_mainland_landfall`, the first landfall outside the Keys and Dry Tortugas. The two differ for Irma, Gordon 2018, Eta and Ian.
- **`t_34kt_arrival_bt` / `ref_time_bt`:** the first time the best-track Holland wind at the county centroid reaches 34 kt. For the 79% of pairs where that never happens, `ref_time_bt` falls back to closest approach. This is the county clock for lead buckets, and it is hindcast metadata, never a feature.

## Checks
- **Track error:** NHC official forecasts for these 46 storms average 64 km at 24 h, 118 km at 48 h, 184 km at 72 h and 429 km at 120 h. Intensity error is about 10 kt with almost no bias. This is in line with NHC's published verification (`forecast_error_vs_lead.png`).
- **Wind model vs. ERA5 gusts:** Spearman ρ = 0.74 across pairs. The model is +4.9 kt above ERA5 overall and +9.6 kt within 100 km of the track, which is expected because ERA5's 31 km grid smooths the core (`wind_model_vs_era5_gust.png`). Use the model for ranking and duration; its absolute level is uncertain by about 10 kt.
- **Ian:** the 48 h forecast put the core over Tampa Bay; the best track hit Lee and Charlotte (`ian_bt_vs_48h_forecast.png`). The forecast-vs-best-track gap that a real-time model has to live with is large for exactly the counties that matter.
- **Strongest single correlations with `peak_frac` (Spearman):**
  - modeled peak wind or gust, best track: 0.46
  - hours ≥ 34 kt, best track: 0.46
  - P-Surge > 6 ft at ~48 h: 0.40
  - observed IMERG rain: 0.39
  - forecast peak wind at ~48 h: 0.36
  - QPF at ~48 h: 0.33
  - distance to track: −0.34
- **Weak static signals:** static exposure and vulnerability features each correlate weakly (|ρ| ≤ 0.15). The strongest are landfall month (0.15), % mobile homes (0.14, now on every storm), % wetland (0.12), tree canopy (0.11) and public-utility share (−0.11). Among pairs with any ≥ 50-kt hours, the median `peak_frac` is 0.59 above the median canopy and 0.54 below it (`peak_frac_vs_hrs50_canopy.png`). Static features will matter mostly as modifiers of hazard, not on their own.
- **By region:**
  - **ISO/RTO:** among pairs with ≥ 34-kt modeled winds, MISO has the highest median `peak_frac` (0.31, mostly Louisiana). ERCOT has the lowest (0.04).
  - **Ownership:** investor-owned 0.16, cooperative 0.06 and municipal 0.06 (`peak_frac_by_rto_ownership.png`). Hazard isn't fully controlled in these comparisons, so treat them as descriptive.

## Issues, gaps and caveats

1. **The landfall anchor is sometimes an early brush.**
   - Labels are anchored at the first US landfall in HURDAT2. For Ian that's the Dry Tortugas at 02 UTC on 28 Sep, 17 h before Cayo Costa.
   - Advisories are kept up to landfall + 24 h, so 22% of forecast rows have `lead_time_h < 0`.
   - For a real pre-impact model, filter on the per-county `fc_hrs_to_34kt` or `hrs_to_34kt_bt`, not just on `lead_time_h`.
2. **ACS: resolved (2026-10-29).** With the Census key in `data/raw/census/api_key.txt` (gitignored), ACS covers every storm year. The 77% gap is gone; only one suppressed income value remains.
3. **Short or missing forecast history.**
   - Colin 2022 formed after its HURDAT2 landfall time, so it only has post-landfall advisories.
   - Imelda 2019, Mindy 2021, Bertha 2020, Emily 2017, Danny 2021 and Gordon 2018 have less than 18 h of advisories before landfall.
   - The ~48 h snapshot (`fc48_`, closest advisory within 36–60 h) exists for **34 storms, 83% of pairs**. The 12 storms without it are Bertha, Chantal, Claudette, Colin 2016, Colin 2022, Danny, Emily, Fay, Gordon, Harold, Imelda and Mindy.
4. **P-Surge coverage.**
   - NHC only runs P-Surge once a surge threat exists, and the archive has no files at all for 17 storms (mostly tropical storms, plus Nicole 2022 and Ophelia 2023).
   - The probability is for surge **plus tide**. In Georgia and South Carolina tidal marsh, an ordinary high tide already tops 3 ft above ground, so `psurge3_max_pct` saturates at 100%.
   - **Use `psurge*_mean_pct`**, which approximates the area-weighted probability.
5. **WSP band midpoints.** The 2017+ product comes in bands, so "< 5%" is stored as 2.5%. That creates the spike in the histograms. In 2016 the values are exact.
6. **Dominant utility is approximate.** The model features now use the population-weighted `util_share_*` (row 14b: 59% IOU, 33% co-op, 4% public on average). The dominant-utility columns remain only as the source of ISO/RTO and SAIDI/SAIFI.
   - EIA doesn't publish customers per county. The dominant utility is the one with the most customers **statewide** among the utilities EIA lists for the county, so a large IOU serving a corner can outrank the co-op serving most of the county. As a result, 91% of pairs get an IOU, and co-op counties are under-counted.
   - ISO/RTO comes from the balancing authority that serves the utility's customers. The Utility_Data RTO flags were wrong for this purpose (FPL is flagged PJM and MISO).
7. **Current-snapshot infrastructure.** OSM substations and HIFLD lines are 2026 snapshots, not storm-year vintages. Grid build-out since 2016 is small at county scale, but this does break the vintage rule.
8. **Wind model limits.**
   - One land-exposure factor everywhere, with no terrain or roughness map.
   - Best-track intensity after landfall already reflects land decay.
   - Extratropical stages are treated as tropical.
   - A forecast run covers only 0–120 h (`fc_closest_at_horizon` flags counties whose closest approach is the last forecast point).
9. **Soil moisture is a reanalysis** (about 5 days' latency). In real time you'd swap in an operational analysis (e.g. SMAP L4); the quantity is observable before the storm arrives.
10. **Denominator noise from the labels carries over:** 640 pairs use the population fallback, and 250 have `peak_frac` > 1 (clipped).

## Next steps
1. ~~Get a Census API key~~ (done 2026-10-29).
2. **Models (architecture and loss designed separately):**
   - **"Perfect forecast":** feature set `hindcast_bt` on `inputs_pairs`, with the leave-one-storm-out folds from `folds.json`.
   - **"Real forecast":** feature set `forecast_leads` on `forecast_leads.parquet`, scored per lead bucket (12/24/48/72 h).
   - The gap between the two shows how much skill is lost to forecast error.
3. **Calibrate the wind model's absolute level:** fit the land and gust factors against ASOS station gusts, or use ERA5 with a core correction.
4. **Improve exposure:** ~~service-territory overlay~~ (done 2026-10-29, `util_share_*`). Distribution-line data is still missing.
