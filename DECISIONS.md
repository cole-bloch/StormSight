# Decisions to review

These are the judgment calls made during the unattended Milestone 1 data run (2026-10-29). Each one gives what was chosen, why, and the alternatives. Nothing here trains a model.

## Part 1: data gaps

### D1. ACS source by vintage
- **Chosen:** for 2021+, ACS 5-year comes from the keyless table-based summary files, which were already cached. For 2015–2020 it comes from the Census API, using the key in `data/raw/census/api_key.txt`.
- **Why:** the estimates are the same either way, and this avoids re-downloading what was already cached.
- **Key safety:** the key is read only from the file or the `CENSUS_API_KEY` environment variable. It is never printed. A failed request raises an error that leaves out the URL, which would contain the key.
- **Result:** the four ACS variables are now 0% missing across all storm years. The one exception is median household income for Kenedy County TX in 2023, which the Census suppresses (1 pair).
- **Alternative:** use the API for every vintage, for a single code path.

### D2. Utility ownership mix
- **Chosen:** the HIFLD / ORNL *Electric Retail Service Territories* layer (data year 2022).
  - The HIFLD Open portal is retired. The layer is still served publicly on ArcGIS: `services3.arcgis.com/OYP7N6mAJJCyH6hd/.../Electric_Retail_Service_Territories_HIFLD`, published by NBAM_Org. Its credit is ORNL / DOE CESER, and its license is "Public Use".
  - It is overlaid on the **2020 Census block-group centers of population**.
- **Overlaps:** where territories overlap, a block group's population is **split equally** among the distinct utilities that contain its center.
  - Alternatives: split by each utility's EIA-861 customer count, or by area instead of population.
  - Equal split is the simplest rule that can be defended. The overlaps are mostly co-op/IOU boundary slivers.
- **Ownership:**
  - Taken from the territory `TYPE`.
  - When `TYPE` is "NOT AVAILABLE" (1,388 of 2,402 polygons), it comes from EIA-861 2022 `Utility_Data` by utility number.
  - **"public"** = municipal + political subdivision + state + federal + municipal marketing authority. You asked for "municipal"; nearly all of this group is municipal.
  - A small `util_share_unknown` (4% on average) is kept separate rather than folded into a class.
- **Gaps:** the source has no polygon for 13 counties (1.1% of pairs). These are Escambia, Santa Rosa and Okaloosa FL (the old Gulf Power area), four Louisiana parishes, St. Clair AL and five Virginia independent cities. Their shares are `NaN`, with `utility_mix_missing = True`. The rule is to set shares to NaN when more than 50% of the county's population lands in no territory.
- **One snapshot** (2022 territories, 2020 population) is used for all storms. Service territories change slowly.
- **The old feature:** the "dominant utility" columns stay in the table, because `iso_rto` and SAIDI/SAIFI still come from them. The model feature sets use the shares. The old feature put 91% of pairs under IOUs; the population-weighted shares average 59% IOU, 33% co-op and 4% public.

### D3. US mainland landfall
- **Chosen:** `us_mainland_landfall` is the first HURDAT2 `L` fix that meets the same rule as storm selection (TS/HU, ≥ 34 kt, within 25 km of a lower-48 county), with Florida fixes south of 25.3° N (the Keys and Dry Tortugas) excluded. Barrier islands count as mainland, so Ian's mainland landfall is Cayo Costa.
- **Result:** it differs from the first landfall for 4 storms: Irma 2017 (+6.5 h), Gordon 2018 (+40 h), Eta 2020 (+77 h) and Ian 2022 (+17 h).
- **Not changed:** the label window and the storm selection still use the first landfall, so the labels are unchanged.
- **Alternative:** also exclude barrier islands. That needs a hand-made island list and would change Ian's landfall to Punta Gorda.

### D4. County reference clock (`t_34kt_arrival_bt`)
- **Chosen:** the first time the **best-track Holland wind at the county centroid** reaches 34 kt sustained. It uses the same model as `wind_bt`, including the 0.85 land factor, on a 30-min step.
- **Fallback:** only **21% of pairs** ever reach 34 kt at the centroid; inland counties mostly don't. For the rest, `ref_time_bt` falls back to the **best-track closest approach** (`time_near_bt`), and `ref_time_kind` records which was used.
- **Alternatives:**
  - The radii-based arrival (`t34_arrival_bt`, which reaches more counties). You asked for the Holland run.
  - Any 10-km sample point in the county reaching 34 kt.
  - A lower threshold.
  - Dropping pairs that never see 34 kt, which would remove most of the zero/low labels and bias the evaluation.
- **On average,** the Holland centroid arrival is 2.5 h later than the radii-based arrival (median).

## Part 2: modeling-ready tables

### D5. Lead buckets (`forecast_leads.parquet`)
- **Rule:** for each pair and each L ∈ {72, 48, 24, 12} h, the row is the latest advisory with `advisory_time ≤ ref_time_bt − L`.
- **Extra pre-impact guard:** the advisory must also come before any best-track **radii-based** 34-kt arrival at the centroid. When the fallback reference is closest approach, tropical-storm winds can arrive before it.
- **Features vs. metadata:** `actual_lead_h` (hours from the advisory to `ref_time_bt`) is hindcast metadata, not a feature. Static features are **not copied** into the leads table; join them from `inputs_pairs` on `(storm_id, fips)`.
- **Advisory coverage:** advisories were collected only from first landfall −120 h to +24 h. A few early-forming storms may have older advisories that weren't fetched, but every bucket ≤ 72 h is covered for storms whose advisories start more than 72 h out.
- **Result:**

  | Lead | Pairs | Share of pairs | Storms |
  |---|---|---|---|
  | 72 h | 8,347 | 79% | 32 |
  | 48 h | 9,065 | 86% | 37 |
  | 24 h | 9,767 | 92% | 40 |
  | 12 h | 9,874 | 93% | 40 |

  Six storms that formed right at the coast have no eligible advisory at any lead: Bertha 2020, Colin 2022, Danny 2021, Emily 2017, Imelda 2019 and Mindy 2021. The full list per lead is in `data/processed/inputs/forecast_leads_report.csv`.

### D6. Folds
- **Leave-one-storm-out:** 46 folds.
- **Temporal holdout:** train is storms with landfall year ≤ 2021 (34 storms, 8,121 pairs); test is 2022–2025 (12 storms, 2,446 pairs).
- **Format:** `folds.json` stores the test storms and the explicit test pair keys (`storm_id|fips`).
- **Not included:** no nested validation split. Tuning inside a training fold is up to the modeler; the obvious choice is an inner leave-one-storm-out.
- **Alternative:** grouping by year, or by storm *and* overlapping counties. Neighboring storms share counties, but static features of a shared county are not leakage of the outcome.

### D7. Feature sets (`feature_sets.py`)
- **Three sets:**
  - `hindcast_bt`: best track + observed rain/soil moisture + static.
  - `forecast_fc48`: the ~48 h snapshot + static.
  - `forecast_leads`: per-lead forecast columns + static.
- **Removed from the features, compared with the old `data_inputs` list:**
  - `customers`. It is EAGLE-I's modeled customer count, which is the label's denominator. It would trip check (b), so Census `population` is used instead.
  - `fc48_lead_time_h`. It is measured to the best-track landfall, so it is hindcast information inside a forecast set (check (d)).
- **`soil_moisture_7d` is classed as hindcast.** Its 7-day window ends at the best-track arrival time. A forecast-time version would need a window that ends at the advisory time, plus ERA5-Land's ~5-day latency.
- **New in the vulnerability group:** `util_share_iou`, `util_share_coop` and `util_share_public`.

### D8. Leakage-check failures that were fixed
- **First run, 1 FAIL:** the `forecast_leads` set listed static columns that are not in the leads table. **Fix:** the check now validates against `forecast_leads` plus the static columns of `inputs_pairs`, which is how the table is meant to be used. A new test checks that the join has no clashing columns.
- **Second run, 1 FAIL:** the join clashed on `ref_time_kind`, which was in both tables. **Fix:** it was dropped from `forecast_leads`.
- **Final result:** 29 PASS, 0 FAIL. The tests include a perturbation test on Ian. It corrupts the future best track and the latest advisory; every other advisory's forecast columns stay bit-identical.

### D9. Label sanity check
- **What we compare:** the **simultaneous** state peak, which is the maximum over time of the summed 15-min county outages. This is the quantity a DOE state peak measures. We also report the sum of county peaks.
- **Scope:** both are computed over the modeling-pair counties only, so states at the edge of a storm are under-covered by design.
- **Reference figures:**
  - Taken from DOE situation reports, read from the PDFs themselves.
  - Ian SC/NC/VA have only "current outages" snapshots in the DOE reports. Those are lower bounds, so they are flagged only when we are more than 25% *below* them.
  - Michael AL has no 24-h peak in the reports, so the current count is used, also as a lower bound.
- **Result:** 4 of 18 state comparisons are flagged; see `label_sanity_check.csv` and section C of the notebook.

## Part 3: `visualizations.ipynb`

### D10. Style and palette
- **Palette:** the categorical colors are blue, orange and aqua, and no chart uses more than three. That palette passes the all-pairs color-vision-deficiency and normal-vision separation checks in the dataviz validator. Aqua is below 3:1 contrast, so it always appears with a legend.
- **Intensity classes:** these use a 5-step single-hue blue ramp, which passes the ordinal checks. Cat 1 and Cat 2 are merged because a 6-step ramp failed the adjacent-lightness check.
- **Diverging scale:** blue ↔ red with a grey midpoint.
- **Mode and export:** all figures are light mode and static (PDF + PNG in `figures/paper/`), because they are meant for the paper.

### D11. What each figure shows when you asked for something looser
- **"Modeled wind duration" (Ian panel):** hours ≥ 50 kt, county mean of the 10-km points. Hours ≥ 34 kt saturate across most of Florida for Ian.
- **The Ian 48 h forecast:** the advisory whose `lead_to_mainland_h` is closest to 48 (issued 26 Sep 21Z, 46 h ahead). A single advisory is easier to read on a map than per-county lead buckets.
- **Spearman decay:**
  - The metric is `fc_wind_peak_kt` (forecast) vs. `wind_peak_kt_bt` (best track), against `peak_frac_clipped`.
  - It is shown on two samples: pairs present at every lead (a fair comparison) and all pairs available at each lead.
  - The 95% intervals come from a storm-level bootstrap.
- **peak_frac vs. hours ≥ 50 kt:** only the 549 pairs with any ≥ 50 kt are plotted. The other 10,018 sit in one column at x = 0 and are summarized in the title.
- **Ownership boxplots:**
  - They use the new population-based mix: majority type, plus co-op share bands.
  - They are restricted to pairs with modeled ≥ 34 kt, which holds hazard roughly fixed.
  - Groups with fewer than 30 pairs are hidden (SPP and "Non-RTO other", 2 pairs each).
- **Missingness heatmap:** cells that are "not applicable" by design are excluded. Those are P-Surge for inland counties, and the forecast 34-kt arrival when the forecast never brings 34 kt. Without this, they hid the real gaps.
- **Leakage check:** the notebook reruns it live (about 4 s) instead of reading the JSON.

### D12. Imagery
- **Earth Engine:** it worked with the existing credentials, so section H shows a real composite. It uses the Cloud Score+ `cs_cdf ≥ 0.6` mask and a median over the 60 days before Ian's mainland landfall, built in `imagery_preview.py`.
- **Caching:** the PNGs are cached in `data/processed/imagery/`, and the notebook only reads them. If they are missing it tries Earth Engine, and if that fails it prints a placeholder.
- **Example tiles:** Downtown Fort Myers, Fort Myers Beach and Lehigh Acres, chosen to show urban, barrier-island and suburban-canopy texture.
- **Per-storm availability:** reused from the cached data-sufficiency check (granule `CLOUDY_PIXEL_PERCENTAGE < 20`) rather than recomputed with Cloud Score+.

## Part 4: wrap-up

### D13. What is committed
- **Committed:** code, notebooks (with outputs), figures, `data/processed/inputs/` (about 40 MB, every file well under GitHub's 100 MB limit), `folds.json`, the Sentinel-2 preview PNGs, and the small caches already tracked (`s2_cache`, `patch_counts`, learning curves).
- **Not committed:** raw data (`data/raw/`, which holds the Census key) or the regenerable EAGLE-I extract caches.
- **Branch:** `milestone1`, opened as a draft PR into `main`. Not merged.
