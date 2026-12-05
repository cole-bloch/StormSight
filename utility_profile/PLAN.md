# Plan: utility weather profiles, better ranges for severe counties, and the real-weather ceiling at 12 h

Hand-off plan for a NEW chat. Everything needed is here; do not re-explore the repo beyond the files named.
Written 2026-12-04. Run it **after** `storm_surprise/` finishes (both need all 8 cores).

Three parts, in this order (the HRRR download of part C runs in the background during part A):
- **A. Utility (and county) weather profiles** as new model inputs (sections 1-7).
- **B. Better 80% ranges for severe counties**, kept only if nothing gets worse (section 8).
- **C. Real-weather ceiling at 12 h** (NOT honest, a reference number only) (section 9).

Not in this plan: the causal/CATE question (Cole is looking into it on 2026-12-05; separate plan later) and the 2026
prospective test (already written in `model_fixes/REPORT.md` section 2; needs only a commit when Cole asks).

## 0. Rules (Cole's standing preferences)

- **Claude writes all code.** Cole reads results. Short, plain replies (explain any ML term in one line).
- **Lead every result with one % number**: density-weighted hit rate with the random baseline next to it.
- **Status update every ~5 min while jobs run** (big heading + time left). Realistic ETAs: past plans ran 4-8x faster
  than estimated (one leave-one-storm-out run of the best model = ~9 s on 8 cores).
- Run straight through; stop only if something is impossible or wildly off.
- Machine: 8 cores / 8 GB RAM, `.venv/bin/python`, repo root `/Users/cole/milestone_1_stat4243`. Never run Anthony's
  U-Net. Keep the 2024-2025 storms. Stream big files (pyarrow), never load a whole yearly EAGLE-I CSV into pandas.
- **Folder rule:** all new code and outputs in `utility_profile/`. Every other folder (`short_lead/`, `model_fixes/`,
  `storm_surprise/`, `outage/`, `cnn/`, ...) and `outage_pipeline.py` are import/read-only. Do not call functions that
  write into them (e.g. `cnn/history_features.py:build_daily`, which downloads and writes into data/processed/cnn).
- **Outside services:** generic User-Agent `research-client`, one request at a time, 1 s pause. Never send Cole's name
  or email anywhere.
- **Git:** stay on branch `model-fixes`; commit/push only if Cole asks. Large outputs go in `utility_profile/data/`
  (add `utility_profile/data/` to .gitignore only if Cole asks to commit).
- Don't re-suggest Anthony's failed ideas: XGBoost tuning, yes/no classifier, forecast rainfall, NHC wind radii,
  ensemble tracks / GEFS spread, transformers, adding non-hurricane storms (blizzards etc.) as training rows.
  (This plan uses ordinary weather days only to build **input features**, like Anthony's history inputs that worked.)

## 1. Context and why

- Task: predict each county's peak share of customers without power (`y`, 0-1) in a hurricane. 46 Atlantic storms
  2016-2025, 10,567 county-storm pairs (1,739 severe, y > 0.2). Best model = Anthony's XGBoost
  (`outage/best_xgboost.py`), scored leave-one-storm-out (train on 45 storms, predict the 46th, repeat).
- Current honest numbers (density-weighted hit, random 8.7% / error removed):
  A 36 h before landfall 56.7% / 62.7%; **A 12 h 63.5% / 65.6%**; **B 12 h (12 h before the storm reaches each county)
  65.9% / 66.7%**. With the fix-3 gust fill: A 36 h 59.9 / 63.0, A 12 h 67.1 / 66.6, B 12 h 66.5 / 68.1.
  At 12 h the honest model equals a model given the storm's real path (`model_fixes/results/ceiling_12h.csv`).
- Error audit (2026-12-04, A 36 h residuals on the log scale): only ~10% of the error is storm-wide. A county's error
  does NOT repeat across storms (corr -0.04 with its mean error in earlier storms), but the **dominant utility's does a
  little (+0.13)**. Unused static county data (canopy, forest, year built, roads, substations) explains nothing
  (|rho| <= 0.05). The observed local rain and gust explain the most (+0.28 / +0.27), and forecasts can't supply them.
- Anthony's ordinary-day history inputs (`cnn/history_features.py`: h_days_01/1/5, h_p99, h_max, h_mean;
  `cnn/history2_features.py`: h2_evt_* on the state's worst days) count how often a county loses power, but never
  measure **how strong the weather was**. Together with GEFS they are worth +8 to +14 pts of hit rate (model_fixes
  baseline B4). This plan adds the missing piece: outages **per unit of measured weather**, pooled by utility.
- Learning curve (`model_fixes/results/learning_curve.csv`, A 12 h): error removed 63.0 / 64.3 / 64.6 / 65.3 / 65.6
  when training on 10 / 20 / 30 / 40 / 45 storms: still creeping up but flattening (~+0.3 per 5 storms at the end).
  Information per storm, not storm count, is the limit, which is what this plan targets.
- Realistic expectation: +1 to +3 pts. Say so in the report whatever happens.

## 2. Scoring (reuse, don't rewrite)

- `short_lead/score.py`: `attach(pred)`, `metrics(d, mask=None)`, `fmt(m)`, `compare(d, r, mask, n_boot=1000, seed=0)`.
- `model_fixes/common.py` (put `model_fixes/` on sys.path, then `from common import ...`):
  `load("L12")` / `load("L12_pc")` / `load("L36")` -> (table, tracks) with pop_density_per_km2 and year;
  `load(name, table_dir=ROOT/"model_fixes/data")` = gust-filled tables; `features(per_county)` from
  `short_lead/run_model.py`; `loso_splits(storms)`; `run_split(d, Z, tracks, splits)` (best XGBoost, 200 simulated
  tracks); `evaluate(pred, reference, label, mask=None, placebo=None)` -> one row with the bootstrap difference, the
  2016-19 / 2020-25 half signs, placebo difference.
- Reference predictions: `short_lead/results/pred_A_L12.parquet`, `pred_B_L12.parquet`, `pred_A_L36.parquet`.
  First reproduce them exactly with `run_split` on the unmodified tables (assert max abs diff < 1e-9); stop if not.

## 3. Data (all checked 2026-12-04)

- **Outages, 15-min, every county:** `data/raw/eaglei/eaglei_outages_{2014..2021}.csv` (columns fips_code, county,
  state, `sum`, run_start_time) and `data/raw/eaglei_figshare/eaglei_outages_{2022..2025}.csv` (fips_code, county,
  state, `customers_out`, run_start_time, total_customers). ~1 GB per year. Check which folder has the fuller 2022.
  `cnn/history_features.py:daily_year(path, fips)` streams one file and returns the worst moment per county-day
  (columns fips, day, out); import and reuse it (it only reads). Extend it in your own code to also count, per
  county-day, the 15-min records with out >= 1% of customers (restoration/duration).
- **Customers per county:** `data/processed/modeling_table.parquet` column `customers` (use the same denominator as
  Anthony: `d.drop_duplicates("fips").set_index("fips").customers`).
- **Hurricane windows to exclude:** modeling_table `win_start`, `win_end` per storm. Exclude every day inside any of the
  46 windows from all profiles.
- **Utility per county:** `data/processed/inputs/inputs_pairs.parquet` columns `utility_id`, `dominant_utility`,
  `ownership`, `state` per (storm_id, fips). Map each county to the mode of its utility_id over its rows.
- **Weather, daily, measured:** IEM daily summaries. Tested working:
  `https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py?network=FL_ASOS&stations=MIA&year1=2022&month1=9&day1=26&year2=2022&month2=9&day2=30&var=max_wind_speed_kts&var=max_wind_gust_kts&var=precip_in&format=csv&na=blank`
  -> station, day, precip_in, max_wind_speed_kts, max_wind_gust_kts. Station list (1,369 stations with lat/lon):
  `model_fixes/data/cache/asos/stations.parquet`; `model_fixes/fix4_asos.py` has `hav()` (km) and `county_latlon()`.
  Request per state network with several stations per request (test how many `stations=` the endpoint accepts),
  2014-01-01 to 2025-12-31. Blank gust -> use max_wind_speed_kts. Cache raw CSVs in `utility_profile/data/iem/`.

## 4. Profile definitions (fixed now, before any scoring)

**County-day weather:** gust_d = max over stations within 50 km of the county centroid (else the nearest station within
100 km; else missing) of the daily max gust on day d and d-1 (outages lag; EAGLE-I days are UTC, IEM days local).
rain_d = mean precip_in over the same stations on day d and d-1 (sum of the two days).
**County-day outage:** frac_d = daily max out / customers (clip 0-1); dur_d = hours with >= 1% out (records x 0.25 h).

For storm s, use only **ordinary days before s's window** (2014-01-01 up to win_start of s, excluding all 46 windows).
Profile of a unit (utility u, or county c) over those days, customer-weighted across its counties:

| Feature | Definition |
|---|---|
| `p_calm` | mean frac on days with gust < 20 kt (background) |
| `p_g30` | mean frac on days with 30 <= gust < 40 kt |
| `p_g40` | mean frac on days with gust >= 40 kt |
| `p_slope` | OLS slope of log10(frac + 1e-4) on gust, days with gust >= 20 kt |
| `p_rain` | mean frac on days with rain >= 2 in and gust < 30 kt, minus p_calm |
| `p_restore` | median dur on days with frac >= 1% (lower = faster restoration) |
| `p_n40` | number of days with gust >= 40 kt (reliability) |

Shrink each bin mean toward the state value: (n * unit + 20 * state) / (n + 20), n = days in the bin.
Utility features are prefixed `u_`, county features `c_`.

**Track record** (variant V3 only): `u_track` = mean log10 residual, log10(y + 0.001) - log10(pred + 0.001), of the
utility's pairs in storms that made landfall >= 3 days before s. Residuals for the held-out storm h's fold come from
nested predictions (models that never saw h): compute nested A-lead predictions in `utility_profile/data/` with
`model_fixes/common.py:_nested_one(d, Z, tracks, [h], others, {})` over all 46 outer storms (~4.5 min per lead).
Training storms' track records use the same fold's nested predictions (weak training-side leak, noted in report).

## 5. Variants and tests

Leads: **A 12 h and B 12 h (decision)**, A 36 h (crew staging, information). Original tables; repeat the winner on
the gust-filled tables at the end.
- **V1** best model + utility profile (`u_*`).
- **V2** best model + county profile (`c_*`) (county profile shrunk toward the utility value, k = 20, instead of the
  state).
- **V3** V1 + `u_track`.
- **Placebo** for any variant that passes: shuffle the profile rows among utilities (whole rows, seed 0), refit, score.
- Also report: correlation of each profile feature with the current model's residual (A 12 h), and the per-feature
  gain from adding it alone (information, not for adoption).

**Pre-set adoption rule** (same as model_fixes): at A 12 h or B 12 h, vs the reference: error-removed gain with 95%
storm-bootstrap interval lower bound > 0; hit rate not down by > 1 pt; same sign in 2016-19 and 2020-25; placebo loses
the gain. Several variants are tried: say so in the report. If nothing passes, say so in the first line.

## 6. Steps and time (~2-3 h wall, mostly downloads running in the background)

1. Reproduce the reference predictions (2 min).
2. Start the HRRR real-weather download of section 9 in the background (~1-2 h, network-bound).
3. EAGLE-I daily reduction for every county in the 46 storms, 2014-2025 (~15-25 min, background; save
   `utility_profile/data/eaglei_daily.parquet` with fips, day, out, n15_ge1pct).
4. IEM daily download (~10-20 min, background, network-bound) and county-day weather
   (`utility_profile/data/county_weather.parquet`). Throttle so steps 2 and 4 together stay polite (each source one
   request at a time).
5. Profiles per storm (`utility_profile/data/profiles.parquet`: storm_id, fips, u_*, c_*, u_track) (~5 min).
   Sanity checks: p_g40 > p_g30 > p_calm for most utilities; print the 10 most and least fragile utilities with
   names (`dominant_utility`) so Cole can see the profile makes sense (e.g. compare FPL, Duke, Entergy, co-ops).
6. Runs V1-V3 at 3 leads (~5 min), placebo, gust-fill repeat (~5 min).
7. Part B, ranges (section 8) (~20-30 min). Uses the final point model (V-winner if adopted, else the reference).
8. Part C, ceiling (section 9): R1 right away (~2 min); R2 when the download finishes (~5 min).
9. `results/summary.csv`, figures (load the `dataviz` skill first): outage share vs gust bin for a few named
   utilities; range coverage by severity, old vs new; and `REPORT.md`.

## 7. REPORT.md (short, plain English)

- Line 1: the answer for each part, e.g. "A utility's weather profile raises the 12 h forecast from X% to Y% (random
  8.7%) / does not help. New ranges: kept / removed (why). Real-weather ceiling at 12 h: Z%."
- Part A table: variant x lead: hit_w, removed_w, d_removed_w [CI], storms better, halves, placebo, passes. The
  utility profile table (most / least fragile utilities, their p_g30 / p_g40 / p_restore) in plain words.
- Part B table: old vs new ranges at each lead: coverage all / severe / non-severe / each half, width, CRPS, state
  totals, and the keep-or-remove decision with the rule line that decided it.
- Part C table: where the accuracy goes at 12 h and 36 h: honest -> real track -> real track + real weather (R1, R2),
  weighted and unweighted hit and error removed. Label every ceiling NOT HONEST.
- Limits: few 40+ kt ordinary days for some utilities; station distance; profile uses days before each storm only;
  several variants tried.
- How to rerun.

Then summarise for Cole in a few lines (lead with one %), and add the outcome to memory
(`stat4243-xgb-causal-plan.md`).

## 8. Part B: better 80% ranges for severe counties (kept only if nothing gets worse)

**Problem** (`model_fixes/REPORT.md` section 5, `model_fixes/results/fix6.csv`): the fix-6 ranges cover 79.6% of
counties overall at A 36 h (unweighted; target 80%) but only **64.0% of severe counties (48.9% density-weighted)**:
big outages land above the range because one residual pool serves every county and big outages are under-predicted.

**Baseline = fix-6 method**, recomputed at **A 12 h, B 12 h and A 36 h** on the final point model. Reuse
`model_fixes/fix6_intervals.py` (import `interval`, `coverage`, `_choose_one`, `QS`, `LV`, `E`; copy the logic of
`run_point` for version A; for version B use `run_split` on `load("L12_pc")` with `per_track=True` and with
`truetrack=True`, as run_point does for A; its version-B path uses C with outages, do NOT use it). CRPS:
`M3/run_m3.py:crps_quantiles`. State totals as in fix 6 (`score()`; one residual quantile shared by a storm's counties).

**New method (fixed now):** the same joint / joint-scaled construction, but the residual pool is **conditional on the
predicted level**: split the other storms' pairs into 3 bins by their true-track prediction at the terciles of those
predictions (computed on the pool, excluding the held-out storm); each county of the held-out storm uses the pool of
the bin its mean prediction falls in. The choice joint vs joint-scaled per held-out storm stays as in `_choose_one`.
A residual pool that is shifted up in the top bin also moves that bin's range up, which is the point.

**Point predictions must not change:** assert the `pred` column is identical (max abs diff 0) to the point model's,
so hit rate and error removed are unchanged by construction.

**Keep rule (pre-set; Cole's instruction: if it makes anything worse, remove it).** Keep the new ranges only if ALL of
these hold at ALL three leads; otherwise keep the fix-6 ranges everywhere and report "removed" with the failing line:
1. overall 80% coverage (unweighted) within 77-83%, overall and in 2016-19 and 2020-25 separately;
2. severe-county coverage (unweighted and density-weighted) higher than fix 6, storm-bootstrap 95% interval of the
   difference above 0 (1,000 draws, seed 0);
3. non-severe coverage not below 75%;
4. CRPS (unweighted, 19 levels) not higher than fix 6 (point estimate);
5. state-total coverage not down by more than 2 pts;
6. mean width (unweighted) not up by more than 25%.

## 9. Part C: real-weather ceiling at 12 h (NOT honest; reference only, nothing is adopted)

**Why:** completes the "where does the accuracy go" table. Known so far (density-weighted hit / unweighted hit):
honest A 12 h 63.5 / 63.1, B 12 h 65.9 / 65.6; real track A 12 h 68.4 / 65.7, B 12 h 65.9 / 66.5
(`model_fixes/results/ceiling_12h.csv`); 36 h: honest 56.7 / 55.1, real track 62.4 / 61.6, real track + real HRRR
weather 70.6% unweighted (Anthony, `cnn/EXPERIMENTS_LOG.md` line ~81, `cnn/overnight_scripts/e26.py`).

**R1 (no download, run first):** the real track (`run_split(..., truetrack=True)`) plus real-weather columns already in
`data/processed/inputs/inputs_pairs.parquet`: `era5_gust_kt_max`, `era5_gust_kt_mean`, `rain_obs_mm_max`,
`rain_obs_mm_mean` (merge on storm_id, fips). Leads A 12 h, B 12 h, A 36 h.

**R2 (Anthony's HRRR version):** for each storm, every hour from landfall - 24 h to landfall + 96 h (modeling_table
`landfall_time`), read the HRRR 1-hour forecast valid at that hour (Anthony's `cnn/hrrr_maps.py` uses `wrfsfcf01`):
import `short_lead/hrrr_features.py` and call `_hour(hour - 1 h, 1)` (gust, hourly-max 10 m wind) and
`_rain(hour - 1 h, 1)` (1-hour rain), 12 threads. Per county (pixels from `hrrr_features.pixels()`, which reads
`short_lead/data/cache/hrrr_pix.pkl`): `rw_gust_max`, `rw_gust_mean`, `rw_wind10_max`, `rw_h20`, `rw_h25`, `rw_h30`
(mean hours with gust >= 20/25/30 m/s), `rw_rain` (total). Cache per storm in `utility_profile/data/hrrr_real/`.
Herbie writes temporary GRIB pieces under `data/raw/hrrr` (gitignored, deleted after reading). Expect ~10-20 GB
streamed. Storms with < 80% of hours readable: report and fall back to R1 for them.
Check: at A 36 h, R2 should land near Anthony's 70.6% unweighted (within ~2 pts; his model differed slightly).

**Output:** `results/ceiling_weather.csv` and the Part C table in REPORT.md.
