# Plan: short-lead forecasting (down to 3 h), per-county lead (2a), and updating from observed outages (2b)

Written 2026-12-03 for a fresh Claude Code chat with no memory of earlier sessions. Read the whole file before starting.

## 0. Who you are working for and how

Cole Bloch, STAT 4243 student. Repo: `cole-bloch/StormSight` (private), local copy `/Users/cole/milestone_1_stat4243`.
Python is `.venv/bin/python`. Teammates: Anthony (CNN, U-Net, boundary tracker, and the project's best XGBoost) and Mark (simulation work).

Working rules (all come from Cole's direct requests):
- **You write all the code.** Present ideas as "here's the idea, its drawbacks, what works". Don't phrase them as instructions for Cole.
- **Keep replies short.** Use bullets and small tables. Explain ML in plain words, with a concrete county or storm example.
- **Lead with one % number.** When Cole asks how good something is, use the hit rate defined in §2. Always put the random-guess baseline next to it, and say which weighting the number uses.
- **Weighting means population density.** "Weighted" always means weighting by `pop_density_per_km2`; this is the project's scoring weight. Per-county scoring is not used. Cole also likes the threshold-free "error removed" number (§2).
- **Long jobs:** give a time estimate up front. Post a status update about every 5 minutes as a big heading, e.g. `# ⏱ ~25 min left — GEFS downloads`. Say plainly whether the wait is a download or computation.
- **Laptop limits:** 8 CPU cores, 8 GB RAM, no GPU. Never run Anthony's U-Net or CNN training. Cole's laptop can't handle it.
- **Credit Anthony's work as the team's.** Don't re-recommend things he already built (§3). The transformer models are **not used**. Non-hurricane storms were tried and hurt accuracy, so don't add them.
- **Folder rule:** put all new code, results and figures in `short_lead/`. Don't edit code outside it: `cnn/`, `outage/`, `Cole_Milestone_2/`, `M3/` and `outage_pipeline.py` are import-only. If an Anthony function needs changing, copy it into `short_lead/` and change the copy. Anthony's scripts may write data files into `data/processed/cnn/`, which is gitignored and is where they normally write.
- **Git:** create a local branch `short-lead` from the current HEAD (`cole-images`, which is `milestone1` plus one commit). Commit or push only when Cole asks.
- **Data years:** keep the 2024–2025 storms. Cole says they matter.

## 1. Goal

Cole's framing: the project's goal is **prediction accuracy at every lead time**. Staging repair crews is one use of the forecast, not the definition of the goal. The deliverable is an accuracy-vs-lead curve down to **3 hours before landfall**, with three versions:

| Version | Rule for when each county's forecast is made |
|---|---|
| **A. Storm lead** (the report rule today) | One forecast per storm, issued L hours before landfall |
| **B. Per-county lead (2a)** | Each county gets the latest forecast that still expected the storm to be at least L hours from *that county*. Example: North Carolina is forecast while the storm is still over Florida. |
| **C. Per-county lead + observed outages (2b)** | Version B, also updated with the outages already observed in counties the storm has already hit |

Cole's target: move the density-weighted hit rate of the best model from **57% to 60% or more**. He knows that shorter leads and per-county leads answer slightly different questions (§6.3), so always label which version a number comes from.

## 2. How to score (use these exact definitions)

Everything is **leave-one-storm-out (LOSO) over all 46 storms**. This is Anthony's protocol: each storm is predicted by a model that never saw it. Do not switch to the 2022–2025 test split used in Milestones 2 and 3.

- **Label `y`:** peak share of a county's customers without power (EAGLE-I) in the window from landfall − 24 h to landfall + 7 days. There are 10,567 county-storm pairs, and 1,739 of them are severe (`y > 0.2`).
- **Hit rate (the headline number):** flag as many counties as truly had `y > 0.2`, counted over all storms pooled, choosing the counties with the highest predictions. The hit rate is the share of flagged counties that really were severe.
  - With density weighting, use weights `w = pop_density_per_km2`. The number of flagged counties stays the same (the unweighted severe count); the share is computed with weights.
  - Random-guess baseline = the weighted share of severe counties.
- **Error removed:** 1 − (weighted mean absolute error) / (weighted mean absolute error of a naive guess). The naive guess for a storm is the plain average `y` of all the *other* storms.
- **Also report, so results stay comparable with Anthony's:** unweighted hit rate, ρ (Spearman within each storm, averaged over storms), and AUC for `y > 0.2`.
- **Uncertainty:** paired bootstrap over storms (resample storms; 1,000 draws, seed 0), and count how many storms improved.
- **Reuse existing code; don't copy it:** `slides_addendum/build.py` `best_model()` and `weighted_scoring/best_model.py` already compute these, and `cnn/lab.py` `score()` does ρ, AUC, hit rate and bootstrap intervals. Write one `short_lead/score.py` that wraps them.
- **Population density:** in `data/processed/inputs/inputs_pairs.parquet`, column `pop_density_per_km2`, keyed by `storm_id` and `fips`.

## 3. What already exists (don't rebuild what Anthony built)

**The best model (single XGBoost, 36 h storm lead): `outage/best_xgboost.py`.** It reads `outage/table.parquet`, `outage/features.txt` and `outage/simulated_tracks.npz`, and writes `outage/predictions.parquet`.
- It trains on the **true track**: columns `dist_km`, `signed_dist_km`, `speed_kmh`, `vmax_kt_near` and `track_vmax_kt`, which describe where past storms really went.
- For the held-out storm it averages predictions over **200 simulated tracks** around the official forecast.
- Target: `log10(y + 0.001)`. XGBoost settings: 300 trees, depth 4, learning rate 0.05.
- 49 context inputs and 5 track inputs:

| Context group | Columns |
|---|---|
| County and utility | customers, utility, SVI, grid, coast, elevation |
| Outage history | `h_*` and `h2_*` |
| Storm at advisory time | `rc_vmax_now_kt`, `rc_pmin_now_mb`, `rc_lead_h` |
| NHC wind probabilities | `rc_p34`, `rc_p50`, `rc_p64` |
| Soil moisture | `fc_soil_moisture` |
| GEFS gust forecast | `ge_*` |

In this table the `rc_*` columns hold the **storm-level** advisory values. Anthony's "unified code" aliases `fc_*` to `rc_*`; see `cnn/overnight_scripts/e11.py`.

**Current scores, unweighted, from `data/processed/cnn/lab/results.csv`:**

| Storm lead | 72 h | 48 h | 36 h | 24 h | 12 h |
|---|---|---|---|---|---|
| Best model `S+GE+H2_L{L}:RCT-MC`, hit rate | 47.2% | 50.8% | **55.4%** | 58.0% | 63.3% |
| ρ | 0.525 | 0.542 | 0.570 | 0.583 | 0.606 |

- **36 h, density-weighted:** hit rate **57.2%** (random 8.7%), error removed **63%**. Unweighted: 55.4% (random 16.5%), error removed 39%. Source: `weighted_scoring/results/best_model_density.csv`.
- **Per-county lead at 36 h** (`C+GE+H2:RCT-MC`): hit rate 57.9% vs 55.4% for the storm lead. Anthony's caution (`cnn/REPORT.md` §7.11): most of the gain comes from inland counties getting closer-in forecasts. Inland counties get a median 34 h of real notice under the per-county rule, against 50 h under the storm rule. At 48 h per-county notice, ρ was no better than the storm rule.
- **Ceilings (not honest, unweighted):** the same model given the real track scores 61.6%; given the real track and the real weather (HRRR analysis), 70.6%.

**Anthony's code to reuse (all in `cnn/`; read the docstrings):**

| Script | What it does |
|---|---|
| `forecast_features.py --lead H` | Storm-lead forecast features from the latest NHC advisory issued ≥ H h before landfall: forecast-track geometry, NHC wind probabilities, HRRR soil moisture, `fc_lead_h`. Downloads the advisory zips from NHC's GIS archive into `data/raw/nhc_fcst/`. |
| `rolling_features.py --lead H` | Per-county lead (2a); `rc_*` columns, `rc_notice_h`. |
| `gefs_features.py` (add `rolling` for per-county) | GEFS control-run gusts (`ge_*`). Uses only 00 UTC runs, the latest started ≥ 6 h before the advisory's synoptic time. 2016–2019 come from the reforecast; from 23 Sep 2020 on, the operational run. Eight early-2020 storms have none. |
| `mc_tracks.py` | `perturb()` and `geometry()` for the simulated tracks; `chosen_advisories(d, tag)`. |
| `mc_rolling.py --lead H` | `fold()` and `samples()`: the true-track Monte Carlo model (RCT-MC) for the per-county lead. |
| `overnight_scripts/e21.py` | **Template.** The exact loop that built `S+GE+H2_L{72,48,24,12}:RCT-MC`: rebuild the forecast columns for a lead, alias them to `rc_*`, attach GEFS, simulate 200 tracks with seed 0, run `R.fold`. Copy its logic into `short_lead/`. |
| `hrrr_forecast_maps.py` | Honest HRRR *forecast* maps: max gust, max 10 m wind, rain, hours of gusts ≥ 20 and ≥ 30 m/s. Run rule: latest 00/06/12/18 UTC cycle started ≥ 2 h before the advisory. |
| `evaluate.py` `hrrr_pixels()` | County → HRRR grid cells. |
| `lab.py` | Scoring harness. |

**Local data:**
- `data/raw/eaglei/` (2014–2021) and `data/raw/eaglei_figshare/` (2022–2025): the 15-minute EAGLE-I records, about 12 GB.
- `data/processed/eaglei_filtered.parquet`: 10.8 M rows of `fips`, `customers_out`, `time`, already filtered to the storm windows. **Use this for 2b.**
- `data/processed/modeling_table.parquet`: per pair, `landfall_time`, `peak_time`, `time_near` (best-track closest approach; use it for analysis only, never as an input), `cx`/`cy`, `win_start`/`win_end`.
- Other local inputs: `data/raw/nhc_wsp/` (757 wind-probability zips), `data/raw/atcf/` (a-decks), `data/raw/hurdat2/`, `data/raw/census/`.
- The label-cleaning rules (doubled readings) are in `outage_pipeline.py` `build_labels()`.

**Missing locally.** Anthony's processed files (about 18 GB) are gitignored and live only on his machine:
- everything in `data/processed/cnn/` except CSVs: `forecast_storm_county*.parquet`, `rolling_storm_county*.parquet`, `gefs_cache/`, `gefs_*storm_county*.parquet`, `history2_storm_county.parquet`, `hrrr/grid.npz`, `mc/tracks*.pkl`, `fc_cache*/`, `lab/pred_*.parquet`
- `data/raw/nhc_fcst/`

**Missing Python packages:** `herbie-data`, `xarray`, `cfgrib`, `eccodes`. Install them into `.venv`, and list them in `short_lead/requirements-extra.txt`.

**Shortcut.** You don't need `lab.base()` and its missing history and extra-data files. The lead-independent columns (county data, `h_*`, `h2_*`, true-track columns) are already in `outage/table.parquet`. For each new lead, rebuild only the lead-dependent columns:
- `rc_dist_km`, `rc_signed_dist_km`, `rc_speed_kmh`, `rc_vmax_near_kt`, `rc_track_vmax_kt`
- `rc_vmax_now_kt`, `rc_pmin_now_mb`, `rc_lead_h`, `rc_p34`, `rc_p50`, `rc_p64`
- `fc_soil_moisture`, `ge_*`
- the 200 simulated tracks

## 4. Is a 3 h lead possible? Yes, with four caveats the code must handle

1. **NHC issues full forecasts every 6 h** (synoptic times 00/06/12/18 UTC, published about 3 h later).
   - "Lead 3 h" means the latest forecast issued ≥ 3 h before landfall, so the realised lead is 3–9 h. Leads of 3, 6 and 9 h will often pick the same advisory.
   - Always record and plot the **realised** lead, as `rc_lead_h` and its median per lead.
   - Optional true-3 h version, last: NHC's 3-hourly intermediate public advisories give the current position and intensity. Use them to refresh the storm's starting point and current wind.
2. **Part of the track is already in the past.**
   - The training geometry uses the whole window (from landfall − 24 h). At a 3 h lead the forecast track starts only 3–9 h before landfall, so counties the storm already passed get the wrong distance.
   - **Fix (required for leads ≤ 18 h):** prepend the *operational* track so far, i.e. the starting positions and intensities of all earlier advisories. That is honest information. Compute geometry against past track plus forecast, and perturb only the forecast part in the Monte Carlo.
3. **Some labels have already peaked.** Checked 2026-12-03 from `modeling_table.parquet`, the share of pairs whose peak happened before landfall − L:

| Lead | All pairs | Severe pairs | Storms with a severe pair already peaked |
|---|---|---|---|
| 12 h | 4.5% | 1.7% | 9 |
| 6 h | 7.2% | 2.5% | 15 |
| 3 h | 8.7% | 3.0% | 19 |

   Report every score twice: on all pairs, and on pairs **not yet peaked at their issue time**. The second is the fair number.
4. **The GEFS forecast gets stale.** Only one GEFS run a day is used, so at short leads its gusts are 6–30 h old.
   - Keep the 00 UTC rule as the main version, so 2016–2019 (reforecast, 00 UTC only) and 2020+ are treated alike.
   - Sensitivity check: for 2021+ storms, use all four daily cycles.
   - The natural short-lead input is **HRRR forecasts** (§5 Phase 3). HRRR runs every hour, and it already assimilates radar and GOES satellite data. That is why separate radar and satellite inputs are parked (§8).

## 5. Phases (do them in order, and check in with Cole after each)

### Phase 0: setup and data (start here)

1. Check which files in §3's "Missing locally" list exist. If they're missing, tell Cole **once** that copying them from Anthony would save the GEFS downloads, and give him the exact list. **Don't wait for his answer;** start rebuilding the cheap parts:
   - NHC advisory zips: small; `forecast_features.advisories()` downloads them.
   - `hrrr/grid.npz`: the lat/lon arrays of any HRRR surface file, via Herbie.
2. Install the missing packages.
3. **Time and size check:** before any bulk GEFS or HRRR download, check the size of one file, then give Cole a total download size and ETA.

### Phase 1: harness and baseline (must pass before anything else)

- `short_lead/score.py`: the scoring from §2.
- `short_lead/build_lead.py --lead H [--per-county]`: builds the lead-dependent columns and simulated tracks for one lead, following `e21.py`.
  - Storm lead calls `forecast_features.main(H)`, then aliases `fc_*` → `rc_*`.
  - Per-county lead calls `rolling_features.main(H)`.
  - Then GEFS via `gefs_features.run_maps(init_for(synoptic))` and `county_features`, and 200 tracks with `rng = np.random.default_rng(0)`.
  - Output: `short_lead/data/table_L{H}[_pc].parquet` and `short_lead/data/tracks_L{H}[_pc].npz`, in the same shape as `outage/table.parquet` and `outage/simulated_tracks.npz`.
- `short_lead/run_model.py`: the `fold()` logic of `outage/best_xgboost.py`, run over a given table and tracks. Output: `short_lead/results/pred_<version>_L{H}.parquet`.
- **Checks:**
  1. Run `outage/best_xgboost.py` unchanged. It must give ρ 0.5697 and AUC 0.856, and `score.py` on its output must give an unweighted hit rate of 55.4% and a density-weighted one of 57.2%.
  2. Rebuild the 36 h columns with `build_lead.py --lead 36`. They must match `outage/table.parquet` (`rc_*` and `ge_*` to about 1e-6).
  3. Using the saved `outage/simulated_tracks.npz`, `run_model.py` must reproduce `outage/predictions.parquet`.
  4. With newly simulated tracks, small differences are expected. Report them.
  5. If a check fails, stop, find the cause, and tell Cole.

### Phase 2: version A, the storm-lead curve down to 3 h

- Leads: **72, 48, 36, 24, 18, 12, 9, 6, 3 h.** Include the §4 track-prepending fix for leads ≤ 18 h, and check that it changes nothing at ≥ 24 h.
- The 72/48/24/12 results should land near Anthony's numbers in §3. Explain any gap.
- Output: per lead, the scores (both label subsets from §4.3) and the realised median lead.

### Phase 3: HRRR forecast gusts as a short-lead input

- New `ge`-style county features from the honest HRRR forecast run:
  - the latest *hourly* HRRR run initialised ≥ 2 h before issue time
  - also try the 00/06/12/18 UTC runs: they reach 36 h until Dec 2020 and 48 h after
  - features: max gust, max 10 m wind, hours of gusts ≥ 20/25/30 m/s, total rain, and the hours of the window the run covers
- Reuse the reading code of `hrrr_forecast_maps.py` and `hrrr_pixels()`. Herbie fetches only the needed variables by byte range.
- **Where to try it:** leads ≤ 18 h, which is where hourly runs reach landfall. HRRR's archive starts in 2014, so all 46 storms are covered.
- **Training issue:** the model trains on true tracks, but no "true" HRRR forecast exists. Do what Anthony did for GEFS: use the honest forecast field as a context input for training storms too, built with the same rule at the same lead.
- **Checks:**
  - placebo: shuffle the HRRR features between counties within each storm; the gain must vanish
  - the gain must appear in both 2016–2019 and 2020–2025
  - paired bootstrap
- Keep the feature only if it passes all three.

### Phase 4: version B (2a), per-county lead at every lead

- Same leads, via `build_lead.py --per-county`, with GEFS in `rolling` mode, and HRRR if Phase 3 kept it.
- **Comparisons:**
  1. Version A vs B at the same L, labelled clearly: B gives inland counties closer-in forecasts.
  2. **Notice-matched:** compare B at L with A at the L′ whose median real notice matches. Anthony's per-county column `rc_notice_h` and modeling-table `time_near` (for analysis only) let you compute real notice.
- Report the hit rate for counties hit more than 12 h after landfall separately. That is where 2a should help.

### Phase 5: version C (2b), update from outages already observed (new; nobody has tried it)

**Idea.** By the time county *c*'s forecast is made at its issue time *t_c*, EAGLE-I already shows outages in counties the storm has passed. If those came in higher than the model predicted (the storm is worse than forecast), raise the forecasts for the counties still ahead.

The motivating case is Helene (2024): it made landfall in Florida's Big Bend, then did catastrophic damage in western North Carolina about a day later.

**Key fact.** 2b only has data to work with at **short per-county leads**. At a 36 h per-county lead, Helene's NC forecast is issued before the Florida landfall, so nothing has been observed yet. Expect 2b to matter at per-county leads of 12 h or less, and say so.

**Honest replay rules.** Assert all of these in code:
- Use only EAGLE-I rows with `time ≤ t_c − 1 h` (allows for reporting delay). Apply the same doubled-reading cleaning as `build_labels()`.
- Decide which counties are "already passed" from the **operational** track so far (advisory starting positions). Never use `time_near` or the best track.
- All model predictions used to compute the surprise must be out-of-fold, from the same LOSO fold.

**Signals at *t_c*:**
- **Storm surprise S:** log of (observed max outage so far ÷ predicted outage), density-weighted, over passed counties. Shrink it toward 0 when few counties have passed: S·n/(n+k).
- **Nearby observed outage:** distance-weighted current outage share in passed counties within 100–200 km of *c*.
- **County *c*'s own outage share so far.** At short leads the outer bands may already be there.

**Two ways to use them, in order:**
1. **Simple update:** `log pred_c ← log pred_c + β·S`, fitting β and k LOSO. Two parameters, hard to overfit. Do this first.
2. **Model inputs:** add the signals as XGBoost inputs. Training storms need the same replay at the same lead, which is honest because it uses only their own past-time records.

**Score:** per-county leads 24/12/6/3 h, with vs without 2b, on counties **not yet peaked and not yet passed** at *t_c*. Also show Helene, Ian and Michael individually, county examples included; Cole likes concrete cases.

### Phase 6: write-up

- **`short_lead/REPORT.md`:** plain-English bullets and small tables.
  - Lead with the density-weighted hit rate at each lead for versions A/B/C, with the random baseline.
  - Error removed. The unweighted ρ, AUC and hit rate in a second table.
  - Both label subsets from §4.3, the realised leads, and the ceilings (61.6% / 70.6%, unweighted).
  - The reframe from §1, in one paragraph.
  - How to rerun.
  - State plainly anything that did not help.
- **Main figure** (load the `dataviz` skill first):
  - x = realised lead in hours (3 → 72, closer to landfall on the right)
  - y = density-weighted hit rate
  - one line each for A, B and C, a dashed random baseline, ceiling markers
  - PNG and PDF in `short_lead/figures/`
- **One slide-ready figure** comparing per-county lead with and without 2b. Cole may add it to his deck: `slides_addendum/build.py` shows the deck's style.

## 6. Pitfalls to keep in mind

1. **Leakage is the main risk.** Every input must exist at its issue time:
   - advisory issue time ≤ t
   - GEFS init ≤ synoptic − 6 h
   - HRRR init ≤ t − 2 h
   - EAGLE-I time ≤ t − 1 h
   - nothing from HURDAT2 or `time_near` at prediction time

   Put asserts in code. Training-storm true-track columns are fine; that is Anthony's design.
2. **Few storms.** All 46 storms are used in every fold. The early-2020 storms and storms named very close to the coast behave differently; Anthony's rules for them are in `forecast_features.py` and REPORT §4. A big gain driven by one storm (Helene) must be shown with and without that storm.
3. **The versions answer different questions.** Never compare a per-county number with a storm-lead number without the notice-matched version next to it.
4. **Don't tune on the scores.** Fix settings (Monte Carlo scale 1.0, 200 tracks, seed 0, XGBoost settings from `best_xgboost.py`) before running. The only fitted extras are β and k in 2b, fitted inside LOSO.

## 7. Rough time budget (re-estimate after Phase 1 and tell Cole)

| Phase | Estimate |
|---|---|
| Phase 0 | Downloads dominate. NHC zips: minutes. GEFS: depends on whether Anthony shares `gefs_cache/`; check one file's size first. HRRR: byte-range downloads per run, about minutes per storm-lead. |
| One model run (46 folds × 200 tracks) | A few minutes on 8 cores. Time the Phase 1 check and scale from it. |
| Phases 2–5 | About 9 leads × 2 versions of builds and runs, plus 2b replay. Mostly compute, likely a few hours unattended. |

## 8. Out of scope here (parked)

- **Raw radar (NEXRAD) and GOES satellite inputs.** HRRR already assimilates both every hour. Revisit only if HRRR helps a lot and Cole asks. The data are reachable and were tested 2026-12-01: AWS `unidata-nexrad-level2`, `noaa-goes19`, `noaa-gefs-pds`; NHC `CurrentStorms.json`.
- **Filling the 8 missing early-2020 GEFS storms.** This needs NCAR RDA access.
- **Phase 2 of Cole's larger plan,** a causal question plus CATE. It comes after this work.
- **Transformers, neighbor attention, non-hurricane storms.** Decided against.
