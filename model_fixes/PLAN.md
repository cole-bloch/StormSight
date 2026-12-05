# Plan: six fixes after the short-lead study, plus an overfitting check

Written 2026-12-04 for a fresh Claude Code chat with no memory of earlier sessions. Read the whole file first, then
`short_lead/REPORT.md`, which is the study this builds on.

## 0. Who you are working for and how

Cole Bloch, STAT 4243 student. Repo `cole-bloch/StormSight` (private), local copy `/Users/cole/milestone_1_stat4243`,
Python `.venv/bin/python`. Teammates: Anthony (CNN, boundary tracker, and the project's best XGBoost) and Mark
(simulation work).

Working rules (all from Cole's direct requests):
- **You write all the code.** Present ideas as "here's the idea, its drawbacks, what works". Don't phrase them as
  instructions for Cole.
- **Keep replies short:** bullets and small tables, plain words, with a concrete county or storm example.
- **Lead with one % number.** Use the density-weighted hit rate (§2), always with the random-guess baseline next to it
  and the weighting named. Cole also likes "error removed", which needs no cutoff.
- **"Weighted" means `pop_density_per_km2`.** Never per-person, never per-county.
- **Long jobs:**
  - Give a time estimate up front.
  - Post a status update about every 5 minutes as a big heading, e.g. `# ⏱ ~25 min left — fix 2, lead 12 h`.
  - Say plainly whether a wait is a download or computation.
- **Run straight through.** Do all phases in order, report at the end of each phase, and stop only if something is
  impossible or would take far longer than §8 says.
- **Laptop:** 8 cores, 8 GB RAM, no GPU. Never run Anthony's U-Net or CNN training.
- **Don't redo Anthony's failed ideas.** These were tried and didn't help (cnn/REPORT.md §7.11):
  - XGBoost tuning, and training a yes/no classifier
  - forecast rainfall, NHC wind radii, and ensemble tracks or GEFS ensemble spread
  - blending models, county position, season or neighbours
  - extra weak or non-hurricane storms, and a CNN on gust maps
  - transformers (not used)
- **Folder rule:** all new code, results and figures go in **`model_fixes/`**. These folders are import-only:
  `short_lead/`, `cnn/`, `outage/`, `Cole_Milestone_2/`, `M3/`, `m2/` and `outage_pipeline.py`. To change one of
  their functions, copy it into `model_fixes/` or patch the module attribute at runtime (§3). Never edit the file.
- **Git:** create a local branch `model-fixes` from `short-lead`. `short_lead/` was committed and pushed as a48d972;
  its `data/` and `results/*.parquet` are gitignored but present locally. Commit or push only when Cole asks.
- **Data:** keep the 2024–2025 storms.

## 1. Where things stand (from short_lead/REPORT.md)

The model is the project's best XGBoost (`outage/best_xgboost.py`):
- trained on true tracks
- averaged over 200 simulated tracks
- inputs include GEFS gusts and outage history
- 300 trees, depth 4, learning rate 0.05
- target `log10(y + 0.001)`

It is scored leave-one-storm-out (LOSO) over 46 storms and 10,567 county-storm pairs, 1,739 of them severe.

| Version (density-weighted, random guess 8.7%) | Hit rate | Error removed |
|---|---|---|
| A, storm lead 36 h (today's report; crew staging) | 56.7% (57.2% with Anthony's track draw) | 62.7% |
| A, storm lead 3 h | 66.4% | 66.3% |
| B, per-county lead 3 h | 66.7% | 67.7% |
| **C, B + outages already observed, 3 h (best)** | **71.8%** | **70.3%** |

- **"Cheat" ceiling, given the real track with 36 h inputs:** 62.4% density-weighted.
- **Given the real weather too:** 70.6% unweighted (C at 3 h is 69.8% unweighted).
- **Version C's gain over B** is +5.1 hit and +2.6 error removed on all pairs. On counties the storm had not reached
  and that had not peaked, the gain is only +0.4 to +2.0 points of error removed.

## 2. Scoring (reuse; don't rewrite)

- **`short_lead/score.py`:** `attach(pred)` adds the density weights; `metrics(d)` returns the weighted and
  unweighted hit rate, error removed, ρ and AUC; `fmt(m)` prints them; the paired bootstrap over storms uses 1,000
  draws, seed 0.
  - A prediction frame has columns `storm_id, fips, y, pred`.
- **Always report:**
  - density-weighted hit rate (with random baseline)
  - density-weighted error removed
  - unweighted hit rate, ρ, AUC
  - paired bootstrap 95% CI of the difference vs the reference
  - number of storms improved (of 46)
- **Reference runs to compare against** are already saved in `short_lead/results/`:
  - `pred_A_L{L}.parquet` and `pred_B_L{L}.parquet` for L in 72, 48, 36, 24, 18, 12, 9, 6, 3
  - `pred_C2_L{L}.parquet` for L in 24, 12, 6, 3; its `pred` is C, its `pred_B` is B

## 3. Code that exists (reuse it)

- **`short_lead/data/`** holds the built tables and tracks for every lead, so there is no rebuild:
  - `table_L{L}.parquet` + `tracks_L{L}.npz` (version A)
  - `table_L{L}_pc.parquet` + `tracks_L{L}_pc.npz` (version B)
- **`short_lead/run_model.py`:**
  - `load(name)` returns (table, tracks)
  - `features(per_county)` gives 50 context inputs (+ `rc_notice_h` for B)
  - `run(...)` runs LOSO with `best_xgboost.fold`, about 9 s per full run
- **`short_lead/observed2.py`** is version C (~5 min per lead, mostly nested folds). It imports `fold` from
  `best_xgboost` and needs `short_lead/observed.py`'s outputs, which already exist for 24/12/6/3 h.
- **`outage/best_xgboost.py`** `fold(d, Z, tracks, held)` trains on all storms except `held` (true-track inputs
  `G_BT` renamed `G`), predicts `held` on each of its 200 tracks, and averages them. It has no sample weights.
- **To apply a fix to A, B and C without editing files,** write `model_fixes/fold.py` with a modified copy of `fold`,
  then set `run_model.fold = observed.fold = observed2.fold = my_fold` after importing them. Check this with one
  assert: with the fix turned off, results must equal the saved reference predictions exactly.

## 4. Pre-set rule for adopting a fix (fixes 1–4)

Evaluate each fix at four points:
- **A 36 h:** the crew-staging number
- **A 3 h**
- **B 3 h**
- **C 3 h:** the headline number

Adopt a fix only if it passes **all** of these at C 3 h or A 36 h:
1. The density-weighted error-removed gain has a bootstrap 95% CI lower bound > 0.
2. The density-weighted hit rate is not down by more than 1 point.
3. The gain has the same sign in 2016–2019 and in 2020–2025.
4. New-data fixes only (3 and 4): a placebo run loses the gain. The placebo shuffles the new columns among counties
   within each storm.

Write down every number whether the fix passes or not. A fix that helps only at one lead is reported as such, not
adopted everywhere. Never tune anything on these scores beyond what each fix's section allows.

## 5. Phase 0: is the model overfit? (do first, ~1–2 h)

**Cole asked: "how do I know my model isn't overfit?"** LOSO already scores every storm with a model that never saw it.
Overfitting can still sneak in three ways, and each check below targets one of them. Run them at A 36 h and C 3 h.

| Check | What it catches | How |
|---|---|---|
| **0a. Train vs held-out gap** | memorizing the training storms | In each fold, error on training storms vs the held-out storm. A gap is normal for trees; report its size. |
| **0b. Leave one season out** | sibling storms in the same year leaking information (2020 alone has 11 of the 46 storms) | Hold out all storms of a year at once (2016–2025, 10 folds). Compare with LOSO. |
| **0c. Train on the past, test on the future** | the way the model would really be used | Train on storms ≤ 2021 only, test on 2022–2025 (the Milestone 2/3 split). Compare with LOSO restricted to the same 2022–2025 storms. |
| **0d. Shuffle test for version C** | C's outage inputs leaking the answer | Shuffle `obs_own`, `obs_near` and `obs_S` among counties within each storm and rerun C 3 h. The gain over B must vanish. |
| **0e. Selection optimism** | picking the best of many tries on the same 46 storms | List every variant tried in short_lead (A, B, C1, C2, HRRR, GEFS-4, margins). Note which choices were pre-set and which were picked after seeing scores; for the latter, report how much the winner beat the runner-up. |
| **0f. New storms** | everything | Check whether EAGLE-I has released 2026 data (it probably hasn't). If not, write down the exact prospective test for the 2026/2027 seasons in REPORT.md. |

- For 0b and 0c, the 200 simulated tracks of each held-out storm are unchanged; only the training storms change.
  - Write `model_fixes/overfit.py`, with output `results/overfit.csv`.
- **Pass:** the leave-one-season-out and time-forward scores are within about 3 points of LOSO, and the shuffle test
  removes C's gain.
  - If either fails, report it plainly in the phase summary; this matters more than any fix.

## 6. The six fixes

### Fix 1. Train with population-density weights (~1 h)
- **Idea:** we score with density weights but train without them. Give each training row `sample_weight = w^p`,
  normalised to mean 1, where `w = pop_density_per_km2` (join from `data/processed/inputs/inputs_pairs.parquet`).
- **Candidates fixed in advance:** p = 0 (today), 0.5, 1.
  - Choose p by **nested LOSO:** for each held-out storm, pick p by LOSO over the other 45 storms. Use the single
    forecast track, not the 200 tracks, for speed. Score the held-out storm with the chosen p.
  - Also report each p on its own, as information only.
- **Drawback:** density is very skewed, so p = 1 can let a few city counties dominate training. That's why p = 0.5 is
  a candidate.
- **Run at:** A 36 h, A 3 h, B 3 h, C 3 h.

### Fix 2. One model for all lead times (~2 h)
- **Idea:** today each lead trains its own model on 45 storms. Instead, stack the training rows of all 9 version-A
  tables (`table_L{72..3}`). `rc_lead_h` is already an input, so the model learns how much to trust each forecast
  input at each lead. That gives about 9 times more varied rows.
- **How:**
  - In each fold, training = 45 storms × 9 leads.
  - The held-out storm is predicted at each lead with that lead's table and tracks. It must be absent from every
    lead's training rows; assert this.
  - Variant 2b: the same with the 9 version-B tables (`_pc`). For version-A rows, set `rc_notice_h` to NaN.
- **Drawback:** each pair appears 9 times with the same label, so the old 72 h rows might dilute the short-lead
  signal. Report the whole curve.
- **Also report:** whether the curve gets smoother (the A dip at 12 h: 66.1 → 63.5 → 65.2).

### Fix 3. Fill the missing GEFS gusts (~3–5 h, mostly downloads; may prove impossible)
- **Problem:** 9 of the 46 storms have **no** `ge_*` gust inputs at all in `outage/table.parquet`:
  - AL022020, AL032020, AL062020, AL082020, AL092020, AL132020, AL192020 and AL222020, because the GEFSv12
    reforecast ends in 2019 and operational GEFSv12 starts on 23 Sep 2020
  - AL032022, which should have data; find out why it's missing first (probably a download or advisory-time issue in
    Anthony's build)
- **Check the short_lead tables too;** they use the same rule.
- **Sources to try, in order; stop at the first that works:**
  1. AL032022: the operational GEFSv12 run, with Anthony's exact rule (`cnn/gefs_features.py`; copy `short_lead/gefs4.py`'s
     downloader).
  2. 2020 storms:
     - Check whether the GEFSv12 reforecast (`noaa-gefs-retrospective` on AWS) reaches 2020.
     - Otherwise, check whether the GEFS v11 operational files on `noaa-gefs-pds` (2017+) contain surface GUST.
     - Otherwise, use GFS 0.25° from an archive Herbie can reach.
- **A substitute source** (v11 or GFS) must first pass a consistency check on 2021+ storms, where both it and GEFSv12
  exist:
  - county `ge_gust_max` correlation ≥ 0.9
  - if the bias is > 10%, use a linear correction fitted on those 2021+ storms only
- **Same feature code:** `gefs_features.county_features`, the same 00 UTC rule, the same lead rule.
- **Write** patched tables to `model_fixes/data/`.
- **If no source works,** say so and skip. Missing inputs are already handled by XGBoost.
- **Checks:** the §4 rule, including the placebo. Also report scores on the 9 storms alone.

### Fix 4. Measured winds from weather stations as the storm arrives (~1–2 days; do last)
- **Idea:** version C showed that what's already happening is useful. Measured gusts at airport weather stations
  (ASOS) are the wind version of that. This is new information, not a model tweak.
- **Source:** Iowa Environmental Mesonet ASOS archive. Reachable 2026-12-04, no key.
  - Data: `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=MIA&data=gust&data=sknt&year1=…&tz=Etc/UTC&format=onlycomma&latlon=yes&missing=M`
  - Station lists: `https://mesonet.agron.iastate.edu/geojson/network/{ST}_ASOS.geojson`
  - Units are knots.
  - Be polite: one request at a time, about 1 s apart, cached in `model_fixes/data/cache/asos/`, with a generic
    User-Agent. Never put Cole's name or email in requests.
- **Download window:** stations within about 600 km of each storm's track, from landfall − 48 h to landfall + 72 h.
- **Honest replay:** only observations with `valid ≤ t_c − 1 h`, where `t_c` is the county's issue time (the same rule
  as `short_lead/observed.py`).
  - Training storms get the same replay at the same lead.
  - Assert that no observation used is later than `t_c − 1 h`.
- **Features per county at `t_c`, fixed in advance:**
  - max gust so far at stations within 50 km and within 100 km of the county centroid (NaN if none)
  - hours with gusts ≥ 34 kt in the last 12 h within 100 km
  - storm-wide wind surprise: median log ratio of observed max gust vs GEFS forecast max gust, at stations the storm
    has already passed (the same "passed" rule as C)
- **Optional:** the share of nearby stations that stopped reporting in the last 3 h. Flag it as risky: archive gaps
  aren't always real-time silence.
- **Run as:** C + winds and B + winds, at 24, 12, 6 and 3 h. The §4 rule applies, with the placebo.
- **Compare with** the real-weather ceiling (70.6% unweighted).

### Fix 5. Compare against existing methods (~4–6 h)
- **Cole's point:** nothing published does this whole pipeline (per county, every lead, live outages). That's true.
  But reviewers and the professor will still ask "better than what?". So compare on the part other methods do:
  predicting each county's outage share from the storm forecast and county data.
- **Our target is not new** (found 2026-12-04; verify each source before citing):
  - **NHC (Westin Boyd, Joshua Alland, Jamie Rhome, Wallace Hogsett, 2025):** "Developing an Artificial
    Intelligence-Based Forecast Model for Hurricane-Induced Power Outages" (nhc.noaa.gov outreach presentation; IAEM
    2025 poster).
    - Target: the % of a county's customers who lose power in the 120 h after a forecast time (EAGLE-I).
    - Inputs: official NOAA/NWS forecast products. Training: 35 landfalling hurricanes, 2020–2024. Model: neural net.
    - Reported: R² 0.739, or 0.434 with hazard inputs only; split method unknown.
    - This is the closest work to ours. Our differences: lead-time curve down to 3 h, per-county timing, live
      outages, storm-held-out scoring, 46 storms 2016–2025.
  - **Arora & Ceferino 2023**, NHESS 23:1665: random forest for the *fraction* of customers without power, at city
    level, for 3 hurricanes (PowerOutage.us), with hindcast winds.
  - **Lee et al. 2024** (ORNL), IEEE BigData: county-level maximum outages from hurricane advisories, Florida.
  - **Yang et al. 2026**, Risk Analysis (STO-CAST, arXiv 2512.06644): 4 km hourly outages, a 6 h nowcast using
    real-time observations plus a 60 h forecast, LOSO. This is the same idea as our versions A and C, on a different
    unit.
  - **Guikema et al. 2014:** random forest on public data only.
- **Use Arora & Ceferino's random forest as the main published baseline (B3)**, because it already predicts the
  customer fraction. Build it with their input list as far as our data has it: gust, precipitation, soil moisture,
  population density, tree cover. Run Guikema-style as a variant.
- **Run every baseline** through the same LOSO and scoring, with the same honest inputs, at A 36 h and A 3 h. Also run
  at B 3 h where the inputs exist.
- **Baselines:**

| Baseline | What it stands for | How |
|---|---|---|
| **B1. NHC wind probabilities** | what a utility has today with no model | Rank counties by `rc_p64`, ties broken by `rc_p50`, then `rc_p34`. For error removed, map the probability to an outage share with isotonic regression fitted on the other storms. |
| **B2. Wind fragility curve** | the classic engineering approach | Logistic curve of outage share vs forecast peak gust (`ge_gust_max`; where missing, forecast `rc_vmax_near_kt`), fitted on the other storms. |
| **B3. Published outage model, Guikema-group style** | the best-known published county/tract outage model family | Random forest with max gust, duration of strong wind, and population density (here `ge_gust_max`, `ge_h20` = hours with gusts > 20 m/s, `pop_density_per_km2`). |
| **B4. Our model without outage history and GEFS** | how much our own additions are worth | Drop the `h_*`, `h2_*` and `ge_*` columns. |

- **For B3, first verify** the paper and its exact inputs and settings with a web search. Candidates: Guikema et al.
  2014, "Predicting hurricane power outages to support storm response planning", IEEE Access; and McRoberts, Quiring
  & Guikema 2018, Risk Analysis.
  - Cite what you actually find; call it "SGHOPM-style" if our inputs differ from the paper's.
  - Use sklearn `RandomForestRegressor` with the paper's settings if it states them, else 500 trees and defaults.
    Don't tune.
- **Also list 3–5 recent (2018–2025) hurricane outage prediction papers** in REPORT.md with the scores they report.
  This is for context only: their data and targets differ, so no head-to-head claims.
- **Expected:** our model clearly beats B1 and B2 and probably B3. The interesting number is by how much.

### Fix 6. A range for each county, not just one number (~4 h)
- **Idea:** forecasters need "how sure". Give each county an 80% range at A 36 h and C 3 h.
- **Main method (new):** combine two sources of spread, all honest:
  - the spread across the 200 simulated tracks (track uncertainty)
  - model error, measured on the *other* storms' LOSO residuals in log space, `log10(y+ε) − log10(pred+ε)`
- **How:**
  - Copy `fold` to return all 200 per-track predictions.
  - For held-out storm h, interval = per-track quantiles widened by residual quantiles pooled from storms ≠ h.
    Scale the residuals by each county's track spread if that improves coverage on the other storms only.
- **Mark's simulation (M3 method):** `M3/regen_sim.py` reruns `m2/` for the 2022–2025 split at 72/48/24/12 h, on
  Milestone 2 rows.
  - Check whether it can run on the 46-storm LOSO and short leads within about 2 h of work.
  - If it can't, use it only as a comparison at 48/24/12 h on 2022–2025. M3's expectile-matched joint scored 80%
    coverage .731/.736/.768/.773 and CRPS .119/.105/.092/.091 on M2 rows, so say plainly that the rows differ.
- **Score:**
  - 80% coverage, density-weighted and unweighted, overall, for severe counties, and in 2016–2019 vs 2020–2025
  - mean width
  - CRPS (`M3/run_m3.py` `crps_quantiles`)
  - state-total coverage (`state_totals`; shares × customers)
- **Target:** coverage 77–83% overall and in each half.

## 7. Finish

1. **Combine** every adopted fix (fixes 1–4) and rerun the A curve plus C 3 h once. Report final vs short_lead
   numbers with bootstrap CIs.
2. **Write `model_fixes/REPORT.md`:**
   - one headline table (§1 numbers → new numbers)
   - the overfitting results
   - the baseline table
   - the range table
   - what helped and what didn't, in plain words
   - how to rerun
3. **Make 2–3 figures** with the dataviz skill:
   - our model vs baselines across lead times
   - interval coverage
   - LOSO vs leave-one-season-out vs time-forward
4. **Update the short-lead headline numbers** only if something was adopted.

## 8. Pitfalls and time budget

**Pitfalls:**
- With 46 storms, intervals are wide. A +1 point gain is usually noise; say so.
- Never score on, or choose with, the held-out storm. Nested LOSO for any choice.
- Placebo and leakage asserts are part of the result; keep them in the code.
- Compare versions only at their own lead and against their own reference.
- A 3 h forecast is too late to pre-stage crews, so always state the lead next to a number.

**Time budget (calibrated):** the short-lead plan was budgeted at about 10 h but actually ran in about 2.5 h
(22:15 → 00:40, including about 25 GB of downloads). Use these numbers for Cole's ETAs:

| Phase | Time |
|---|---|
| Phase 0 (overfitting) | ~20 min |
| Fix 1 | ~15 min |
| Fix 2 | ~20 min |
| Fix 3 | ~30–60 min (downloads; may end fast if no source exists) |
| Fix 5 | ~45 min |
| Fix 6 | ~45 min |
| Fix 4 | ~1–2 h (IEM downloads) |
| Finish | ~30 min |
| **Total** | **~4–6 h** |

**3 h ceilings, NOT honest.**

Already done 2026-12-04 by `model_fixes/ceiling_3h.py` (`results/ceiling_3h.csv`), density-weighted hit / error
removed:

| Version | Honest | Real track | Note |
|---|---|---|---|
| A 36 h | 56.7 / 63 | 62.4 / 66 | reproduces short_lead |
| A 3 h | 66.4 / 66 | 65.7 / 67 | the real track adds nothing at 3 h |
| B 3 h | 66.7 / 68 | 65.7 / 68 | same |
| C 3 h | 71.8 / 70 | — | beats both A and B ceilings |

- On counties the storm had not reached and that had not peaked: B 68.8 / 64.9, B real track 69.8 / 65.0, C 71.5 / 65.3.
- **Still to do:**
  - a real-weather ceiling at 3 h: B 3 h plus HRRR *analysis* gusts and rain over the storm, as in Anthony's 70.6%
    unweighted at 36 h (`cnn/REPORT.md` §7); needs HRRR analysis downloads
  - C 3 h with the real track
  - if fix 4 is built, C 3 h with the full observed wind record, including after `t_c`
- Report each next to the honest numbers, comparing weighted with weighted.

**Order:** Phase 0 → 1 → 2 → 3 → 5 → 6 → 4 → finish.

**Parked:** causal/CATE (the professor's suggestion), radar/GOES, transformers.
