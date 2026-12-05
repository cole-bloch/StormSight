# Model fixes: overfitting check, six fixes, baselines and ranges

Built 2026-12-04 from `model_fixes/PLAN.md` on branch `model-fixes`. Model: the project's best XGBoost
(`outage/best_xgboost.py`), scored leave-one-storm-out (LOSO) over 46 storms / 10,567 county-storm pairs.
**Hit rate is density-weighted** (weight = `pop_density_per_km2`); random guess = **8.7%**. "Error removed" =
density-weighted mean absolute error removed vs a naive guess. Brackets = 95% bootstrap interval over storms.

## 1. Headline

| Version | Before (short_lead) | After (adopted fixes) | Best single fix, for information |
|---|---|---|---|
| A, storm lead 36 h (crew staging) | 56.7% hit / 62.7% error removed | **unchanged** | fix 3 (fill gusts): 59.9% / 63.0% (+0.3 [−0.7, +1.2]) |
| A, storm lead 3 h | 66.4% / 66.3% | **unchanged** | fix 3: 66.6% / 67.1% |
| B, per-county lead 3 h | 66.7% / 67.7% | **unchanged** | fix 4 (station winds): 69.6% / 68.0% |
| C, B + outages already observed, 3 h | **71.8% / 70.3%** | **unchanged** | fix 3: 71.2% / 72.4% (+2.0 [−0.4, +6.3]) |

- **No fix passed the pre-set adoption rule** (PLAN section 4) at A 36 h or C 3 h, so nothing was combined and the
  short_lead numbers stand. Every number is in `results/adoption.csv` and the per-fix CSVs.
- **The model is not overfit** in any way that changes the story (section 2). The real-time setting (no later
  same-year storms in training) costs 1-2 pts, within noise.
- **It beats every existing method we could run** by a wide margin (section 4): e.g. at 36 h, 56.7% vs 44.3% for a
  wind fragility curve and 35.8% for an SGHOPM-style random forest.
- **Each county can now get an 80% range** that holds about 80% of the time (section 5), but it misses about half
  of the severe counties at 36 h.

## 2. Is the model overfit? (Phase 0)

| Check | Result (change vs LOSO, density-weighted hit) | Verdict |
|---|---|---|
| 0a train vs held-out | A 36 h: 78.9% on training storms (in-sample, real track), 62.4% held-out (real track), 56.7% honest. C 3 h: 80.6 / 73.1 / 71.8 | normal gap for boosted trees; at 36 h most of the drop is track uncertainty |
| 0b leave one season out | A 36 h −0.6; B 3 h **−7.8**; C 3 h **−5.3** | explained below, not leakage |
| 0c train <= 2021, test 2022-25 (vs LOSO on the same 12 storms) | A 36 h −3.0 (53.0 -> 50.0%); B 3 h +0.2; C 3 h −1.5 (error removed −1.6 / +0.6 / 0.0) | pass (within ~3) |
| 0d shuffle C's outage inputs within storms | C's gain over B at 3 h: +5.1 hit / +2.6 error removed -> −0.8 / −0.2 | pass: the gain vanishes, C does not leak the answer |
| 0e selection optimism | one choice made after seeing scores: version C = "outages as model inputs", reported because the simple update gave nothing. It beat the simple update by +1.7 to +3.6 pts of error removed (24-3 h); everything else (12 h margin, HRRR keep rule, GEFS) was pre-set | small |
| 0f new storms | EAGLE-I's latest release (figshare 24237376, v4, 2026-02-25) covers 2014-2025: no 2026 data yet | prospective test below |

**Why the season-out drop at 3 h is not leakage** (`results/season_diag.csv`, `results/sibling_test.csv`,
`figures/overfit_checks.png`):
- Holding out random storm groups of the same sizes as the seasons costs only −0.6 to +1.8 pts at B 3 h. The drop
  is specific to same-year storms.
- Holding out only the **later** same-year storms (the real-time setting: a forecaster has every earlier storm)
  costs A 36 h −1.1, B 3 h −1.6, C 3 h −1.8 (all intervals include 0). Holding out only the **earlier** ones costs
  about the same (+0.7 / −1.7 / +1.1). Same-year storms overlap in what they teach (same counties, grid and
  utilities' reporting), and either half is enough.
- 2020 carries most of it (11 storms; Laura, Delta and Zeta all hit Louisiana within ~9 weeks): B 3 h weighted mean
  absolute error on 2020 rises 0.047 -> 0.061 when the whole season is held out.
- Leakage-free real-time numbers: **A 36 h 55.6%, B 3 h 65.1%, C 3 h 70.1%** (vs LOSO 56.7 / 66.7 / 71.8).

**Prospective test (written before any 2026 data exists).** When EAGLE-I releases 2026 (expected early 2027):
1. freeze code and settings at this commit; 2. train on all 46 storms; 3. for every 2026 Atlantic storm that makes
US landfall and enters the storm list by the same rule (`outage_pipeline.py`), build inputs with the same rules
(`short_lead/build_lead.py`, `short_lead/observed.py`) at A 36 h and C 3 h; 4. score with `short_lead/score.py`;
5. pass if the 2026 density-weighted hit rate lies inside the 2.5-97.5% range of the LOSO per-storm bootstrap
(A 36 h: 56.7%, C 3 h: 71.8% centre). Repeat for 2027.

## 3. The fixes (pre-set rule: error-removed gain with CI > 0, hit not down > 1 pt, same sign in 2016-19 and 2020-25, placebo loses the gain for new data)

| Fix | A 36 h | A 3 h | B 3 h | C 3 h | Adopted? |
|---|---|---|---|---|---|
| 1. Train with density weights (p by nested LOSO) | −0.1 hit / −0.3 err | −1.9 / 0.0 | −2.3 / 0.0 | −0.4 / **−0.4 [−0.7, −0.1]** | no |
| 2. One model for all leads | −2.5 / −0.5 | −4.0 / −0.8 | −1.3 / −0.1 | −0.6 / +0.8 [−0.6, +2.1] | no (passes only at C 12 h) |
| 3. Fill the missing GEFS gusts | **+3.1** / +0.3 [−0.7, +1.2] | +0.2 / +0.7 | +0.2 / +1.5 [−0.3, +4.4] | −0.6 / **+2.0 [−0.4, +6.3]** | no |
| 4. Measured station winds (ASOS) | n/a | n/a | +2.9 / +0.2 | −2.0 / +0.9 [+0.2, +1.9] | no (placebo keeps the gain) |

**Fix 1, density weights** (`fix1_weights.py`, `results/fix1.csv`). Candidates p = 0, 0.5, 1 fixed beforehand; p
chosen per held-out storm by LOSO over the other 45 (single forecast track). At 36 h it chose p = 0 (no weights)
for 42 of 46 storms. Weights move which counties get flagged but never remove error; p = 1 hurts (C 3 h −3.9 hit,
−0.8 error removed). Drawback confirmed: a few dense counties dominate.

**Fix 2, one model for all leads** (`fix2_stack.py`, `results/fix2.csv`). Stacking all 9 leads' rows helps the long
leads (72 h: +3.4 hit, +0.8 [+0.0, +1.8] error removed) and slightly hurts 24-3 h; the short-lead models already
have enough rows of their own. It passes the rule at one lead only, C 12 h (+0.5 [+0.1, +1.1], 33/46 storms
better), so it is reported, not adopted. The A 12 h dip (66.1 -> 63.5 -> 65.2 at 18/12/9 h) smooths out
(63.4 / 62.1 / 62.4) only because 18 h and 9 h drop.

**Fix 3, fill the missing GEFS gusts** (`fix3_gefs.py`, `gfs_source.py`, `results/fix3*.csv`).
- Missing: the 8 storms of Jan - 22 Sep 2020 (the GEFSv12 reforecast ends in 2019, its 2020 folder holds one stray
  2010 file; operational GEFSv12 starts 23 Sep 2020) and Colin (AL032022) in the storm-lead tables only: no NHC
  advisory existed before its recorded landfall, and Anthony's rule keys the GEFS run to the advisory. Colin now
  uses the GEFS run for landfall − L (the run existed; honest).
- Sources tried in order: GEFS v11 (on AWS from mid-2018, 1 degree, 6-hourly) **failed** the consistency check
  (county gust r = 0.77 vs GEFSv12 on 6 storms of 2018-19, where both exist; the plan's 2021+ overlap does not
  exist for v11). **GFS 0.25 degree passed** (r = 0.94, bias +3%, 19 storms of 2021-25: no correction); 2020 GFS
  came from NCAR's GDEX archive (no index files: each GRIB message header is read to find the gust field).
- Result: clearly helps the 9 filled storms (error removed A 36 h +3.0 [+0.5, +5.6], B 3 h +8.5 [+1.0, +14.4],
  C 3 h **+12.0 [+1.4, +20.8]**, 8 of 9 storms better; placebo: about 0), but not significant over all 46 storms.
- The year-half rule cannot be met by construction: all filled storms are from 2020-2022, so 2016-19 changes only
  through training. **Cole's call:** filling missing data is not a model change; keeping it is defensible as data
  completeness, but it does not pass the pre-set rule, so the headline numbers are not updated.

**Fix 4, measured station winds** (`fix4_asos.py`, `results/fix4*.csv`). Reports from 1,369 airport stations via the Iowa
Environmental Mesonet (46 storms, 3.3 million reports, one polite request at a time), replayed honestly (reports
<= t_c − 1 h, asserted). Features: max wind so far within 50 / 100 km, hours >= 34 kt in the last 12 h, storm-wide
wind surprise at passed stations. Small hit-rate gains for B (+1.4 to +3.1) without error removed; for C the
error-removed gain at 3 h (+0.9 [+0.2, +1.9]) comes with −2.0 hit, and the **placebo (winds shuffled between
counties) keeps most of the gain** (+0.6), so it is not the county's own measured wind that helps. Not adopted.
Real-weather ceiling for comparison: 70.6% unweighted; C 3 h + winds is 69.9% unweighted (C alone 69.8%).

## 4. Against existing methods (fix 5)

Same storms, LOSO and honest inputs. Baselines see the single NHC forecast; our model averages 200 tracks.
`fix5_baselines.py`, `results/fix5.csv`, `figures/baselines.png`.

| Method | A 36 h hit / error removed | A 3 h | B 3 h | Our model better on (storms, A 36 h) |
|---|---|---|---|---|
| **Our model** | **56.7% / 62.7%** | **66.4 / 66.3** | **66.7 / 67.7** | |
| B1 NHC wind probabilities (rank by p64, p50, p34) | 26.6 / 10.8 | 21.4 / 11.5 | 19.7 / 6.9 | 42 of 46 |
| B2 wind fragility curve (logistic in forecast peak gust) | 44.3 / 35.4 | 53.1 / 34.3 | 52.5 / 35.3 | 43 |
| B3 SGHOPM-style random forest (gust, hours >= 20 m/s, customers; 500 trees) | 35.8 / 41.4 | 46.3 / 44.0 | 45.6 / 48.5 | 42 |
| B4 our model without outage history and GEFS | 46.2 / 58.6 | 52.4 / 59.7 | 59.1 / 63.6 | 32 |

- Our model beats each baseline at every point; every difference's 95% interval is above 0 except B4's hit rate at
  36 h (+10.5 [−1.9, +22.0]; its error-removed difference +4.2 [+1.6, +7.8] is above 0).
- Our own additions (outage history + GEFS) are worth +4 to +7 pts of error removed and +8 to +14 pts of hit rate.
- B3 is "SGHOPM-style": the Guikema et al. 2014 paper could not be opened (HTTP 403); its inputs are as described by
  Arora & Ceferino 2023 (3 s gust, strong winds, customers served). The two-stage form of McRoberts et al. 2018 is
  not used. Settings: 500 trees, sklearn defaults, not tuned.

**Recent papers, for context only** (different data, units and targets: no head-to-head claims):

| Paper | Unit, data | Protocol | Reported |
|---|---|---|---|
| Guikema et al. 2014, IEEE Access 2:1364 (SGHOPM) | census tract / grid, US hurricanes, public data only | demonstrated on Sandy | not opened (403) |
| McRoberts, Quiring & Guikema 2018, Risk Analysis 38:2722 | SGHOPM + local environment, two-stage | storm hold-out | ~17% better accuracy than SGHOPM (abstract) |
| Arora & Ceferino 2023, NHESS 23:1665 | 1,910 US cities; Harvey, Michael, Isaias | 80:20 random split | probabilistic models over-predict above customer count in 19.8% of cities, mean over-prediction ratio 5.2 |
| Yang et al. 2026, Risk Analysis 46:e70275 (arXiv 2512.06644) | 4 km grid, hourly, typhoons | leave one storm out | 6 h nowcast and 60 h forecast; numbers not in the abstract |
| Westin Boyd, Alland, Rhome & Hogsett 2025, NHC outreach presentation + IAEM poster | **county % of customers out** within 120 h of a forecast; EAGLE-I + official NWS products; 35-36 hurricanes 2020-24; neural net | not stated | R² 0.739 (poster); 0.879 for an 'all storms' model, not valid below 30% outage (slides, secondhand). Closest prior art to this project's task |

## 5. A range for each county (fix 6)

`fix6_intervals.py`, `results/fix6.csv`, `figures/intervals.png`. Two honest sources of spread: the 200 simulated
tracks and model error measured with the **true** track on the other storms (so track error is not counted twice).

| | A 36 h | C 3 h |
|---|---|---|
| Method chosen (per storm, on the other storms) | track spread + scaled model error (46 of 46) | track spread + model error (43 of 46) |
| 80% coverage, unweighted: all / 2016-19 / 2020-25 | **79.6 / 79.3 / 79.7%** | **82.4 / 83.0 / 82.1%** |
| 80% coverage, density-weighted: all / 2016-19 / 2020-25 | 83.3 / 83.8 / 83.1% | 86.7 / 89.4 / 85.8% |
| Severe counties (y > 0.2), unweighted / weighted | **64.0 / 48.9%** | 75.5 / 63.0% |
| Mean width (share of customers), unweighted | 0.29 | 0.25 |
| CRPS, unweighted (2022-25 only) | 0.068 (0.095) | 0.053 (0.067) |
| State totals inside their 80% range | 90% of 308 storm-states | 94% |
| Track spread alone covers | 31% | 10% |

- Unweighted coverage hits the 77-83% target overall and in each half at both points; density-weighted runs 3-4
  pts high (dense counties are easier).
- **Weak spot: severe counties.** At 36 h about half the severe outages land above the range. The model error is
  skewed (big outages are under-predicted), and one residual pool for all counties cannot capture that.
- Track spread alone is far too narrow (31% / 10%): most of the uncertainty is model error, not track error.
- Mark's simulation (M3) runs only on the Milestone 2 rows (leads 72/48/24/12 h, 2022-2025 split, no 3 h lead);
  adapting it to the 46-storm LOSO and short leads exceeds the plan's 2 h cap, so comparison only: M3's
  expectile-matched joint scored 80% coverage .731/.736/.768/.773 and CRPS .119/.105/.092/.091 at 72/48/24/12 h on
  M2 rows. Ours on the 2022-25 storms: 79.4% coverage, CRPS 0.095 at A 36 h; 84.5%, 0.067 at C 3 h. **Different
  rows and leads.**

## 6. What helped, what did not, in plain words

- **Helped nothing at the headline points:** training with density weights, one model for all leads, filling the
  2020 gusts (over all storms), station winds.
- **Helped somewhere, not adopted:** one model for all leads at the long leads (72 h +0.8 error removed) and at C
  12 h; filling the gusts for the 9 storms that lacked them (+3 to +12 error removed on those storms).
- **New and useful:** an honest 80% range per county (good overall coverage, weak for severe counties), a baseline
  table showing the model is far ahead of the standard methods, and evidence that LOSO is not overfit.
- **Lesson** (same as the XGBoost selection study): the model is saturated on its current information; tweaks to how
  it is trained do not move it. Gains need genuinely new information for every storm, and the two tried here
  (GEFS for 9 storms, station winds) are either too narrow or duplicate what the model already knows by 3 h.

## 7. Deviations from the plan

- 0b/0c follow-ups added: random-group control and the later/earlier sibling test (needed to read the season drop).
- Fix 3 consistency check for GEFS v11 used 2018-19 (v11 and GEFSv12 never overlap operationally); GFS used 2021-25.
- Fix 2 version C is stacked over the 4 per-county leads with the observed replay (24/12/6/3 h); its surprise input
  comes from the per-lead models.
- Fix 1 at C 3 h uses B 3 h's nested choice of p; its B inputs and nested surprise fits are recomputed with that p.
- Fix 4 downloads stations within 100 km of each storm's counties (the largest feature radius) instead of 600 km of
  the track; C + winds keeps short_lead's surprise input (from the version-B model).
- Fix 6 model error uses true-track residuals (so track error is not double counted); a residual-only
  (conformal-style) method is reported alongside.
- The whole plan took ~1.5 h of wall time (estimate was 12-16 h): downloads were faster than budgeted.

## 8. How to rerun (from the repo root, `.venv/bin/python`; needs short_lead/data and results)

```
model_fixes/check_identity.py                  # the harness reproduces short_lead exactly (A 36, B 3, C 3)
model_fixes/overfit.py ; model_fixes/season_diag.py ; model_fixes/sibling_test.py      # Phase 0
model_fixes/fix1_weights.py ; model_fixes/fix2_stack.py ; model_fixes/fix5_baselines.py ; model_fixes/fix6_intervals.py
model_fixes/fix3_gefs.py download | check | gfs_check | gfs_fill | patch | run          # fix 3 (downloads cached)
model_fixes/fix4_asos.py stations | download | features | run                          # fix 4 (IEM, polite)
model_fixes/adoption.py ; model_fixes/figures.py
```
`model_fixes/queue.sh` runs fixes 2, 5, 6, 3, 4 in order. Downloads: GEFS v11 104 MB, GFS 77 MB, ASOS 18 MB
(3.3 M reports), all cached in `model_fixes/data/cache/` (gitignored).
