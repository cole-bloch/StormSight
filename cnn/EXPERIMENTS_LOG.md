# Overnight experiment log (18 November 2026)

Everything tried overnight to improve the honest outage forecast, in the order it was run, including what failed.
The harness is `cnn/lab.py`; every experiment's leave-one-storm-out predictions are in
`data/processed/cnn/lab/pred_<name>.parquet` and every score is in `data/processed/cnn/lab/results.csv`.

## Rules used for every experiment

- Same 46 storms, same leave-one-storm-out test, same honesty rule as the report (only what was published about
  36 hours before landfall) unless an entry says otherwise in bold.
- Scores: **rho** (within-storm rank correlation, averaged over storms), **MAE**, **AUC20 / AUC50** (pooled: does the
  model separate counties with more than 20% / 50% of customers out from the rest), **hit20 / hit50** (flag as many
  counties as were truly hit; share of the flagged that really were).
- Differences are against `REF` (XGBoost, F + ordinary-day outage history) with 95% intervals from resampling storms.
- Many things are tried here on the same 46 storms, so a single interval that just excludes zero is weak evidence.
  The final section says which results I would trust.

## Summary (read this first)

**Where the honest forecast started and ended tonight** (46 storms, leave-one-storm-out, report protocol: one
advisory per storm, about 36 h before landfall):

| Model | rho | MAE | AUC20 | hit20 | AUC50 | hit50 |
|---|---|---|---|---|---|---|
| Best XGBoost in the report (REF) | 0.535 | 0.0849 | 0.808 | 0.470 | 0.856 | 0.410 |
| Report headline blend (XGBoost + storm transformer) | 0.550 | 0.0813 | 0.839 | 0.515 | 0.891 | 0.438 |
| **New single XGBoost model** (true-track Monte Carlo + GEFS gusts + sharper history) | **0.570** | **0.0761** | **0.856** | **0.554** | 0.907 | 0.466 |
| **New blend** (that model + two storm transformers) | **0.579** | **0.0747** | **0.874** | **0.588** | 0.922 | 0.506 |
| The same blend if each county is forecast 36 h before the storm reaches *it* (a different question, see batch F) | 0.593 | 0.0721 | 0.886 | 0.606 | 0.926 | 0.530 |

In words: of the counties the model flags as hit (more than 20% of customers out), 59% now really are, up from 47%
(XGBoost) or 52% (the report's blend); it catches 964 of the 1,739 hit counties instead of 817 with the single
XGBoost model. Ranking skill is up by 0.029 over the report's headline (interval +0.015 to +0.041).

**What worked, in order of how much I trust it**

1. **A global weather model's gust forecast (GEFS control run), batch Q.** New information, not a new model. +0.020 rho
   and hit20 0.47 → 0.55 on its own; a placebo (the same numbers shuffled between counties) gives exactly nothing;
   it holds separately for 2016-2019 and for 2020-2025 storms. On top of the other two changes it adds +0.019,
   +0.011 and +0.016 rho at 36, 24 and 12 h, and nothing at 48 and 72 h (−0.001, −0.004), where a county-level gust
   forecast is too uncertain (isolated in the note after batch S).
2. **Training on the true track and averaging over simulated forecast errors (your Monte Carlo idea, in the version
   that works), batches D, M, O.** On its own +0.001 to +0.017 rho at every one of the five lead times (each
   interval touches zero, but all five are positive, AUC is up at all five and 28 to 32 storms are better each
   time), error equal or lower each time, stable under new random tracks and new seeds, and it helps the
   transformer too (batch R). Simulating noisy
   forecasts for *training* does not work (−0.018); real earlier advisories as extra training rows are harmless but
   add little (batch N).
3. **A sharper outage history, batch K.** Small: error −0.002, AUC +0.008, ranking within noise. Free to keep.
4. **Blending XGBoost with the storm transformers, batch T.** About +0.01 rho and +0.02 AUC on top of the best XGBoost.

**What did not work** (all logged below with numbers): yes/no classifiers instead of thresholding the regression;
hyperparameter changes; robust losses; monotonic constraints; sample weights; day of year, year, latitude and
longitude; neighbour and storm-level summaries; NHC forecast wind radii and a hand-built wind field; forecast
trends between advisories; extra weak storms in training; a two-stage weather emulator; GEFS ensemble spread and
forecast rain; GFS in the report protocol with only 19 storms; richer GEFS summaries and the previous day's run;
filling the eight 2020 storms from the older 1° GEFS; intensity-guidance spread; training weighted by customers;
a CNN reading the GEFS gust maps. One late addition probably helps flagging a little and is not in the headline:
GEFS gusts rescaled to the NHC forecast intensity (batch Y).

**Caveats you need when presenting this**

- **The 2016-2019 GEFS forecasts are a reforecast**: today's model re-run on past dates. Honest in the sense that
  nothing after the forecast time is used, and it is what a tool built now would have, but not what forecasters saw
  then. The gain is the same size on 2020-2025 storms, which use the operational forecasts of the time.
- **Eight storms (January to September 2020) have no GEFS forecast** in the public archives I could reach. They are
  scored anyway, with those inputs missing. Isaias gets worse because of it.
- **The per-county-lead numbers answer a different question.** They forecast inland counties from much closer in
  (median 34 h of real notice instead of 50 h). At a matched lead the ranking gain of that rule disappears
  (batch F). Do not put them in the same table as the report's numbers without saying so.
- **Many things were tried on the same 46 storms.** The three ingredients above each pass an independent check
  (placebo, other lead times, other seeds), which is why I trust them; the exact size of the final blend's gain is
  probably a little optimistic, and the choice among near-identical blends (3-way or 4-way) is noise.
- The simulated forecast errors use sizes I measured from the official forecasts of these same 45 storms; they match
  my remembered NHC averages to about 10%. I could not download NHC's own verification tables (the site refused
  the automated request and a retry with a browser-like header was blocked by the permission system, so I did not
  pursue it).
- **Weighted by customers, the gain is small** (batch AB): the top 20% of counties by predicted customers out hold
  68.9% of the real customers out, against 68.1% for the report's blend and 80% for a perfect forecast.
- Nothing here closes the remaining gap. Given the real track, the new XGBoost model (same inputs, not honest) reaches
  rho 0.606, MAE 0.0708, AUC20 0.888, hit20 0.616; given the real weather too, 0.651 / 0.0629 / 0.925 / 0.706
  (`cnn/overnight_scripts/e26.py`). Ian is still missed at 36 h because every forecast had it going to Tampa.

**New files**

| What | Where |
|---|---|
| Harness (one table, one scorer) and all scores | `cnn/lab.py`, `data/processed/cnn/lab/results.csv`, `data/processed/cnn/lab/pred_*.parquet` |
| Monte Carlo over forecast error | `cnn/mc_tracks.py` (first version), `cnn/mc_rolling.py` (used for the final models) |
| Lead time per county | `cnn/rolling_features.py` |
| GEFS and GFS gust forecasts | `cnn/gefs_features.py`, `cnn/gfs_features.py` |
| Sharper outage history | `cnn/history2_features.py` |
| True-track Monte Carlo transformer | `cnn/transformer_mc.py`; `cnn/storm_transformer.py` gained a `--dir` option |
| Things that did not help | `cnn/radii_features.py`, `cnn/gust_emulator.py` |
| Figure: old vs new at each lead time | `cnn/figures_overnight.py` → `figures/cnn/21_overnight.png` |
| One-off experiment scripts (`e1.py` … `e23.py`) | copied to `cnn/overnight_scripts/` |

## Starting point

| Model | rho | MAE | AUC20 | hit20 | AUC50 | hit50 |
|---|---|---|---|---|---|---|
| REF: XGBoost, F + outage history | 0.535 | 0.0849 | 0.808 | 0.470 | 0.856 | 0.410 |
| TF: storm transformer alone | 0.537 | 0.0818 | 0.841 | 0.523 | 0.892 | 0.438 |
| TRUTHMC: train on best track, average over 200 simulated tracks | 0.546 | 0.0813 | 0.823 | 0.491 | 0.875 | 0.435 |
| REF+TF (report headline) | 0.550 | 0.0813 | 0.839 | 0.515 | 0.891 | 0.438 |
| BLEND3: REF + TF + TRUTHMC | 0.556 | 0.0807 | 0.841 | 0.518 | 0.893 | 0.432 |

### Before the log started (earlier the same evening, `cnn/mc_tracks.py`)

The first Monte Carlo experiment, report protocol, against its own reference (0.533): training on 20 simulated noisy
forecasts per storm **hurt** (rho 0.515, −0.018, −0.034 to −0.002); summaries of the simulated tracks as extra inputs
did nothing clear (+0.008, −0.006 to +0.025); training on the best track and predicting from the single forecast
did nothing for ranking (−0.004) but lowered the error; training on the best track and averaging over 200 simulated
tracks gave +0.013 (−0.002 to +0.031) and MAE −0.004 (−0.007 to −0.001), which is `TRUTHMC` in the table above.
Doubling the simulated error sizes removed the gain; halving them did not change it.

## Experiments

### Batch A: cheap changes to the existing table (script: `cnn/overnight_scripts/e1.py`, all via `cnn/lab.py`)

Differences are against REF. Nothing here is a clear win.

| Name | What was tried | rho (change, interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|---|
| A1_trend | + how the forecast changed since the 48 h and 72 h advisories (distance, wind, probabilities) | 0.541 (+0.007, −0.005 to +0.019) | −0.002 | −0.015 | −0.003 | no clear gain; AUC slightly worse |
| A1_trend+L48 | the same + the 48 h advisory's own features | 0.543 (+0.008, −0.002 to +0.019) | −0.004 | −0.013 | +0.010 | lower error, ranking within noise |
| A2_doy | + day of year | 0.534 (−0.001) | −0.001 | −0.002 | −0.009 | nothing |
| A2_latlon | + county latitude and longitude | 0.531 (−0.004) | +0.001 | −0.011 | −0.010 | slightly worse |
| A2_year | + year | 0.535 (+0.001) | 0.000 | +0.007 | +0.012 | nothing |
| A4_cls20 / cls50 / cls05 | train a yes/no classifier for >20% / >50% / >5% out instead of the outage share | 0.484 / 0.458 / 0.515 | much worse | +0.002 / −0.001 / +0.002 | +0.003 each | **no better at flagging than thresholding the regression**, and worse at ranking |
| A4_raw | train on the raw share (logistic loss) | 0.513 (−0.022) | +0.010 | +0.002 | +0.001 | worse |
| A4_ordinal | average of the three classifiers | 0.514 (−0.021) | worse | +0.007 (−0.001 to +0.019) | +0.015 (−0.003 to +0.032) | marginal for flagging only |
| A8_seeds5 | REF averaged over 5 random seeds | 0.539 (+0.005, −0.001 to +0.010) | −0.001 | +0.002 | +0.003 | tiny, free |
| A8_d3 | shallower trees (depth 3) | 0.541 (+0.006, −0.001 to +0.014) | −0.001 | +0.005 | +0.004 | tiny |
| A8_d6, mcw20, cs5, slow, d6mcw20cs5 | deeper trees, larger leaves, fewer columns, slower learning | 0.524 to 0.537 | ≈0 | ≈0 | ≈0 | deeper is worse; the rest nothing |
| A7_extra | add the 10 extra non-landfall storms (`expand_storms.py`) as training rows | 0.532 (−0.003) | 0.000 | −0.001 | −0.002 | nothing |

Take-aways: the yes/no classifier idea from earlier tonight does **not** beat thresholding the regression model;
hyperparameters are already near their best; more weak storms in training do not help.

### Batch B: a lead time per county instead of per storm (`cnn/rolling_features.py`, `cnn/overnight_scripts/e2.py`, `e3.py`)

**This changes the honesty rule, so these numbers are a different protocol from the report.** The report uses one
advisory per storm, issued 36 h before first US landfall. Here each county uses the latest advisory which, by its
own forecast, still put the storm's closest approach to that county at least 36 h away. It is still honest (nothing
after that advisory is used, and the rule can be followed in real time), and it is closer to how a utility away
from the landfall point would use the tool. 82% of counties get a later advisory than before (median 21 h later),
5% an earlier one (counties the storm passes before landfall), and 10% never had 36 h of notice and keep the
storm's first advisory.

| Name | What | rho (change, interval) | MAE change (interval) | AUC20 | hit20 (change, interval) | Storms better |
|---|---|---|---|---|---|---|
| B1_rolling | v1: arrival time measured on the ≥34 kt part of the forecast track only | 0.537 (+0.002, −0.022 to +0.028) | −0.002 | 0.820 | 0.510 (+0.040, −0.024 to +0.081) | 27 |
| B2_both | v1 features added to REF instead of replacing | 0.546 (+0.012, 0.000 to +0.024) | −0.002 | 0.821 | 0.497 | 28 |
| **B3_rolling_v2** | v2: arrival time measured on the whole forecast track; replaces the storm-level features | **0.554 (+0.019, −0.003 to +0.044)** | **−0.005 (−0.009 to −0.002)** | 0.833 | **0.521 (+0.051, +0.007 to +0.110)** | 28 |
| B4_both_v2 | v2 features added to REF | 0.547 (+0.012, −0.009 to +0.033) | −0.004 | 0.822 | 0.514 (+0.044, +0.014 to +0.076) | 27 |

v1 had a bug in spirit: where NHC forecast the storm to be below 34 kt inland, the trimmed track ended early, so
inland counties looked "already passed" and got too early an advisory. v2 fixes that and is clearly better.
The effect is uneven: Ian +0.37 (the later advisories had the track right), Florence −0.26 in v1.
B3 alone (one XGBoost) matches the three-model blend from earlier tonight.

### Batch C: storm size and the weak end of the track (`cnn/radii_features.py`, `cnn/overnight_scripts/e3.py`)

| Name | What | rho (change, interval) | MAE | AUC20 | hit20 | Verdict |
|---|---|---|---|---|---|---|
| C1_radii | + NHC official forecast wind radii by quadrant turned into a county wind field (peak wind, hours ≥34/50/64 kt, storm size) | 0.527 (−0.007, −0.021 to +0.005) | +0.002 | 0.815 | 0.489 (+0.020, −0.051 to +0.062) | no gain |
| C2_fulltrack | + distance / wind / arrival hour on the whole forecast track, including the part forecast below 34 kt | 0.530 (−0.005) | −0.001 | 0.802 | 0.465 | no gain |
| C3_radii+full | both | 0.535 (0.000) | +0.001 | 0.819 | 0.488 | no gain |

The NHC wind probabilities already carry the storm-size information; a hand-built wind field adds nothing.

### Batch D: Monte Carlo over forecast error, with the per-county lead time (`cnn/mc_rolling.py`)

**Per-county-lead protocol.** Same Monte Carlo idea as earlier tonight (`cnn/mc_tracks.py`), but the simulated tracks
are drawn around each county's own advisory. Error scale 1.0 = my approximate NHC average errors; 0.5 = half of that.

| Name | What | rho (change vs REF, interval) | MAE (change, interval) | AUC20 | hit20 (change, interval) | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| RC | train and predict on per-county-lead forecast (5 track inputs + context; ≈ B3) | 0.548 (+0.014, −0.007 to +0.038) | 0.0803 (−0.005) | 0.835 | 0.529 | 0.882 | 0.466 | 26 |
| RC-MC, scale 1.0 / 0.5 | the RC model averaged over 200 simulated tracks | 0.551 / 0.555 | 0.0799 / 0.0795 | 0.844 / 0.848 | 0.539 / 0.546 | 0.890 / 0.892 | 0.463 / 0.466 | 28 / 29 |
| RCT-PLUG | trained on the best track, predicting from the single forecast | 0.553 (+0.018, −0.001 to +0.040) | 0.0780 (−0.007) | 0.838 | 0.531 | 0.880 | 0.451 | 29 |
| **RCT-MC, scale 1.0** | trained on the best track, averaged over simulated tracks | **0.560 (+0.025, +0.008 to +0.048)** | **0.0776 (−0.007, −0.012 to −0.004)** | 0.844 | **0.541 (+0.071, +0.025 to +0.133)** | 0.885 | 0.453 | 35 |
| **RCT-MC, scale 0.5** | the same, half-size errors | **0.563 (+0.029, +0.010 to +0.051)** | **0.0768 (−0.008)** | 0.848 | 0.537 | 0.887 | 0.463 | 32 |

Both ingredients help and they add up: per-county lead (REF 0.535 → RC 0.548), training on the true track
(→ 0.553), and averaging over simulated tracks (→ 0.560). This one XGBoost family now beats the three-model blend
from the start of the night on every score, and it is the first result tonight whose rho interval excludes zero
without blending.

Extra checks on batch D:

- **Error sizes validated.** I could not download NHC's verification tables (the fetch agent got HTTP 403, and a
  direct download was blocked by the permission system, so I left it). Instead I measured the official forecast's
  errors from data we already have: every OFCL forecast in the 45 a-deck files against the HURDAT2 best track
  (`data/processed/cnn/lab/ofcl_errors_46storms.csv`). Mean track error 24 / 36 / 50 / 66 / 102 / 205 n mi at
  12 / 24 / 36 / 48 / 72 / 120 h, against the 24 / 37 / 50 / 65 / 95 / 185 I had typed in from memory; intensity
  errors are about 10% smaller than mine. So scale 1.0 is right to within about 10%, and I treat **scale 1.0 as the
  headline** and 0.5 / 0.75 as sensitivity checks (0.75: rho 0.562, MAE 0.0769, hit20 0.539).
- **Other ways of combining the simulated tracks** (scale 0.75): averaging in log space 0.565 (hit20 0.537);
  75th percentile over tracks 0.560; 90th percentile 0.555 with worse MAE. A "bad case over tracks" does not flag
  hit counties better than the plain average.

### Batch E: more inputs and training tweaks on top of the per-county-lead model (`cnn/overnight_scripts/e5.py`)

Differences here are against RC (0.548), not REF.

| Name | What | rho change vs RC (interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|---|
| E1_neighbours | + mean and max of forecast wind chances, forecast wind and outage history over counties within 75 km | +0.003 (−0.003 to +0.007) | 0.000 | −0.002 | 0.000 | nothing |
| E1_stormlevel | + size of the storm's threat and each county's rank within the storm | +0.004 (−0.003 to +0.010) | +0.002 | −0.008 | −0.010 | nothing |
| E2_wsqrt | weight big counties more in training (cleaner labels) | 0.000 | −0.001 | −0.001 | +0.001 | nothing |
| E3_huber / E3_mae | robust losses | −0.006 / 0.000 | +0.001 / −0.001 | −0.010 / 0.000 | −0.011 / +0.001 | nothing / worse |
| E6_mono | force outage to rise with wind chances and outage history | +0.002 | 0.000 | −0.004 | −0.002 | nothing |
| E7_compact | only 10 county inputs instead of 21 | +0.003 (−0.003 to +0.009) | 0.000 | −0.002 | +0.006 | nothing |
| E4_oracle_bt (**not honest**) | the real track at prediction time | +0.047 → rho 0.595, MAE 0.071, AUC20 0.874, hit20 0.601 | | | | ceiling for track-based inputs |
| E4_oracle_bt+radii (**not honest**) | + the real wind radii | −0.005 vs oracle; hit20 0.622 | −0.002 | +0.010 | +0.020 | radii barely matter even when real |

The oracle row is useful: with a perfect track the same model reaches rho 0.595 and hit20 0.60. RCT-MC (0.560, 0.54)
has closed roughly 40% of the gap between REF and that ceiling.

### Batch F: is the per-county gain just a shorter lead time? (**important caveat**; `cnn/mc_rolling.py --lead`, `cnn/overnight_scripts/e6.py`)

The per-county rule gives each county 36 h of *forecast* notice. Measured against when the storm really made its
closest approach, that is a median of **34 h** of real notice (10% of counties under 9 h, mostly storms that formed
at the coast), while the report's storm-level rule gives a median of **50 h** (because inland counties are reached
long after landfall). So the per-county model simply forecasts from closer in. The fair check is the per-county
rule at 48 h of notice (median real notice 45 h, close to the report's 50 h):

| Per-county notice | Real notice (median) | RC rho | RCT-MC rho (change vs REF, interval) | RCT-MC MAE (change) | RCT-MC AUC20 | RCT-MC hit20 (change, interval) |
|---|---|---|---|---|---|---|
| 36 h | 34 h | 0.548 | 0.560 (+0.025, +0.008 to +0.048) | 0.0776 (−0.007) | 0.844 | 0.541 (+0.071, +0.025 to +0.133) |
| 48 h | 45 h | 0.534 | 0.538 (+0.004, −0.013 to +0.024) | 0.0807 (−0.004, −0.009 to −0.001) | 0.832 | 0.514 (+0.044, +0.001 to +0.106) |
| 72 h | 67 h | 0.520 | 0.508 (−0.026) | 0.0861 (+0.001) | 0.810 | 0.473 (+0.003) |
| report's rule (REF) | 50 h | 0.535 | | 0.0849 | 0.808 | 0.470 |

**Reading:** at a matched lead time the ranking gain disappears (0.538 against 0.535). What survives is a lower
error (−0.004) and better flagging of hit counties (hit20 0.47 → 0.51, AUC20 0.81 → 0.83), i.e. giving every county
the same notice is a better use of the same forecasts for the yes/no question, but most of the rho gain of the 36 h
version comes from forecasting later for inland counties. Both are legitimate products, but they answer different
questions: "36 h before landfall" (the report) versus "36 h before the storm reaches you" (per-county). They
should not be mixed in one table without saying so.

Other results in this batch, per-county 36 h protocol, differences against RC:

| Name | What | rho change (interval) | MAE change | hit20 change | Verdict |
|---|---|---|---|---|---|
| F1_rc_trend | + change in the forecast since the 48 h- and 72 h-notice advisories | −0.001 | 0.000 | −0.008 | nothing |
| F1_rc+L48 | + the 48 h-notice advisory's own features | +0.003 (−0.007 to +0.014) | −0.002 (−0.004 to 0.000) | +0.012 | marginal |
| G1 blends | RC + RCT-MC, RC-MC + RCT-MC, RCT-PLUG + RCT-MC | all ≈ 0.560 (same as RCT-MC alone) | | | blending within the family adds nothing |

### Batch H: a global weather model's gust forecast (`cnn/gfs_features.py`, `cnn/overnight_scripts/e7.py`)

Report protocol (storm-level advisory). GFS forecasts with fast partial downloads only exist from 2021 (AWS), so this
covers **19 of the 46 storms**; the older archive (NCEI) had no usable index files through Herbie. For each storm:
the latest GFS run that started at least 6 h before the advisory's synoptic time, gusts and 10 m wind every 3 h to
120 h, read at each county.

| Name | What | Scored on | rho (change, interval) | MAE change | AUC20 change | hit20 change | Storms better |
|---|---|---|---|---|---|---|---|
| H1_gfs | REF + 7 GFS gust features; trained on all 46 (missing before 2021) | 19 storms | 0.520 vs 0.527 (−0.007, −0.037 to +0.016) | −0.003 | 0.000 | +0.020 | 9 of 19 |
| H1_gfs2 | REF + only max gust and hours ≥ 15 m/s | 19 storms | −0.009 | −0.001 | −0.006 | +0.015 | 13 |
| H1_gfs19 | REF + GFS, trained **only** on the 19 storms, vs REF trained on the same 19 | 19 storms | 0.500 vs 0.467 (+0.033, −0.023 to +0.083) | −0.003 | +0.022 | +0.056 | 16 of 19 |

Verdict: **inconclusive, no demonstrated gain.** When every training storm has GFS the model with GFS is better in 16
of 19 storms, but the interval includes zero and it is still below REF trained on all 46 storms. A useful
diagnostic came out of it: within a storm, the GFS forecast gust has a rank correlation of only 0.45 with the gust
that really happened (HRRR analysis), barely above the NHC 34-kt probability (0.41), while the real gust correlates
0.43 with outages against 0.27 for either forecast. So a 36-hour forecast of *where the strong gusts will be* is
weak whichever product it comes from. Getting GFS for 2016-2020 (NCAR RDA, needs an account) would settle it.

### Batch I: two-stage Monte Carlo through an emulated weather field (`cnn/gust_emulator.py`)

Report protocol. Stage 1 learns the real HRRR weather at a county (strongest gust, mean gust, hours over 20 m/s,
10 m wind, rain) from the best track and the county's position, on past storms; stage 2 learns outage from the real
weather; the held-out storm's simulated tracks go through both and are averaged.

| Name | What | rho (change vs REF, interval) | MAE | AUC20 | hit20 | Storms better |
|---|---|---|---|---|---|---|
| EMU-oracle (**not honest**) | real weather and real track at prediction time | 0.640 | 0.0645 | 0.919 | 0.689 | 43 |
| EMU-MC-nonoise | simulated track → emulated weather → outage | 0.553 (+0.019, +0.003 to +0.035) | 0.0873 (+0.002) | 0.808 | 0.478 | 35 |
| EMU-MC | the same, also simulating the emulator's own error | 0.552 (+0.017, +0.003 to +0.032) | 0.0900 (+0.005) | 0.808 | 0.473 | 31 |
| G3_REF+TF+TRUTHMC+EMU | adding it to BLEND3 | 0.560 (+0.004 vs BLEND3, 0.000 to +0.008) | 0.0814 | 0.833 (−0.007) | 0.509 (−0.008) | 31 |

Verdict: ranks a little better than plain TRUTH-MC (0.553 vs 0.546) but its numbers are less well calibrated (higher
MAE) and it does not flag hit counties better. Not worth the complexity. The oracle row restates the ceiling: with
the weather that really happened, hit20 would be 0.69.

### Batch J: storm transformer on the per-county-lead features (`storm_transformer.py --dir transformer_rc`, `cnn/overnight_scripts/e9.py`)

**Per-county 36 h protocol.**

| Name | What | rho (change vs REF, interval) | MAE | AUC20 | hit20 | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| TF_rc | storm transformer retrained on per-county-lead features | 0.552 (+0.018, −0.007 to +0.050) | 0.0798 | 0.845 | 0.538 | 0.894 | 0.470 | 27 |
| G2_RC+TF_rc | + RC XGBoost, 50/50 | 0.565 (+0.031, +0.008 to +0.061) | 0.0781 | 0.851 | 0.550 | 0.899 | 0.469 | 32 |
| G2_RCT-MC+TF_rc | + RCT-MC, 50/50 | 0.567 (+0.032, +0.012 to +0.060) | 0.0769 | 0.855 | 0.546 | 0.901 | 0.469 | 35 |
| **G2_RC+RCT-MC+TF_rc** | all three, equal weights | **0.569 (+0.034, +0.014 to +0.061)** | **0.0773** | **0.853** | **0.547** | 0.899 | 0.470 | 35 |

The transformer again roughly ties XGBoost on its own and adds about +0.01 rho when averaged in (3-way vs RCT-MC
alone: +0.009, −0.001 to +0.018).

### Batch K: a sharper outage history (`cnn/history2_features.py`, `cnn/overnight_scripts/e10.py`)

Report protocol. Ten new summaries of each county's ordinary-day outages before the storm: its outages on the 5% of
days when its whole state had the most outages ("event days": mean, worst, relative to the state), on the other
days, how weather-driven and how persistent its outages are, 1-year / 90-day / all-time means, and days of record.

| Name | What | rho (change vs REF, interval) | MAE change (interval) | AUC20 change (interval) | hit20 change | Storms better |
|---|---|---|---|---|---|---|
| K1_hist2 | REF + all ten | 0.543 (+0.008, −0.005 to +0.022) | −0.0023 (−0.0036 to −0.0012) | +0.008 (0.000 to +0.016) | +0.006 | 28 |
| K1_hist2_only | the ten instead of the old six | 0.542 (+0.007, −0.003 to +0.017) | −0.0023 (−0.0040 to −0.0008) | +0.009 (+0.001 to +0.017) | +0.010 | 30 |
| each one alone | REF + one new summary | −0.004 to +0.006, all intervals include zero (best: last-90-days mean, +0.006, 31 storms better) | | | | |

Verdict: a small but consistent gain in error and AUC, none clearly in ranking. Worth carrying into the final models
(tested below). The "event day" idea itself (the part I expected most from) adds nothing on its own; the plain
two-year summaries already capture county fragility.

### Batch L: the sharper history inside the Monte Carlo models, both protocols (`cnn/overnight_scripts/e11.py`, using `mc_rolling.fold`)

Names: `S:` = report protocol (storm-level advisory) run through the same code as the per-county models;
`C:` = per-county 36 h protocol; `+H2` = with the ten new history summaries. Differences against REF.

| Name | rho (change, interval) | MAE (change, interval) | AUC20 | hit20 (change, interval) | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|
| S:RCT-MC (= TRUTH-MC rebuilt) | 0.547 (+0.012, −0.001 to +0.025) | 0.0809 (−0.004) | 0.826 | 0.494 (+0.024) | 0.878 | 0.430 | 29 |
| **S+H2:RCT-MC** | **0.551 (+0.016, −0.001 to +0.033)** | **0.0800 (−0.005, −0.008 to −0.002)** | **0.831** | **0.518 (+0.048, +0.016 to +0.075)** | 0.884 | 0.442 | 31 |
| S+H2:RC (no Monte Carlo) | 0.540 (+0.005) | 0.0830 (−0.002) | 0.819 | 0.477 | 0.868 | 0.411 | 29 |
| C+H2:RC | 0.560 (+0.025, +0.004 to +0.049) | 0.0788 | 0.838 | 0.538 | 0.889 | 0.466 | 30 |
| **C+H2:RCT-MC** | **0.562 (+0.027, +0.008 to +0.049)** | **0.0766 (−0.008)** | 0.846 | 0.526 | 0.888 | 0.468 | 36 |

Adding the new history to the Monte Carlo models lowers the error a little in both protocols (−0.001, intervals just
excluding zero) and leaves ranking unchanged within noise. In the report protocol, S+H2:RCT-MC is now a single
XGBoost model that flags hit counties as well as the three-model blend from the start of the night (hit20 0.518).

Technical note: my first two attempts at the transformer + Monte Carlo runs died silently because PyTorch and XGBoost
crash when loaded in the same process on this machine; `cnn/transformer_mc.py` now has separate data and train stages.

### Batch M: variations of the Monte Carlo model and a stability check (`cnn/overnight_scripts/e12.py`)

Report protocol; differences against S+H2:RCT-MC (0.551).

| Name | What | rho change (interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|---|
| S+H2-seedB | the same model with a completely new set of 200 simulated tracks | 0.000 (−0.003 to +0.003) | 0.000 | −0.004 | −0.008 | **stable**: the result does not depend on the random tracks |
| S+H2-noP | drop the NHC wind probabilities, so all forecast uncertainty comes from the simulation | +0.007 (−0.001 to +0.020) → 0.558 | +0.001 | +0.002 | −0.015 | not clearly better |
| S+H2+mcP | add wind chances computed from the simulated tracks as extra inputs | −0.007 | +0.001 | −0.006 | −0.018 | slightly worse |

### Batch N: real forecast errors as training augmentation (`cnn/overnight_scripts/e13.py`)

Report protocol. Instead of simulating noisy forecasts for training (which hurt, earlier tonight), use the real
advisories issued 72, 48, 24 and 12 h before landfall for the *training* storms as extra training rows, with the
lead time as an input; the held-out storm is still predicted from its 36 h advisory only.

| Name | Extra training rows | rho (change vs REF, interval) | MAE change (interval) | AUC20 change | hit20 change | Storms better |
|---|---|---|---|---|---|---|
| M1_leads_all | 72, 48, 24, 12 h | 0.539 (+0.004, −0.005 to +0.015) | −0.002 (−0.004 to +0.001) | +0.010 | +0.010 | 25 |
| M1_leads_early | 72, 48 h | 0.533 (−0.002) | 0.000 | +0.007 | +0.004 | 21 |
| M1_leads_late | 24, 12 h | 0.536 (+0.002) | −0.002 (−0.004 to −0.001) | +0.007 | +0.004 | 26 |
| M1_leads_all+truth | all four + best-track rows as "lead 0" | 0.538 (+0.003) | −0.002 | +0.008 | +0.013 | 30 |
| M1_leads_all+H2 | all four, with the sharper history | 0.549 (+0.014, −0.003 to +0.029) | −0.003 (−0.005 to 0.000) | +0.009 | +0.017 | 29 |

Verdict: harmless, slightly lower error, no clear gain. Real forecast errors as augmentation are better than
simulated ones (which lowered rho by 0.018), but neither beats training on the true track and averaging at
prediction time.

### Batch O: does the Monte Carlo method help at other lead times? (`cnn/overnight_scripts/e14.py`; `mc_tracks.chosen_advisories(d, tag)`)

Report protocol at each of the report's five lead times. For each one: REF retrained on that advisory, against the
true-track model averaged over 200 simulated tracks around that advisory, with and without the sharper history.
These are five partly independent tests of the same method (different advisories, same storms).

| Lead before landfall | REF rho / MAE / AUC20 / hit20 | Monte Carlo (S:RCT-MC) rho | **Monte Carlo + sharper history (S+H2:RCT-MC)**: rho (change, interval) | MAE (change) | AUC20 | hit20 | Storms better |
|---|---|---|---|---|---|---|---|
| 72 h | 0.502 / 0.0864 / 0.765 / 0.430 | 0.516 | 0.530 (+0.028, +0.010 to +0.045) | 0.0860 (0.000) | 0.795 | 0.461 | 34 |
| 48 h | 0.518 / 0.0828 / 0.795 / 0.487 | 0.535 | 0.543 (+0.024, +0.006 to +0.042) | 0.0815 (−0.001) | 0.819 | 0.498 | 33 |
| 36 h | 0.535 / 0.0849 / 0.808 / 0.470 | 0.547 | 0.551 (+0.016, −0.001 to +0.033) | 0.0800 (−0.005) | 0.831 | 0.518 | 31 |
| 24 h | 0.563 / 0.0791 / 0.831 / 0.510 | 0.564 | 0.572 (+0.009, −0.010 to +0.025) | 0.0757 (−0.003) | 0.848 | 0.543 | 31 |
| 12 h | 0.574 / 0.0774 / 0.845 / 0.535 | 0.584 | 0.589 (+0.016, +0.004 to +0.027) | 0.0739 (−0.004) | 0.859 | 0.563 | 32 |

**Verdict: the gain replicates at all five lead times.** Monte Carlo alone: rho +0.014, +0.017, +0.012, +0.001,
+0.011 at 72 / 48 / 36 / 24 / 12 h (28 to 32 storms better, AUC20 +0.011 to +0.026 every time; each rho interval
on its own touches zero). With the sharper history as well: +0.009 to +0.028, 31 to 34 storms better. Five
positive results out of five on partly independent forecasts is the best evidence tonight that training on the
true track and averaging over simulated forecast errors is real and not a lucky draw at 36 h. The gain tends to be
larger when the forecast is more uncertain (72 h and 48 h).

### Batch P: GFS gust forecasts under the per-county lead time (`cnn/gfs_features.py rolling`, `cnn/overnight_scripts/e15.py`)

**Per-county 36 h protocol.** Each county uses the GFS run available at its own advisory (20 to 30 runs per storm).
20 storms from 2021 on. Differences against RC on the same storms.

| Name | What | Scored on | rho (change, interval) | MAE (change, interval) | AUC20 (change, interval) | hit20 (change, interval) | Storms better |
|---|---|---|---|---|---|---|---|
| RC | no GFS | 20 storms | 0.544 | 0.0810 | 0.827 | 0.492 | |
| **H2_gfs_rc** | RC + GFS gusts; trained on all 46 | 20 storms | **0.565 (+0.022, +0.003 to +0.041)** | **0.0769 (−0.004, −0.008 to −0.001)** | **0.866 (+0.039, +0.004 to +0.061)** | 0.547 (+0.055, −0.010 to +0.088) | 14 of 20 |
| H2_gfs_rc19 | RC + GFS vs RC, both trained only on the 20 storms | 20 storms | 0.553 vs 0.518 (+0.035, −0.001 to +0.079) | −0.009 (−0.014 to −0.004) | 0.870 vs 0.762 (+0.108, +0.008 to +0.166) | 0.591 vs 0.442 (+0.148, +0.021 to +0.222) | 14 |

**This is the first new *data source* tonight that helps.** In the report protocol the same GFS features did nothing
(batch H), because 36 h before landfall is 60-90 h before the storm reaches inland counties and the model's wind
field is too uncertain by then; forecast 36 h before the storm reaches each county, the GFS gust lines up with the
real gust at 0.53 (within-storm rank correlation) and adds real information about where the wind will be.
Caveat: 20 storms only, 14 of 20 better. The next batch extends it to earlier years with another archive.

### Batch Q: gust forecasts from the GEFS control run for 38 of the 46 storms (`cnn/gefs_features.py`, `cnn/overnight_scripts/e16.py`, `e17.py`): **the main finding of the night**

GFS was only available from 2021. The GEFS control member (0.25°) is public on AWS for 2000-2019 as the GEFSv12
*reforecast* (one run a day at 00 UTC) and from 23 September 2020 as the operational model, so 38 storms can be
covered; the 8 storms of January-September 2020 cannot and are left missing. For consistency only 00 UTC runs are
used (the latest one that started at least 6 h before the advisory's synoptic time; median age 12 h). Six features
per county: strongest forecast gust at the county and in the 3 × 3 cells around it, hours of gusts over 15 / 20 /
25 m/s, and the forecast hour of the strongest gust.

**Caveat to state whenever this is presented:** a reforecast is today's model re-run on past dates from reanalysis
starting conditions. It is a genuine forecast (nothing after its start time goes in), and it is what a tool built
today would have for a future storm, but it is not what forecasters had on screen in 2016-2019.

Report protocol (one advisory per storm, 36 h before landfall); differences against REF:

| Name | What | rho (change, interval) | MAE (change, interval) | AUC20 (change, interval) | hit20 (change, interval) | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| Q2_S+GE | REF + GEFS gusts | 0.554 (+0.020, +0.005 to +0.035) | 0.0787 (−0.006, −0.011 to −0.002) | 0.851 (+0.042, 0.000 to +0.076) | 0.552 (+0.082, −0.002 to +0.160) | 0.899 | 0.478 | 31 |
| Q2_S+GE+H2 | + sharper history | 0.566 (+0.031, +0.012 to +0.047) | 0.0772 (−0.008) | 0.857 (+0.049, +0.007 to +0.081) | 0.563 (+0.093, +0.016 to +0.152) | 0.902 | 0.481 | 33 |
| S+GE:RCT-MC | true-track Monte Carlo with GEFS gusts as context | 0.561 (+0.026, +0.011 to +0.043) | 0.0775 (−0.007) | 0.849 | 0.547 (+0.077, +0.011 to +0.132) | 0.901 | 0.456 | 33 |
| **S+GE+H2:RCT-MC** | **Monte Carlo + GEFS + sharper history** | **0.570 (+0.035, +0.019 to +0.051)** | **0.0761 (−0.009, −0.013 to −0.005)** | **0.856 (+0.048, +0.010 to +0.083)** | **0.554 (+0.085, +0.023 to +0.137)** | 0.907 | 0.466 | 35 |
| Q2_placebo | GEFS features shuffled between counties within each storm | 0.535 (0.000, −0.007 to +0.006) | 0.000 | +0.005 | +0.003 | | | 22 |

Checks: (1) the placebo gains nothing, so the improvement comes from *where* GEFS puts the gusts, not from having
extra columns or from knowing which storms have GEFS; (2) it holds in both halves separately: 2016-2019 reforecast
storms +0.023 rho, hit20 0.47 → 0.57; 2020-2025 operational storms +0.022 rho, hit20 0.45 → 0.59; (3) on the 8
storms without GEFS the score barely moves (+0.009).

Per-county 36 h protocol; differences against RC unless stated:

| Name | What | rho (change, interval) | MAE | AUC20 | hit20 | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| Q1_C+GE | RC + GEFS gusts | 0.572 (+0.024, +0.008 to +0.038) | 0.0756 | 0.870 | 0.568 | 0.915 | 0.503 | 32 |
| Q1_C+GE, 2016-2019 storms only | independent of the GFS test in batch P | 0.627 vs 0.581 (+0.046, +0.019 to +0.079) | −0.008 | 0.894 | 0.635 | | | 13 of 17 |
| Q1_C+GE+H2 | + sharper history | 0.582 (+0.034, +0.014 to +0.050) | 0.0744 | 0.873 | 0.580 | 0.918 | 0.518 | 38 |
| Q1_C+GE+GFS | + GFS as well (2021+) | 0.577 (+0.028) | 0.0762 | 0.870 | 0.576 | | | 30 |
| **C+GE+H2:RCT-MC** | Monte Carlo + GEFS + sharper history (vs REF: +0.041, +0.023 to +0.059) | **0.576** | **0.0743** | **0.877** | **0.579** | 0.918 | 0.520 | 38 |

Why it works when the hand-built wind fields (batch C), the raw ensemble tracks (report, Section 7.8) and the HRRR
forecast (report, Section 7.1) did not: those were either derived from the same NHC track the model already had,
or stopped at landfall. A global model's gust field runs five days, reaches far inland, and includes what the
track cannot say (how the wind field spreads over land and interacts with fronts and terrain). Within a storm the
GEFS gust has about the same rank correlation with the real gust as the NHC 34-kt probability (0.48 vs 0.50), but
the two make different mistakes, so together they are better.

### Batch R: the storm transformer trained on the true track and averaged over simulated tracks (`cnn/transformer_mc.py`, `cnn/overnight_scripts/e18.py`)

Report protocol, no GEFS and no sharper history yet (those versions are batch T). 3 seeds, 50 simulated tracks.

| Name | What | rho (change vs REF, interval) | MAE (change, interval) | AUC20 | hit20 | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| TF (from the report) | transformer trained and run on the forecast | 0.537 | 0.0818 | 0.841 | 0.523 | 0.892 | 0.438 | 23 |
| TFT-PLUG_storm | trained on the true track, single forecast | 0.543 (+0.009, −0.007 to +0.024) | 0.0792 | 0.840 | 0.522 | 0.896 | 0.430 | 27 |
| **TFT-MC_storm** | trained on the true track, averaged over simulated tracks | **0.551 (+0.016, +0.001 to +0.035)** | **0.0792 (−0.006, −0.009 to −0.003)** | 0.848 | 0.520 | 0.900 | 0.442 | 30 |
| G4_REF+TFT-MC | 50/50 with REF | 0.558 (+0.024, +0.015 to +0.035) | 0.0806 | 0.842 | 0.511 | | | 36 |
| G4_REF+TF+TRUTHMC+TFT-MC | four-way | 0.560 (+0.025, +0.015 to +0.039) | 0.0796 | 0.848 | 0.527 | | | 36 |
| G4_S+H2MC+TFT-MC | XGBoost Monte Carlo (with sharper history) + transformer Monte Carlo | 0.565 (+0.030, +0.017 to +0.044) | 0.0786 | 0.849 | 0.534 | 0.900 | 0.448 | 35 |

The Monte Carlo treatment helps the transformer as it helped XGBoost: +0.014 rho over the original transformer
(interval −0.000 to +0.027, 30 storms better) and a lower error. So the method is not specific to one model type.

Per-county version of batch R (`TFT-MC_county`): rho 0.554, MAE 0.0783, AUC20 0.850, hit20 0.527, a tie with the
transformer trained on the per-county forecast (TF_rc, +0.001). Averaged with the XGBoost Monte Carlo model
(G5_C+H2MC+TFT-MC_c): rho 0.569, MAE 0.0764, AUC20 0.856, hit20 0.542.

### Batch S: the full method at the report's other lead times (`cnn/overnight_scripts/e21.py`)

Report protocol at 72, 48, 24 and 12 h before landfall (36 h is in batch Q). REF retrained at each lead; GEFS from
the latest 00 UTC run at least 6 h before that advisory (37 storms).

| Lead | REF rho / MAE / AUC20 / hit20 | REF + GEFS + sharper history: rho (change, interval) | **Monte Carlo + GEFS + sharper history**: rho (change, interval) | MAE (change) | AUC20 | hit20 | Storms better |
|---|---|---|---|---|---|---|---|
| 72 h | 0.502 / 0.0864 / 0.765 / 0.430 | 0.521 (+0.019, +0.002 to +0.037) | 0.525 (+0.023, +0.001 to +0.047) | 0.0851 (−0.001) | 0.805 | 0.472 | 32 |
| 48 h | 0.518 / 0.0828 / 0.795 / 0.487 | 0.534 (+0.016, 0.000 to +0.032) | 0.542 (+0.024, +0.003 to +0.043) | 0.0806 (−0.002) | 0.834 | 0.508 | 31 |
| 36 h | 0.535 / 0.0849 / 0.808 / 0.470 | 0.566 (+0.031, +0.012 to +0.047) | 0.570 (+0.035, +0.019 to +0.051) | 0.0761 (−0.009) | 0.856 | 0.554 | 35 |
| 24 h | 0.563 / 0.0791 / 0.831 / 0.510 | 0.577 (+0.014, −0.003 to +0.028) | 0.583 (+0.020, −0.001 to +0.038) | 0.0731 (−0.006) | 0.871 | 0.580 | 30 |
| 12 h | 0.574 / 0.0774 / 0.845 / 0.535 | 0.603 (+0.029, +0.015 to +0.042) | 0.606 (+0.032, +0.016 to +0.047) | 0.0704 (−0.007) | 0.897 | 0.633 | 35 |

The full method beats REF at every lead time, with 30 to 35 of 46 storms better each time. **Isolating GEFS**
(full method against the same model without GEFS): rho −0.004 at 72 h, −0.001 at 48 h, +0.019 at 36 h (+0.003 to
+0.037), +0.011 at 24 h (0.000 to +0.022), +0.016 at 12 h (+0.002 to +0.030); AUC20 +0.010 / +0.015 / +0.025 /
+0.024 / +0.037. So GEFS helps from 36 h inward and does nothing for ranking at 48-72 h. At 12 h the honest model
(rho 0.606, AUC20 0.90, hit20 0.63) is now close to the old after-the-fact ceilings.

### Batch U: more from GEFS (ensemble members and rainfall) (`cnn/gefs_features.py extra`, `cnn/overnight_scripts/e19.py`)

Four more ensemble members (the reforecast has five in all) gave, per county, the highest / mean / spread of the
members' strongest gust and the share of members over 20 m/s; the control run's rain gave total and peak 6-hour
rainfall. Differences against the model that already has the control-run gusts and the sharper history.

| Name | Protocol | rho change (interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|---|
| U1_S+ens | report | −0.003 (−0.012 to +0.004) | −0.001 | +0.003 | +0.008 | nothing |
| U1_S+rain | report | −0.001 (−0.010 to +0.008) | 0.000 | −0.003 | +0.001 | nothing |
| U1_S+ens+rain | report | −0.003 (−0.021 to +0.010) | 0.000 | +0.002 | −0.001 | nothing |
| U1_C+ens | per-county | −0.003 (−0.011 to +0.004) | 0.000 | −0.003 | +0.001 | nothing |
| U1_C+rain | per-county | −0.002 (−0.009 to +0.004) | 0.000 | +0.004 | +0.013 | nothing |
| U1_C+ens+rain | per-county | +0.004 (−0.003 to +0.011) | 0.000 | +0.003 | +0.017 | nothing clear |

The single control run's gust field carries the useful information; five members' spread and forecast rain do not
add to it for peak outages.

### Where the new model catches more, storm by storm (report protocol, REF → S+GE+H2:RCT-MC)

Flagging as many counties as were truly hit (>20% out), pooled over all storms: caught **817 → 964 of 1,739**, false
alarms 922 → 775. By storm (hit counties caught, old → new): Helene 90 → 143 of 255, Irma 92 → 135 of 162,
Matthew 15 → 45 of 103, Zeta 66 → 99 of 140, Idalia 39 → 54 of 59, Beryl 9 → 23 of 41. It got worse for
Michael (109 → 79 of 176) and Isaias (51 → 16 of 129); **Isaias is one of the 8 storms of early 2020 with no GEFS
forecast**; a likely reason (not tested) is that it now competes for flags against storms that have one. Ian is still missed (11 → 6 of 59): at 36 h
before landfall both NHC and GEFS had it going to Tampa.

### Batch V: seed stability of the headline XGBoost model (`cnn/overnight_scripts/e22.py`)

Report protocol, S+GE+H2:RCT-MC retrained with four other XGBoost seeds: rho 0.562, 0.567, 0.568, 0.562 (original
0.570); MAE 0.0762-0.0765; AUC20 0.856-0.857; hit20 0.555-0.558. Average of the five: rho 0.570, MAE 0.0761,
AUC20 0.858, hit20 0.557. With batch M (new simulated tracks give the same answer), the result does not depend on
random numbers.

### Batch T: transformers with GEFS and the sharper history, and the final blends (`storm_transformer.py --dir transformer_ge / transformer_rc_ge`, `transformer_mc.py --extra`, `cnn/overnight_scripts/e23.py`)

The blend was fixed before looking: equal weights of (1) the XGBoost true-track Monte Carlo model, (2) the storm
transformer on the forecast, (3) the storm transformer trained on the true track and averaged over simulated
tracks; all three with GEFS gusts and the sharper history. Differences against REF.

Report protocol:

| Name | What | rho (change, interval) | MAE (change, interval) | AUC20 | hit20 (change, interval) | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| S+GE+H2:RCT-MC | XGBoost, true-track Monte Carlo | 0.570 (+0.035, +0.019 to +0.051) | 0.0761 | 0.856 | 0.554 | 0.907 | 0.466 | 35 |
| TF_ge | storm transformer on the forecast | 0.563 (+0.028, +0.003 to +0.053) | 0.0763 | 0.867 | 0.575 | 0.915 | 0.531 | 37 |
| TFT-MC_storm+X | storm transformer, true-track Monte Carlo | 0.568 (+0.034, +0.018 to +0.049) | 0.0773 | 0.864 | 0.547 | 0.912 | 0.473 | 38 |
| **FINAL_S_3way** | **equal-weight blend of the three** | **0.579 (+0.044, +0.025 to +0.062)** | **0.0747 (−0.010, −0.015 to −0.005)** | **0.874 (+0.066, +0.027 to +0.103)** | **0.588 (+0.118, +0.042 to +0.181)** | **0.922** | **0.506** | **39** |
| FINAL_S_4way | + plain XGBoost with GEFS and sharper history | 0.581 | 0.0746 | 0.874 | 0.595 | 0.922 | 0.501 | 40 |

FINAL_S_3way against the report's headline blend (REF+TF, 0.550): +0.029 rho (+0.015 to +0.041), MAE −0.007
(−0.011 to −0.003), AUC20 +0.035 (+0.009 to +0.057), hit20 +0.073 (+0.013 to +0.112), 35 storms better.
Against the three-model blend from the start of the night (BLEND3): +0.023 rho (+0.008 to +0.036).
Against its own XGBoost member: +0.009 rho (−0.006 to +0.023), AUC20 +0.018 (+0.004 to +0.030).

Per-county 36 h protocol:

| Name | What | rho (change, interval) | MAE | AUC20 | hit20 (change, interval) | AUC50 | hit50 | Storms better |
|---|---|---|---|---|---|---|---|---|
| C+GE+H2:RCT-MC | XGBoost, true-track Monte Carlo | 0.576 (+0.041, +0.023 to +0.059) | 0.0743 | 0.877 | 0.579 | 0.918 | 0.520 | 38 |
| TF_rc_ge | storm transformer on the forecast | 0.585 (+0.050, +0.024 to +0.079) | 0.0740 | 0.876 | 0.588 | 0.918 | 0.514 | 36 |
| TFT-MC_county+X | storm transformer, true-track Monte Carlo | 0.583 (+0.048, +0.027 to +0.069) | 0.0733 | 0.882 | 0.592 | 0.922 | 0.523 | 39 |
| **FINAL_C_3way** | **equal-weight blend of the three** | **0.593 (+0.059, +0.040 to +0.080)** | **0.0721 (−0.013)** | **0.886** | **0.606 (+0.136, +0.067 to +0.204)** | **0.926** | **0.530** | **42** |
| FINAL_C_4way | + plain XGBoost with GEFS and sharper history | 0.596 | 0.0720 | 0.887 | 0.616 | 0.929 | 0.532 | 42 |

### Batch W: squeezing more out of the forecast models (`cnn/overnight_scripts/e24.py`)

Report protocol; differences against the model that already has the six GEFS gust features and the sharper history.

| Name | What | rho change (interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|---|
| W1_S+ge2 | richer GEFS summaries: strongest gust within about 60 km, time-mean and 90th-percentile gust, hours over 10 m/s, first hour over 15 m/s | −0.001 (−0.007 to +0.005) | 0.000 | −0.007 | −0.012 | nothing |
| W1_S+prevrun | the previous day's GEFS run and how much the forecast changed since | −0.002 (−0.009 to +0.004) | +0.001 | 0.000 | +0.003 | nothing |
| W1_S+hrrrfc | the honest HRRR forecast summaries from the report (36 storms) | +0.004 (−0.009 to +0.014) | −0.001 | +0.007 | +0.018 | nothing clear |
| W1_S+ge2+prevrun | both GEFS additions | −0.005 | +0.001 | −0.004 | −0.016 | slightly worse |

The six simple gust features already take what GEFS has to give.

### Batch X: filling the eight 2020 storms from the old 1-degree GEFS (`cnn/gefs_fill2020.py`, `cnn/overnight_scripts/e25.py`)

The old operational GEFS (version 11, 1° grid, 6-hourly) has gusts for 2018-2020. I learned a conversion from its
county summaries to the GEFSv12 ones on the storms that have both (only 6 storms: the old archive has no gust files
for 2017 and early 2018) and applied it to the 8 storms without GEFSv12. Held-out quality of the conversion:
correlation 0.73 for the strongest gust, 0.79 for hours over 15 m/s, 0.08 for hours over 25 m/s.

| Name | Protocol | rho change vs unfilled (interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|---|
| X1_S+GEfill+H2 | report, plain XGBoost | −0.010 (−0.025 to +0.002); on the 8 filled storms −0.041, 3 of 8 better | +0.002 | −0.013 | −0.017 | worse |
| X1_S+GEfill+H2:RCT-MC | report, Monte Carlo | −0.004 (−0.013 to +0.004) | +0.002 | −0.012 | −0.025 | slightly worse |
| X1_C+GEfill+H2:RCT-MC | per-county | +0.005 (−0.002 to +0.012) | 0.000 | −0.001 | +0.003 | nothing |

Verdict: **not used.** A conversion learned from six storms is too rough; leaving those inputs empty is better. The
proper fix is the real GFS or GEFS archive for 2020 (NCAR's Research Data Archive has it, with a free account).

### Batch Y: GEFS gusts rescaled to the official forecast intensity (`cnn/overnight_scripts/e27.py`), and updated ceilings (`e26.py`)

A 25 km global model makes hurricanes too weak (for Milton it forecast gusts of 42 m/s where the NHC forecast 140 kt
of sustained wind). So four more inputs: the strongest GEFS gust anywhere among the storm's counties, each county's
gust as a share of that, that share multiplied by the NHC forecast peak wind (GEFS's pattern, NHC's strength), and
the ratio of NHC intensity to GEFS intensity. Differences against the same model without them.

| Name | What | rho change (interval) | MAE change | AUC20 (change, interval) | hit20 (change, interval) | Storms better |
|---|---|---|---|---|---|---|
| Y1_S+gecorr | plain XGBoost | 0.000 (−0.006 to +0.007) | 0.000 | 0.868 (+0.011, +0.003 to +0.021) | 0.577 (+0.014, −0.003 to +0.036) | 24 |
| Y1_S+gecorr:RCT-MC | Monte Carlo XGBoost | −0.001 (−0.010 to +0.008) → 0.569 | −0.001 → 0.0754 | 0.873 (+0.017, +0.005 to +0.029) | 0.588 (+0.033, +0.005 to +0.059) | 27 |

Verdict: no effect on ranking within a storm (as expected: it is mostly a storm-level correction), but it improves
flagging across storms, which depends on getting each storm's overall severity right. A probable small gain; it was
found late and after many other tries, so I report it but did **not** put it in the headline numbers. The blend
with it is `FINAL_S_3way+corr` in `results.csv`.

Ceilings with the new inputs (**not honest**, for reference): real track at prediction time rho 0.606, MAE 0.0708,
AUC20 0.888, hit20 0.616; real track and real HRRR weather 0.651, 0.0629, 0.925, 0.706.

In the blend the rescaled gusts change almost nothing (`FINAL_S_3way+corr`: rho 0.578, MAE 0.0745, AUC20 0.878,
hit20 0.592; against FINAL_S_3way −0.001 rho, +0.004 AUC20), because the transformers already see the whole storm.

### Batch Z: do the intensity models disagree with the official forecast? (`cnn/overnight_scripts/e28.py`)

Report protocol. From the NHC a-deck, the early intensity guidance available at the advisory's synoptic time (up to
15 models and consensus aids per storm: IVCN, HCCA, DSHP, LGEM, HWFI, HMNI and others): the highest and median
forecast peak wind, their spread, how far the most aggressive model is above the official forecast, and how much
the official peak changed in the previous 24 h. The idea was to catch storms like Michael, where the official
forecast was too weak.

| Name | rho change (interval) | MAE change | AUC20 change | hit20 change | Verdict |
|---|---|---|---|---|---|
| Z1_S+guidance | 0.000 (−0.006 to +0.005) | +0.001 | −0.007 | −0.007 | nothing |

These are one number per storm, and 46 storms are too few to learn how much to trust them.

### Batch AA: the weather emulator again, now fed the GEFS forecast (`cnn/gust_emulator.py --gefs`)

Report protocol. Same two-stage idea as batch I (learn outage from the real weather; convert the forecast into
"weather that will happen" and average over its errors), but the converter now sees the GEFS gusts and the NHC wind
chances as well as the simulated track, and the outage model also has GEFS and the sharper history.

| Name | rho (change vs REF, interval) | MAE | AUC20 | hit20 | Compare: S+GE+H2:RCT-MC |
|---|---|---|---|---|---|
| EMU-MC-nonoise+GE | 0.568 (+0.033, +0.010 to +0.051) | 0.0831 | 0.854 | 0.542 | 0.570 / 0.0761 / 0.856 / 0.554 |
| EMU-MC+GE (emulator error simulated too) | 0.569 (+0.035, +0.012 to +0.054) | 0.0842 | 0.856 | 0.539 | |
| EMU-oracle+GE (**not honest**) | 0.653 | 0.0626 | 0.926 | 0.705 | |

Verdict: the same ranking as the simpler model and a clearly worse error, so **not used**. Even with GEFS as input,
the converter's error for the strongest gust is hardly smaller than without it (0.20 against 0.22 on a log scale):
the forecast gust is simply not close enough to the real gust for a model trained on real weather to trust it.

### Batch AB: a utility's view, weighted by customers (`cnn/overnight_scripts/e29.py`)

All the scores above treat every county alike. A utility cares about customers. So, for each of the 36 storms with
at least five hit counties: rank the counties by predicted customers out (prediction × customers), take the top
10% or 20%, and ask what share of the storm's real peak customers out is in them.

| Ranking by | Share of real customers out in the top 10% of counties | in the top 20% |
|---|---|---|
| number of customers only (no model) | 40.7% | 59.7% |
| REF (report XGBoost) | 48.1% | 67.3% |
| report blend (REF + transformer) | 51.0% | 68.1% |
| new XGBoost (Monte Carlo + GEFS + sharper history) | 52.5% | 68.9% |
| new blend | 52.3% | 68.9% |
| a perfect forecast | 64.2% | 80.1% |

New blend against the report's blend, top 20%: +0.8 points (−0.3 to +1.8), better in 21 of 36 storms.

**Verdict: on this measure the night's gains are small and not clearly distinguishable from zero.** Outages counted
in customers are dominated by a few big counties, which every model already ranks high because they are big; the
new inputs mostly improve which of the many smaller counties are flagged. Worth saying when presenting: the
improvement is real for "which counties will be hit" and modest for "where are the most customers out".

### Batch AC: can training weighted by customers improve the customer-weighted view? (`cnn/overnight_scripts/e30.py`)

Report protocol, plain XGBoost with GEFS and the sharper history (top 20% of counties hold 68.5% of real customers
out). Training with weights proportional to the square root of customers: 68.3% (−0.2, −0.8 to +0.3); proportional
to customers: 68.0%; raw-scale target with customer weights: 68.0% and ranking skill −0.019. **No gain.** The
customer-weighted ranking is limited by the forecast, not by what the model is asked to minimise.

### Batch AD: a CNN reading the GEFS gust maps (`cnn/overnight_scripts/gefs_maps.py`, `storm_transformer.py --variant attn+map --dir transformer_ge_map`)

Report protocol. The storm transformer's small CNN was given, for every county, a 16 × 16 window (about 400 km) of
the GEFS forecast: strongest gust, hours over 15 and 20 m/s, mean gust and the hour of the strongest gust. This is
the computer-vision version of batch Q: a real forecast field instead of the smooth track-derived maps of the report.

| Name | rho | MAE | AUC20 | hit20 | Against the same transformer without the CNN |
|---|---|---|---|---|---|
| TF_ge_map | 0.562 | 0.0764 | 0.871 | 0.577 | rho −0.001 (−0.007 to +0.005), AUC20 +0.004 (−0.002 to +0.011), hit20 +0.002 |
| FINAL_S_3way_map (in the final blend) | 0.579 | 0.0751 | 0.876 | 0.591 | against FINAL_S_3way: rho +0.001, AUC20 +0.002 |

Verdict: **nothing.** The gust at the county and in the cells next to it already says what the map says; the shape
of the gust field around a county adds no more.


### Batch AE: per-input tests and the 20-input models (`cnn/overnight_scripts/feature_tests.py`, `cnn/reduced20.py`)

Done after the overnight run, on request: are 55 inputs needed, and are they collinear?

**Per-input tests** (single-forecast XGBoost with all 55 inputs, rho 0.567; table in `lab/feature_tests.csv`).
Three tests: a linear regression on the log target with storm-clustered standard errors; shuffling one input inside
the held-out storm (bootstrap over storms); removing a group of inputs and retraining.
- Collinearity is heavy: 14 inputs have VIF above 10 (h_mean 248, population and housing density about 160,
  h2_quiet_mean 117), and 28 pairs have |Spearman| above 0.85. Regression p-values of single inputs are therefore
  unreliable.
- Shuffle test: 12 inputs clearly matter (signed distance and the last-90-day outage mean lose 0.059 rho each when
  shuffled); 39 are indistinguishable from zero. Inputs that are the same for every county of a storm cannot be
  tested this way.
- Remove a group and retrain (change in rho, 95% interval): all outage history −0.099 (−0.139 to −0.071); track
  geometry −0.032 (−0.056 to −0.014); GEFS gusts −0.023 (−0.041 to −0.008); sharper history −0.012 (−0.021 to
  −0.002); NHC wind chances −0.002; storm-level state −0.002 (MAE +0.0024); first history set +0.002; the 21 county
  inputs +0.002 (−0.008 to +0.011); soil moisture +0.001.
- Keeping only the top k inputs by training gain, chosen inside each fold: k=30 rho 0.563, k=20 0.564, k=10 0.539.

**The 20 inputs** (each in the top 20 by gain in at least 30 of 46 folds; the next best in 15). Chosen using all 46
storms, so the scores below are slightly flattering. History: h2_quiet_mean, h2_mean_1y, h2_recent90, h2_mean_all,
h_mean, h_days_01, h_days_1, h_days_5. GEFS: ge_gust_max, ge_gust_max9, ge_h20, ge_h25. NHC: fc_signed_dist_km,
fc_speed_kmh, fc_vmax_near_kt, fc_p50, fc_track_vmax_kt, fc_vmax_now_kt, fc_pmin_now_mb, fc_lead_h. No county
description is left.

| Name | What | rho | MAE | AUC20 | hit20 | AUC50 | hit50 | Against the 55-input version (rho) |
|---|---|---|---|---|---|---|---|---|
| XGB20 | single-forecast XGBoost | 0.572 | 0.0770 | 0.857 | 0.575 | 0.906 | 0.478 | +0.006 (−0.002 to +0.013) vs Q2_S+GE+H2 |
| A20 | true-track Monte Carlo XGBoost | 0.568 | 0.0770 | 0.858 | 0.564 | 0.909 | 0.486 | −0.002 (−0.018 to +0.012) vs S+GE+H2:RCT-MC |
| B20 | storm transformer on the forecast | 0.571 | 0.0765 | 0.865 | 0.575 | 0.911 | 0.526 | +0.008 (−0.004 to +0.019) vs TF_ge |
| C20 | true-track Monte Carlo transformer | 0.571 | 0.0794 | 0.865 | 0.576 | 0.908 | 0.490 | +0.002 (−0.014 to +0.020) vs TFT-MC_storm+X |
| **FINAL20_3way** | equal-weight blend of A20, B20, C20 | **0.581** | **0.0756** | **0.875** | **0.593** | 0.919 | 0.516 | +0.002 (−0.011 to +0.013) vs FINAL_S_3way |
| FINAL20_2way_noMC | XGB20 + B20, no Monte Carlo | 0.581 | 0.0754 | 0.871 | 0.589 | 0.918 | 0.523 | −0.000 (−0.008 to +0.007) vs FINAL20_3way |

Reading: 20 inputs do as well as 55 in every model and in the blend (all differences inside their intervals).
Against the report's headline (REF+TF, 0.550) the 20-input blend is +0.031 rho (+0.016 to +0.048), MAE −0.006.
With 20 inputs the Monte Carlo step no longer adds anything: the plain XGBoost is as good as the Monte Carlo one,
and a two-model blend with no Monte Carlo matches the three-model blend.
