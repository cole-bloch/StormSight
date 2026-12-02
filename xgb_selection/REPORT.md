# Can Cole's XGBoost be improved by better selection? (30 Nov 2026)

**Short answer: no.** The selected models are about as good as the Milestone 2 XGBoost with a third to a fifth of the
features, but they do not beat it on the 2022-2025 test storms. **Keep the Milestone 2 XGBoost as the joint method's center.**

## What we did
| Step | Idea | Result (choices made on 2016-2021 storms only) |
|---|---|---|
| Evaluation | Leave-one-storm-out over all 24-29 storms from 2016-2021, instead of choosing on the 6 storms of 2021 | Every choice below uses this |
| 1. Baseline | All 63 features | Reference |
| 2. Redundancy | Keep one feature per near-duplicate cluster (63 -> 43-44) | Adopted at 48, 24, 12 h; not at 72 h (AUC dropped slightly over the 0.01 guard) |
| 3. Physics rules | Outages may only rise with forecast wind and only fall with distance from the track | Adopted at every lead; all 25 rule checks pass. Adding NHC wind probabilities and rain to the rules was worse |
| 4. Group selection | Forward selection and backward elimination over 11 feature groups; simplest model within 1 SE of the best | 12-29 features kept (below) |

**Kept per lead:** 72 h: track, forecast wind, surge, exposure (29 features). 48 h: forecast wind, exposure, rain, track,
social vulnerability, land/terrain (26). 24 h: track, forecast wind, rain, exposure, time (18). 12 h: forecast wind, rain,
exposure (12). **Never kept: NHC wind probabilities, vegetation, utility.**

## Results
| Lead | CV loss vs all features | CV AUC (new / old) | **Test loss change** (95% interval) | **Test AUC change** (95% interval) | Test storms better |
|---|---|---|---|---|---|
| 72 h | -5.2% | 0.809 / 0.780 | +0.8% (-2.1 to +2.5) | -0.020 (-0.043 to +0.002) | 2 / 8 |
| 48 h | -3.2% | 0.819 / 0.808 | **-1.8%** (-3.3 to +1.6) | -0.000 (-0.024 to +0.026) | 5 / 9 |
| 24 h | -2.5% | 0.846 / 0.851 | **+5.4%** (+1.5 to +9.0) | -0.004 (-0.028 to +0.008) | 3 / 11 |
| 12 h | -3.9% | 0.851 / 0.853 | +2.4% (-2.8 to +8.3) | -0.005 (-0.021 to +0.006) | 3 / 11 |

- Only the 24 h change is clearly different from zero, and it is worse.
- The new models lean higher: fewer missed severe counties at 48 h (miss rate 0.37 -> 0.31) and 12 h (0.40 -> 0.32),
  but higher MAE at every lead.
- **Joint method (d') with the new center:** county coverage similar (48 h 0.736 -> 0.758), CRPS mixed, and state-total
  coverage worse at every lead (24 h 0.765 -> 0.686). No reason to switch.

![CV paths](figures/fig_selection_paths.png)
![Test change](figures/fig_test_change.png)

## What this tells us
1. **Most of the 63 inputs add little.** Forecast wind, rain, exposure and track carry nearly all the signal. This
   matches Anthony's finding that the NHC probabilities repeat the forecast track.
2. **Removing features can't add information.** Selection can only make the model simpler, not smarter. Gains have to
   come from new inputs (Anthony's outage history and gust forecasts).
3. **The CV gains were within noise** (every one within about 1 SE), and picking the best of 486 configurations on
   24-29 storms is slightly optimistic. The test set behaves as that warned.
4. **Physics rules cost nothing** in CV and guarantee sensible behavior. Their separate effect on test was not
   measured, because the test set was used only once, for the final choice.

## Caveats
- One test look, 8-11 storms; Helene holds about half the severe pairs.
- Selection and final training follow the Milestone 2 split (train <= 2020, early stopping on 2021).

## Rerun (about 15 minutes on a laptop CPU)
```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/check_harness.py   # reproduces Milestone 2 exactly
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/run_cv.py          # steps 1-4, ~13 min, cached
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/final_test.py      # the one test look
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/joint_check.py     # joint method with the new center
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/figures.py
```
Results are in `results/`: `decisions.json` (every choice and the selection paths), `cv_trace.csv` (every configuration
tried), `test_results.csv`, `test_bootstrap.csv`, `test_per_storm.csv`, `joint_check.csv`, `monotone_check.csv`,
`test_predictions.parquet`. Nothing outside `xgb_selection/` is written. Seeds: XGBoost 0, inner early-stopping split
1000 + fold, bootstrap 0.
