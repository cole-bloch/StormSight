# What helped and what didn't (Dec 3–5, 2026)

These notes cover four rounds of work on the best XGBoost (Anthony's `outage/best_xgboost.py`):
`short_lead/`, `model_fixes/`, `storm_surprise/` and `utility_profile/`. Each folder has its own `REPORT.md` with
the details.

**How everything is scored:**
- Each storm is predicted by a model trained only on the other 45 storms (46 storms, 10,567 county-storm pairs).
- **Hit rate:** of the hardest-hit counties (more than 20% of customers out), the share that appear in the model's
  top list. It is density-weighted (busier counties count more). A random guess gets 8.7%.
- **Error removed:** how much smaller the model's average miss is than a simple guess's. Also density-weighted
  unless stated otherwise.

## The model to quote

The best XGBoost, plus the one change that helped (missing gust forecasts filled in). It uses no outage data, so it
is a true forecast.

| Forecast made… | Hit rate (random 8.7%) | Error removed | Every county counted equally: hit (random 16.5%) / error removed |
|---|---|---|---|
| **12 h before the storm reaches each county** (headline) | **66.5%** | **68.1%** | 66.2% / 47.1% |
| 6 h before the storm reaches each county | 66.6% | 69.0% | 67.6% / 48.8% |
| 12 h before landfall | 67.1% | 66.6% | 63.7% / 44.7% |

- **Only counties with no outages yet at forecast time:** hit 66.7% at 12 h (random 7.3%) and 62.2% at 6 h
  (random 5.9%).
- **Ceiling:** the same model given the real storm path and real weather removes about 70.4–70.9% of the error. The
  headline model is 2–3 points below that.
- **Where the error is left:** in rural counties, at 12 h. Error removed, counting every county equally:

  | Counties | Error removed |
  |---|---|
  | Least dense third (rural) | 41.5% |
  | Middle third | 45.3% |
  | Densest third | 55.6% |

- **Code and results:**
  - [model_fixes/best_short.py](model_fixes/best_short.py)
  - [model_fixes/results/best_short.csv](model_fixes/results/best_short.csv)

## Helped (in the model)

| Change | Gain | Notes |
|---|---|---|
| **Fill in missing GEFS gust forecasts** (9 storms: 8 from 2020, plus Colin 2022, filled from GFS) | +0.9 to +2.1 points of error removed at 12 h and 6 h. 21–32 of 46 storms improve. | The 95% range touches 0, so it did not pass the rule we set beforehand. Kept because it fills missing data rather than tuning the model. `model_fixes/fix3_gefs.py` |
| **Forecast closer to the storm** | Hit rate at landfall lead: 56.7% at 36 h, 63.5% at 12 h, 66.4% at 3 h. | Expected, not a model improvement. Accuracy is flat from about 18 h down. `short_lead/` |
| **Lead time per county** (hours before the storm reaches *each* county) | +0.3 to +5.4 hit points over the same nominal lead before landfall (largest at 24–72 h) | This is a reframing: inland counties get a later forecast. With the real notice matched, there is no gain. Used for the headline because it matches how crews would use it. |

## Helped, but not a fair forecast (not in the headline)

| Change | Result | Why it's out |
|---|---|---|
| **Outages already reported, used as model inputs** (version C) | At 3 h: 71.8% hit, +0.5 to +2 points of error removed | The whole gain comes from counties that are already losing power at forecast time. By then, crews and the utility already know. On counties with no outage yet, it does not help. |

## Did not help (removed)

| Idea | Folder | Result |
|---|---|---|
| Hourly gust forecasts from HRRR | short_lead | Failed the rule at every lead. Helps 2020–25 storms, hurts 2016–19. |
| Fresher GEFS runs (all 4 daily runs) | short_lead | No effect (every 95% range includes 0) |
| Storm-wide "surprise" update, simple version | short_lead | Fitted to 0 in 45+ of 46 folds |
| Training weighted by population density | model_fixes | No gain |
| One model for all leads | model_fixes | Helps at 72 h, hurts at 24–3 h |
| Measured airport winds (ASOS) | model_fixes | The fake-data (placebo) version kept the same gain, so the gain isn't real |
| Storm-surprise redo ("Tampa got 80%, raise South Carolina"): 5 versions × 4 leads | storm_surprise | Simple updates **hurt** (−0.7 to −2.6 error removed). Putting it in as inputs: about 0. One storm (Sally) flips the fitted direction. |
| Utility / county weather profiles (how each utility does on windy or rainy days): 9 versions | utility_profile | −0.1 to −0.5 error removed. Anthony's outage-history inputs already carry this. |
| Better 80% ranges for severe counties | utility_profile | Coverage of severe counties fell 5.6–8.5 points, so the ranges were removed |

## Checks (not changes to the model)

- **Overfitting:** none found (`model_fixes/overfit.py`, `sibling_test.py`, `overfit_12h.py`).
  - **Train on 2016–21 only, test on 2022–25:** the headline B 12 h scores 73.3% hit vs 68.9% for LOSO on the same
    12 storms. Error removed changes by +1.1 (95% range −1.8 to +4.8). No drop.
  - **Real-time** (each storm predicted without the later storms of the same year): B 12 h gets 65.1% hit and 67.6%
    error removed (−1.4 / −0.5 vs LOSO). This is the strictest version of the headline.
  - Earlier real-time checks: 56% at 36 h before landfall, 65% at 3 h per county.
- **Baselines** (36 h before landfall, hit rate; ours is about 57%):

  | Baseline | Hit rate |
  |---|---|
  | Fragility curve | 44% |
  | Random forest | 36% |
  | NHC wind probabilities | 27% |

  Deep learning (Milestone 2 GRU, Anthony's CNN/transformers) at best tied XGBoost.
- **More storms:** training on 10/20/30/40/45 storms gives 63.0/64.3/64.6/65.3/65.6% error removed. The curve is
  flattening, so more storms would help only a little.
- **Error budget at 12 h, before each county** (hit rate):

  | Model | Hit rate |
  |---|---|
  | Honest forecast | 65.9% |
  | Real storm path | 65.9% |
  | Real path + real weather | 72.7% |

  What's left is local weather that the forecasts can't see.
- **Reported ranges:** the 80% ranges (`model_fixes` fix 6) cover 79.6% of counties overall but only 49–64% of
  severe counties.

## Open

- **Label audit:** about 34 severe labels rest on a single 15-minute reading. EAGLE-I under-reports some states
  compared with DOE.
- **Causal / CATE:** parked for later.
- **Comparison with NHC's county outage model** (Westin Boyd et al., 2025, poster). It reports R² 0.739, but the
  test split isn't stated. Our 12 h model's R² is 0.46, or 0.49 on the 2020–24 storms. Each of our storms is scored
  by a model that never saw it.
