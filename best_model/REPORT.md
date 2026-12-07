# Looking for a better outage model: what was tried and what came out

**Headline.** A model that averages four versions of the headline XGBoost (three of them trained on the logit of
the outage share instead of its log) removes **69.7% of the error at 12 h, against 68.1% for the headline**
(density-weighted; a simple guess removes 0%). That is +1.7 points (95% range +0.1 to +3.3). The hit rate goes
from 66.0% to 68.9% (random 8.7%). The gain is small but shows up on 10 of the 11 tables and splits checked, and
it never does harm.

![Confirmation](figures/confirm.png)

## What was wrong with the headline model

- **It under-forecasts big outages.** Counties that really lost more than half their customers (average 80%
  out) are forecast at 39% on average.
- Its error is concentrated: six storms carry about 60% of it, and the densest tenth of counties 59%.
- The CATE check had already shown the same thing: the model reproduces only 58% / 52% / 66% of the jump in
  outages at the 34 / 50 / 64 kt wind zones.

## What was tried (about 70 variants, each a full leave-one-storm-out, 5 seeds averaged)

| Idea | Result at 12 h (change in error removed) |
|---|---|
| **Logit target** instead of log | **+1.3** (−0.7 to +3.4). The one change that helps. |
| Logit + absolute-error loss + mild density weight | +1.5 (+0.0 to +3.1), and the steadiest across storms (26 of 46 better) |
| Logit + more regularisation (fewer columns per tree, larger L2) | +1.5 to +1.6, same as plain logit |
| Other targets (fourth root; share with a logistic loss) | +0.5, −1.9 |
| Deeper or more trees, other leaf sizes | no change |
| Wind inputs forced to be increasing | +0.3 (−0.3 to +0.8) |
| New inputs: storm-wide gust summaries, gust × history products | −0.2, −0.1 |
| Training on simulated tracks, or on the forecast track | −0.5 with log; no gain with logit |
| Other learners (scikit-learn boosting, random forest, extra trees) | −0.3, −1.1, −1.2; with logit, same as XGBoost |
| Re-calibrating forecasts inside each fold | no gain on top of logit |
| Learned blend weights, or choosing the best model inside each fold | no gain over a plain average |
| **Plain average of a few versions** | same gain as the best single version, narrower range |

- Everything that works is the logit target. Stacking more on top of it does not add.
- All numbers above compare 5-seed averages with a 5-seed-averaged headline (66.0% hit, 68.1% removed), so
  seed luck is not in them.

## The recommended model

The plain average of four XGBoost models, each itself the average of 5 seeds:

1. the headline (log target);
2. logit target;
3. logit target, absolute-error loss, training rows weighted by density^0.25;
4. logit target, density^0.25 weights, 50% of columns per tree, L2 = 10.

It was fixed, with six other finalists, after the 12 h screens and **before** any other table or split was run
(`finalists.py`).

## Confirmation

Change against the headline, both run the same way on the same table (density-weighted):

| Table and split | Headline: hit / error removed | Recommended: hit / error removed | Change in error removed (95% range) | Storms better |
|---|---|---|---|---|
| **B 12 h** (used to pick) | 66.0% / 68.1% | 68.9% / 69.7% | +1.7 (+0.1 to +3.3) | 19 of 46 |
| B 12 h, real-time split | 65.3% / 68.0% | 67.6% / 69.7% | +1.7 (+0.2 to +3.5) | 20 of 46 |
| B 12 h, train 2016-21, test 2022-25 | 73.4% / 58.9% | 74.7% / 59.3% | +0.4 (−4.8 to +4.7) | 6 of 13 |
| B 3 h | 67.6% / 69.5% | 67.4% / 70.8% | +1.3 (+0.3 to +2.5) | 28 of 46 |
| B 6 h | 67.8% / 69.3% | 68.6% / 70.8% | +1.5 (+0.4 to +2.8) | 24 of 46 |
| B 24 h | 66.5% / 66.7% | 71.6% / 68.7% | +1.9 (+0.1 to +3.9) | 21 of 46 |
| B 36 h | 62.2% / 65.3% | 67.4% / 66.4% | +1.1 (−0.4 to +2.8) | 21 of 46 |
| A 12 h (before landfall) | 66.9% / 66.9% | 67.4% / 68.5% | +1.6 (+0.2 to +3.2) | 25 of 46 |
| A 12 h, real-time split | 68.4% / 66.7% | 68.9% / 68.5% | +1.8 (+0.3 to +3.4) | 25 of 46 |
| A 12 h, train 2016-21, test 2022-25 | 61.9% / 55.4% | 64.3% / 56.9% | +1.5 (−3.8 to +6.2) | 6 of 13 |
| A 36 h (original export) | 56.9% / 62.8% | 59.5% / 63.0% | +0.1 (−1.2 to +1.2) | 20 of 46 |

- Positive everywhere; the range is above 0 on 7 of 11. Hit rate is up or level everywhere (largest drop 0.2).
- At 12 h it helps both halves of the data: +2.3 points on 2016-19 storms, +1.4 on 2020-25.
- **The big outages are forecast less timidly:** counties with more than half their customers out are now
  forecast at 50% instead of 39% (truth 80%).
- **Wind-zone step recovered (CATE), 34 / 50 / 64 kt:**

| Table | Headline | Recommended | Plain logit |
|---|---|---|---|
| B 12 h | 58% / 52% / 66% | 72% / 66% / 84% | 81% / 74% / 92% |
| B 6 h | 64% / 63% / 67% | 78% / 78% / 86% | 86% / 86% / 95% |
| A 12 h | 48% / 45% / 60% | 62% / 60% / 79% | 70% / 68% / 89% |

## One model with NOAA's forecasts and the U-Net outlines together (`combined.py`)

The recommended model with the U-Net's 11 outline inputs (`unet_features/uf.py`) added to all four members. Error is
the density-weighted mean absolute error in customers out per 100 (a simple guess: 12.29).

| Table | Model | Error (per 100 customers) | Error removed | Hit rate | Change vs NOAA only (95% range) |
|---|---|---|---|---|---|
| **B 12 h** | Old headline | 3.93 | 68.1% | 66.0% | −1.7 (−3.3 to −0.1) |
| | NOAA only (recommended) | 3.72 | 69.7% | 68.9% | |
| | **Combined: NOAA + U-Net** | **3.80** | **69.1%** | **68.3%** | −0.7 (−1.8 to +0.4) |
| | NOAA + U-Net storm state only (7) | 3.74 | 69.6% | 68.6% | −0.2 (−0.8 to +0.6) |
| | Placebo: another storm's outlines | 3.76 | 69.4% | 68.9% | −0.3 (−1.0 to +0.1) |
| | Combined + U-Net map at the county | 3.79 | 69.2% | 66.7% | −0.6 (−1.6 to +0.5) |
| | U-Net in place of NHC's storm-now inputs | 3.82 | 69.0% | 66.1% | −0.8 (−2.2 to +0.6) |
| B 12 h, real-time split | NOAA only / Combined | 3.73 / 3.82 | 69.7% / 69.0% | 67.6% / 66.3% | −0.7 (−1.9 to +0.5) |
| B 6 h | NOAA only / Combined | 3.59 / 3.58 | 70.8% / 70.9% | 68.6% / 69.2% | +0.1 (−0.9 to +1.0) |
| | NOAA + U-Net storm state only (7) | 3.51 | 71.4% | 69.3% | +0.6 (+0.1 to +1.4) |
| A 12 h | NOAA only / Combined | 3.87 / 3.95 | 68.5% / 67.9% | 67.4% / 66.9% | −0.6 (−1.6 to +0.1) |

- **The combined model works and beats the old headline** (+1.0 points of error removed at B 12 h, −0.3 to +2.6),
  **but it is not better than the same model without the U-Net**: −0.7 at B 12 h, +0.1 at B 6 h, −0.6 at A 12 h.
- Another storm's outlines (placebo) do about the same as the real ones, so the model gets nothing storm-specific
  from them. Counting every county equally the error is 7.36 (combined) against 7.20 (NOAA only) at B 12 h.
- One positive: the 7 storm-state inputs at B 6 h (+0.6, range just above 0, placebo −0.4). At B 12 h (−0.2) and
  A 12 h (−0.8) the same inputs do not help, so this is not a consistent gain.
- Same conclusion as the first U-Net test: the gust forecast at each county already carries what ring sizes say.

## The home-made pipeline: our own storm forecast instead of NOAA's (`homemade/`)

**Superseded and rebuilt: see `homemade/REPORT.md`.** The first attempt here (`own.py`, one forecast point 12 h ahead,
32 storms) added only +0.2 points over weather alone. The rebuilt pipeline forecasts a whole path 6 to 72 h ahead,
simulates 200 paths, and covers all 46 storms.

| Storm information (A 12 h, 46 storms) | Error (per 100 customers) | Error removed | Hit rate | vs NOAA (95% range) |
|---|---|---|---|---|
| None (weather and county data only) | 4.30 | 65.0% | 61.3% | −3.5 (−5.6 to −1.5) |
| **Ours: satellite network + boundary tracker + our forecast + county U-Net** | **3.78** | **69.3%** | **71.2%** | +0.8 (−0.6 to +2.4) |
| NOAA's hurricane forecast (recommended model) | 3.87 | 68.5% | 67.4% | |

- No NOAA hurricane forecast or hurricane model is used. The result is a tie with the NOAA-fed model, at every lead
  from 6 to 48 h, on the real-time split, and under a stricter clock.
- `unet_only.py` (U-Net outlines, no storm forecast, 46 storms): +0.1 at B 12 h, +0.4 at B 6 h, +0.2 at A 12 h over
  weather only; a placebo gives +0.1, +0.0, +0.1.

## Why the average and not plain logit

- Plain logit recovers the most of the wind-zone step, but it is the riskiest: on the forward test (train
  2016-21, test 2022-25) it **loses 2.8 points** at B 12 h, on the 36 h export it loses 0.6, and it improves
  only 16 of 46 storms. It wins big on a few storms and loses a little on many.
- The average keeps most of the gain, is positive on every check, and has the narrowest range.
- A simpler alternative that does almost as well with one model: number 3 above (logit, absolute-error loss,
  density^0.25 weights). +1.5 at B 12 h (+0.0 to +3.1), better on 26 to 30 of 46 storms, positive on every
  check, but a smaller hit-rate gain away from 12 h.

## How much to trust this

- **The gain is real but small, and the evidence is one set of 46 storms.** The eleven checks are not
  independent: they reuse the same storms, so they show the gain is not an accident of one table, not that it
  will hold on new storms.
- **About 70 variants were looked at on the 12 h table.** The best of many always looks better than it is. The
  guards against that: the finalists were fixed before the other tables were run, choosing inside each fold
  gave +0.8 (−0.9 to +2.8), and the finalists all land within 0.4 points of each other.
- A fair one-line summary: **about +1.5 points of error removed and +1 to +5 points of hit rate, with better
  large-outage forecasts**, not a different class of model.
- The forward test has only 13 test storms; its ranges are ±5 points and say little either way.
- **The remaining weakness is the data, not the model design.** Big outages are still forecast at 50% against
  a truth of 80%, and no choice of learner, loss, input or blend moved the result by more than 1.7 points. 46
  storms is the limit (the stability check in `pcs/` found the same).
- All numbers are on the tables rebuilt on this machine (headline 65.95% / 67.75% single seed here vs the
  committed 66.51% / 68.09%; see `unet_features/REPORT.md`).
- Not adopted as "the model to quote" yet: that is a decision for Anthony and Cole.

## How to rerun

```
.venv/bin/python best_model/screen.py       # first screen, ~1 h (results/screen_L12_pc.csv)
.venv/bin/python best_model/stage2.py       # calibration / blending inside each fold, ~10 min
.venv/bin/python best_model/screen2.py      # combinations and noisy-track training, ~10 min
.venv/bin/python best_model/confirm.py      # finalists on every table and split, ~25 min
                                            #   -> results/confirm.csv, results/pred_final_<table>.parquet
.venv/bin/python best_model/combined.py      # NOAA + U-Net in one model, ~20 min
.venv/bin/python best_model/cate_final.py   # wind-zone step for the finalists
.venv/bin/python best_model/figure.py
```

- The recommended model's forecasts are the column `mean of four` in `results/pred_final_<table>.parquet`.
- `bench.py` holds the model code; forecasts are cached per seed in `best_model/cache/`.
- Nothing in `model_fixes/`, `short_lead/`, `outage/` or `cnn/` was edited.
