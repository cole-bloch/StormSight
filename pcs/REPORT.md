# Stability check of the headline model, and what we took from the three papers

**Headline.** The 12 h model's 67.7% error removed (density-weighted; a simple guess removes 0%) holds up when
its modelling choices are changed one at a time: **45 of 48 alternatives predict about as well**, and across
seeds, settings and row order it stays between 67.3% and 68.2%. The hit rate (66.0%, random 8.7%) is less
steady: the random seed alone moves it between 64.7% and 67.4%.

![Stability](figures/stability_L12_pc.png)

## The three papers

| Paper | What we did with it |
|---|---|
| **Yu & Kumbier (2020), "Veridical data science"** | Implemented here. Its main test: a result should survive changes to the data **and** to the reasonable choices behind the model. The project already changed the data (leave one storm out, storm resampling, placebos, real-time and forward splits). The missing half was changing the choices, done below. |
| **MorphGen (controllable generation of cell images)** | The model itself is an image generator for microscopy and does not apply. Its evaluation idea, the **CATE score**, does apply and is in `cate/`. |
| **Argonne, "Outage prediction and grid vulnerability identification"** | A two-page project description with no method details. What it describes (utility outage records + weather + machine learning, county-level risk) is what this project already does. Its one extra idea, cause-and-effect analysis, is covered by the CATE score. Nothing to add. |

## What was changed

One thing at a time, everything else as in the headline (48 runs, each a full leave-one-storm-out):

| Group | Alternatives |
|---|---|
| Random seed | 9 other seeds |
| XGBoost settings | 13: tree depth, number of trees, learning rate, row and column sampling, minimum leaf size, each moved to a neighbouring value |
| Target | 4: the small constant in log10(share + 0.001) changed to 0.0001 or 0.01; the share itself; logit of the share |
| Simulated tracks | 3: 50 or 100 of the 200 tracks; one NHC track |
| Row order | 5: the same training rows, shuffled |
| Training storms | 10: trained on a resample of the other 45 storms |
| Learner | 3: scikit-learn boosting, random forest, extra trees |

- An alternative is **kept** if it predicts about as well as the headline (the 95% range of its change in
  error removed is not entirely below 0). The paper calls this the predictability screen.
- None of this is used to pick a new model. It measures how much the answer depends on our choices.

## Results at 12 h (the headline)

| Group | Kept | Hit rate, lowest to highest | Error removed, lowest to highest |
|---|---|---|---|
| Headline | | 66.0% | 67.7% |
| Random seed | 9 of 9 | 64.7 to 67.4 | 67.4 to 68.2 |
| XGBoost settings | 13 of 13 | 63.1 to 68.3 | 67.3 to 68.2 |
| Target | 4 of 4 | 64.0 to 67.9 | 63.0 to 69.3 |
| Simulated tracks | 3 of 3 | 62.6 to 66.6 | 67.7 to 67.8 |
| Row order | 5 of 5 | 63.8 to 67.3 | 67.6 to 68.0 |
| Training storms | 7 of 10 | 63.6 to 67.7 | 65.6 to 68.1 |
| Learner | 3 of 3 | 65.4 to 70.1 | 66.9 to 67.5 |

- **Error removed is the steady number.** Seeds, settings, row order and track count move it by ±0.5 points.
- **Hit rate is noisy.** It moves 2 to 3 points from the seed or the row order alone. A hit-rate change of
  under about 3 points from one run should not be read as real.
- **XGBoost itself is not special.** Random forest and extra trees come within 1 point of error removed.
- The only screened-out runs are three of the ten training-storm resamples: which storms the model has seen
  matters more than any modelling choice.

**Each headline number as a range** (kept alternatives × 1,000 storm resamples, 95%):

| Number | Headline | Storms resampled only | Choices changed only | Both |
|---|---|---|---|---|
| Hit rate | 66.0% | 54.7 to 75.0 | 62.6 to 70.1 | 55.4 to 76.0 |
| Error removed | 67.7% | 56.3 to 77.2 | 63.0 to 69.3 | 55.9 to 77.3 |
| 34 kt effect recovered (CATE) | 57% | 45 to 72 | 47 to 86 | 43 to 82 |
| 50 kt effect recovered | 50% | 40 to 63 | 45 to 74 | 39 to 73 |
| 64 kt effect recovered | 62% | 49 to 74 | 57 to 93 | 49 to 88 |

- For hit rate and error removed, **which storms are in the test** matters far more than our choices: adding
  the choices barely widens the range. 46 storms is the limit, not the model design.

## One lead worth a proper test

| Target | Hit rate | Error removed (change, 95% range) | Wind-zone effect recovered, 34 / 50 / 64 kt |
|---|---|---|---|
| log10(share + 0.001) (headline) | 66.0% | 67.7% | 57% / 50% / 62% |
| logit(share) | 64.4% | 69.3% (+1.6, −0.5 to +3.9) | 80% / 74% / 93% |
| share itself | 66.1% | 63.0% (−4.7, −10.4 to +0.3) | 86% / 73% / 86% |

- The CATE report found the model flattens the outage step at each wind zone. This table says **part of
  that comes from the log target**, which squeezes large outages together.
- The logit target keeps the log's accuracy on small outages and recovers much more of the step.
- It does not pass the project's rule (the range includes 0, and the hit rate is 1.6 points lower, which is
  within seed noise). It is one run. It should be tested with several seeds and a placebo before any claim.

## Which inputs matter (stable across all 42 XGBoost alternatives)

| Input | Share of the model's gain (headline) | Lowest to highest | In the top 10 |
|---|---|---|---|
| `ge_gust_max9` (forecast gust, 9-cell max) | 24.5% | 19.1 to 34.0 | 100% of runs |
| `h2_recent90` (outages in the last 90 days) | 10.1% | 6.1 to 18.0 | 100% |
| `rc_p34` (NHC's 34 kt wind probability) | 7.5% | 2.0 to 9.4 | 98% |
| `ge_gust_max` | 6.7% | 3.6 to 9.6 | 100% |
| `h2_quiet_mean` (outages on quiet days) | 6.7% | 3.9 to 8.5 | 100% |
| `g_signed_km` (side of the track) | 5.1% | 2.5 to 5.8 | 98% |
| `h2_mean_1y` | 5.0% | 2.5 to 6.3 | 100% |

- The forecast gust is the top input in every run. The story "forecast gusts first, then the county's own
  outage history, then position relative to the track" does not depend on our choices.
- Below about rank 8 the order shuffles from run to run, so it should not be interpreted.

## The 36 h model (Anthony's original export)

- The code reproduces `outage/predictions.parquet` exactly (57.2% hit, 62.8% error removed).
- 37 of 48 alternatives are kept. Error removed stays within 62.1 to 62.9% across seeds, settings and row
  order. Modelling the share directly loses 11.6 points and is screened out; so are random forest and extra
  trees (−1.8 points).
- Ranges with both sources: hit 44.1 to 69.1%, error removed 47.4 to 74.1%.
- Figure: `figures/stability_outage.png`. Tables: `results/*_outage.csv`.

## A reproducibility note found on the way

- The model's output depends on the **order of the training rows** (XGBoost samples rows by position).
  Sorting the training storms differently changed the 36 h hit rate from 57.2% to 55.8% with identical data.
  Anyone re-implementing the model must keep the table's row order.

## How to rerun

```
.venv/bin/python pcs/run.py L12_pc      # about 10 minutes; also: L6_pc, L12, outage
.venv/bin/python pcs/figure.py L12_pc
```
