# U-Net storm outlines as inputs of the outage model: add test and swap test

**Add test.** Adding the U-Net's 11 outline inputs to the 12 h headline model changes density-weighted error
removed from 67.7% to 67.4% (−0.4 points, 95% range −1.4 to +0.8; a simple guess removes 0%) and the hit rate
from 66.0% to 63.7% (random 8.7%): **the outlines do not help, and they are not kept.**

**Swap test.** Taking NHC's five "storm right now" inputs out of the headline model does not hurt it (error
removed 68.1%, +0.3 points, range −0.8 to +1.6), so **there was no lost information for the U-Net to win
back**; with the U-Net in their place the model scores 67.7% error removed and 62.6% hit.

![Add and swap tests](figures/unet_tests.png)

## What was run

- Model: best XGBoost + gust fill, forecast made 12 h before the storm reaches each county ("B 12 h").
- Each storm predicted by a model trained on the other 45 (46 storms, 10,567 storm-county pairs).
- Every number is compared with the headline run on the same table (FULL), with a 95% range from resampling
  storms 1,000 times. Scoring code is `model_fixes/common.py`, unchanged.
- U-Net inputs: for each county, the latest U-Net frame at least 1 h older than the forecast; blank if that
  frame is more than 6 h old.
  - **Storm state (7):** radius of the 34, 50 and 64 kt rings and of the rain shield, 12 h change of the 34
    and 64 kt rings, age of the frame.
  - **County position (4):** how far inside each ring the county falls along NHC's forecast track; distance
    to the U-Net's storm centre.
- Every storm's frames come from a U-Net that never saw that storm.

## Add test

| Variant | Inputs added | Hit rate | Error removed | Change in hit (95% range) | Change in error removed (95% range) | Storms better |
|---|---|---|---|---|---|---|
| **FULL** (headline) | | 66.0% | 67.7% | | | |
| **ADD** | 11 U-Net | 63.7% | 67.4% | −2.2 (−7.0 to +1.2) | −0.4 (−1.4 to +0.8) | 29 of 46 |
| ADD-STATE | 7 storm-state only | 66.5% | 67.7% | +0.5 (−2.1 to +6.9) | 0.0 (−0.7 to +0.7) | 28 of 46 |
| ADD-placebo | another storm's outlines | 67.7% | 67.5% | +1.8 (−2.6 to +6.8) | −0.3 (−1.1 to +0.5) | 19 of 46 |

- The real outlines and another storm's outlines do the same thing to error removed (−0.4 vs −0.3). The
  model gets nothing storm-specific from them.
- ADD helps 2016-19 storms (+0.7) and hurts 2020-25 storms (−0.8): the sign is not consistent.

**Seed check (added after the run; not in the plan).** The stability check in `pcs/` showed the hit rate
moves 2 to 3 points with XGBoost's random seed alone. So FULL and ADD were rerun with seeds 0 to 9
(`seeds.py`):

| Variant | Hit rate, mean (lowest to highest) | Change in hit vs FULL, same seed | Seeds with higher hit | Change in error removed | Seeds with higher error removed |
|---|---|---|---|---|---|
| FULL | 66.2% (64.7 to 67.4) | | | | |
| ADD | 64.0% (62.1 to 65.5) | −2.1 (−4.9 to −0.3) | 0 of 10 | −0.4 (−1.2 to +0.2) | 1 of 10 |
| ADD-STATE | 65.4% (62.9 to 66.9) | −0.8 (−3.2 to +0.5) | 3 of 10 | −0.1 (−0.4 to +0.4) | 4 of 10 |

- ADD is lower than FULL on hit rate with every one of the ten seeds. The result is not seed luck.
- ADD-STATE is neutral: the four county-position inputs are what costs hit rate.

## Decision (rules set in the plan before running)

| Rule | Needs | Result |
|---|---|---|
| **Keep ("do no harm")** | upper end of the error-removed range ≥ 0, and hit not down by more than 1 point | Range reaches +0.8: met. Hit is down 2.2 points: **not met. Not kept.** |
| **"The U-Net helps"** (standard rule, with placebo) | range entirely above 0, hit not down more than 1, same sign in both halves, placebo under half the gain | **No** (fails all four) |

- The keep rule is looser than the rule used for every other change in this project. It was set that way
  because the course requires the deep-learning piece. Even under the looser rule the outlines are not kept.
- The headline stays FULL. No real-time rerun was needed.
- The 7 storm-state inputs alone (ADD-STATE) would meet the looser rule on the planned run (hit +0.5, error
  removed 0.0), but the plan's decision was about ADD, and over ten seeds ADD-STATE is slightly below FULL.
  It adds nothing, so it is not adopted.

## Swap test

NHC's five "storm right now" inputs: current maximum wind, current central pressure, and NHC's 34 / 50 / 64 kt
wind probabilities at the county.

| Variant | What it has | Hit rate | Error removed | Change in error removed vs FULL (95% range) |
|---|---|---|---|---|
| FULL | everything | 66.0% | 67.7% | |
| DROP | without NHC's 5 | 64.2% | 68.1% | +0.3 (−0.8 to +1.6) |
| **SWAP** | DROP + 11 U-Net | 62.6% | 67.7% | −0.1 (−1.4 to +1.4) |
| SWAP-placebo | DROP + another storm's outlines | 65.1% | 68.2% | +0.5 (−0.8 to +1.8) |
| NOAA-SWAP (not a forecast) | DROP + NOAA's recorded rings | 64.9% | 68.4% | +0.7 (−0.1 to +1.8) |

- **FULL − DROP = −0.3 points of error removed (−1.6 to +0.8); hit +1.8 (−6.8 to +6.3).** The model does not
  measurably need NHC's five inputs: the gust forecast and the track geometry already carry that
  information. The plan says to report "share recovered" only when FULL − DROP is clearly positive. It is
  not, so no recovery figure is given (the computed ratio is meaningless: 116%, range −1,079 to +1,089).
- Direct comparisons:
  - SWAP vs DROP: error removed −0.4 (−1.9 to +0.9), hit −1.6.
  - SWAP vs NOAA-SWAP: error removed −0.7 (−1.8 to +0.3), hit −2.3.
  - NOAA-SWAP vs DROP: error removed +0.3 (−0.9 to +1.7). Even NOAA's own recorded rings add nothing clear.
- Ten seeds: DROP averages 65.5% hit / 68.1% error removed; SWAP 63.7% / 67.4%. SWAP has lower error removed
  than FULL in 9 of 10 seeds.
- **Reading:** ring sizes, from the U-Net or from NOAA, are not something this outage model is missing.

## For information only: other leads

| Table | FULL (hit / error removed) | ADD: change in hit, error removed (95% range) | SWAP: change in hit, error removed (95% range) |
|---|---|---|---|
| B 6 h | 65.9% / 69.2% | +2.6, +0.1 (−1.1 to +1.4) | +2.2, −0.4 (−2.1 to +1.3) |
| A 12 h (before landfall) | 67.1% / 66.6% | −1.0, −0.7 (−1.7 to +0.1) | −2.1, −0.7 (−2.1 to +0.4) |

- Same picture: nothing clearly different from zero.

## Extra, not in the plan: the U-Net's maps at each county

The plan notes that an equivalent radius ignores the rings' shape and that the saved maps were not on Cole's
laptop. They are on Anthony's machine, so three more inputs were tried: the U-Net's 34 / 50 / 64 kt
probability at the county's own pixel.

| Variant | Hit rate | Error removed | Change in error removed (95% range) |
|---|---|---|---|
| ADD-MAP (ADD + 3 map inputs) | 66.5% | 67.4% | −0.3 (−1.5 to +0.9) |
| SWAP-MAP (SWAP + 3 map inputs) | 62.9% | 67.5% | −0.2 (−1.4 to +1.0) |

- Shape does not rescue it. This was decided after seeing the plan's results, so it is exploratory.

## Checks

| Check | Result |
|---|---|
| 1. FULL reproduces the headline | Identical to this machine's `pred_best_B12.parquet` (largest difference 0). **Not identical to the committed 66.51% / 68.09%: here 65.95% / 67.75%.** See below. |
| 2. Rows and coverage | 10,567 rows, one per storm-county. Every pair has a frame; 88.2% have one at most 6 h old (median age 2 h), as the plan measured. |
| 3. No look-ahead | Every frame is at least 1 h older than the forecast (asserted in code). |
| 4. Held-out U-Net | All 46 storms are in `folds.csv`. |
| 5. Ring sanity | U-Net vs NOAA 34 kt radius: rank correlation 0.59 over 1,420 frames. |
| 6. Same seed, same result | ADD run twice: identical. |

**Why FULL is not 66.5% / 68.1% to the digit.** The tables and caches are not in git, so they were rebuilt
here from Cole's code (`short_lead/phase0.py`, `curve.py`, `model_fixes/fix3_gefs.py`).

- Storm-wide tables: 7 of 9 leads match the committed curve to every digit, and A 12 h + gust fill matches
  `best_short.csv` exactly (67.08% / 66.57%).
- Per-county tables: 72, 48 and 36 h match exactly; 24 h and shorter differ slightly (12 h hit before the
  gust fill: 65.59% here vs 65.93% committed).
- One cause was found and fixed: the soil-moisture reader silently uses an earlier hour when a download
  fails, and three downloads had failed while this machine slept. After the fix, every soil value here was
  verified against a fresh download of the exact hour.
- The remaining gap was not traced. A likely cause is the same silent fallback on a different day, on
  either machine. It is 0.3 to 0.6 points, far inside every range in this report.
- Every comparison here is paired against the FULL run on the same table, so the conclusions do not depend
  on it.

## Caveats

- **The U-Net never sees outages**, so it cannot leak the answer. Training storms' U-Net inputs come from
  U-Nets that saw the held-out storm's satellite pictures and NOAA rings, but never its outages.
- **Small uses of NOAA information:** the tracker is given NOAA's position once, at the first frame; ring
  areas are measured inside a 1,000 km circle around NOAA's position. In real time NHC's advisory gives the
  position, so this is minor.
- **Rings are asymmetric;** an equivalent radius ignores shape. The map inputs above address this and did
  not help.
- **Frames end 36 h after landfall,** so some inland counties of 9 storms have no recent frame (11.8% of
  pairs are blank).
- **The U-Net draws the 34 kt zone too large** after landfall: about twice NOAA's area (see `cate/REPORT.md`).
- A null result here is about this outage model, which already has forecast gusts at every county. It does
  not say the U-Net's outlines are wrong.

## How to rerun

```
.venv/bin/python unet_features/uf.py        # builds the inputs and prints checks 2-5 (under 30 s)
.venv/bin/python unet_features/run.py       # all variants, about 4 minutes -> results/summary.csv, checks.txt
.venv/bin/python unet_features/seeds.py     # ten-seed check, about 5 minutes -> results/seeds.csv
.venv/bin/python unet_features/figure.py    # figures/unet_tests.png
```

- Needs `model_fixes/data/table_L12_pc.parquet` and the tracks (rebuild with `short_lead/` and
  `model_fixes/fix3_gefs.py`), and `data/processed/boundary/metrics_v4.parquet`, `labels.parquet`,
  `folds.csv`.
- The map inputs need the saved U-Net maps in `data/processed/boundary/pred_v4/`; without them those two
  variants are skipped.
- Nothing here runs the U-Net or loads PyTorch.
