# CATE score with wind thresholds (34 / 50 / 64 kt)

**Headline.** Counties inside NOAA's 34 kt wind zone really lose power for 9.5 more customers per 100 than
counties outside it (density-weighted). The 12 h headline model forecasts a 5.4-point jump for the same
counties, so it **recovers 57% of the real 34 kt effect** (50% at 50 kt, 62% at 64 kt). A model that knew
nothing about the zones would recover 0%; a perfect one 100%.

![CATE by wind zone](figures/cate_model.png)

## What the score is

- It comes from the MorphGen paper (section 4): take a "treatment", measure the average change it causes in
  the real data, measure the same change in the model's output, and subtract. Zero is perfect.
- Here the treatment is **being inside a wind zone**:
  - treated = the county centre was inside NOAA's ≥ 34, ≥ 50 or ≥ 64 kt wind zone at any hour of the storm
    (NOAA's recorded four-quadrant wind radii, from 72 h before landfall to the end of the outage window)
  - control = same storms, counties never inside the 34 kt zone
- Outcome = peak share of customers out, in points (customers per 100).
- **Real effect** = treated average minus control average, on real outages.
  **Model effect** = the same, on the model's held-out forecasts.
  **CATE score** = model effect minus real effect. **Recovered** = model effect / real effect.
- We used 64 kt, not 69: 64 kt (hurricane force) is NOAA's threshold and the one the U-Net draws.
- These are differences between groups of counties, not proof that wind alone causes them. Two checks on
  that are in the tables: comparing only within the same storm, and adjusting for the county's own
  characteristics (a model fit on control counties of other storms). All three give the same picture.

## Results: the 12 h headline model

Density-weighted, all 46 storms, 10,567 storm-county pairs. Ranges are 95%, from resampling storms 1,000 times.

| Zone | Counties in zone | Real effect | Model effect | CATE score (95% range) | Recovered |
|---|---|---|---|---|---|
| ≥ 34 kt | 4,040 | +9.5 | +5.4 | −4.1 (−7.4 to −1.7) | 57% |
| ≥ 50 kt | 829 | +26.3 | +13.1 | −13.2 (−24.5 to −9.7) | 50% |
| ≥ 64 kt | 163 | +66.7 | +41.7 | −25.0 (−35.3 to −15.9) | 62% |

- The score is negative at every threshold and no range includes zero: **the model flattens the step at the
  edge of every wind zone.** It gets the direction and the ordering right (64 > 50 > 34) but under-forecasts
  the size.
- Counting every county equally, it recovers more: 66% / 63% / 76%.
- Same picture within the same storm (58% / 56% / 77%) and after adjusting for county characteristics
  (57% / 50% / 62%).

**Where it is worst and best** (density-weighted, recovered at 34 / 50 / 64 kt):

| Group | 34 kt | 50 kt | 64 kt |
|---|---|---|---|
| Rural third | 69% | 71% | 84% |
| Middle third | 66% | 61% | 70% |
| Dense third | 55% | 48% | 61% |
| Coastal (≤ 50 km) | 52% | 46% | 58% |
| Inland (> 50 km) | 66% | 66% | 85% |
| 2016-19 storms | 45% | 52% | 68% |
| 2020-25 storms | 62% | 49% | 58% |

- The gap is largest in **dense and coastal counties**, which is where most customers are.

## It is not the track forecast

| Version of the 12 h model | 34 kt | 50 kt | 64 kt |
|---|---|---|---|
| Headline (200 simulated tracks) | 57% | 50% | 62% |
| One NHC track | 59% | 52% | 64% |
| Given the real track (not a forecast) | 60% | 53% | 66% |

- Even with the true track the model recovers only 3-4 points more. The flattening comes from the outage
  model itself (it pulls big outages toward the average), not from uncertainty about where the storm goes.

## More lead time means less recovered

Storm-wide lead, no gust fill (right panel of the figure):

| Lead | 72 h | 48 h | 36 h | 24 h | 18 h | 12 h | 9 h | 6 h | 3 h |
|---|---|---|---|---|---|---|---|---|---|
| 34 kt | 22% | 29% | 36% | 40% | 41% | 44% | 45% | 48% | 51% |
| 50 kt | 19% | 26% | 32% | 35% | 39% | 39% | 40% | 41% | 42% |
| 64 kt | 27% | 40% | 55% | 56% | 62% | 60% | 64% | 57% | 62% |

- Per-county lead and the gust fill both help: at 12 h, 44% → 48% (gust fill) → 57% (per-county lead too).
- The original 36 h model recovers 35% / 32% / 57%.

## The U-Net's zones, scored the same way

Here the "model" is the U-Net's drawing of each zone, and the outcome is the real outage.

![U-Net zones](figures/cate_unet.png)

| Zone | Counties in NOAA zone | Counties in U-Net zone | Real effect, NOAA zone | Real effect, U-Net zone | Recovered |
|---|---|---|---|---|---|
| ≥ 34 kt | 3,562 | 7,095 | +11.3 | +6.8 | 60% |
| ≥ 50 kt | 684 | 2,278 | +25.9 | +20.1 | 78% |
| ≥ 64 kt | 124 | 544 | +62.4 | +58.0 | 93% |

- NOAA's zones here are taken at the same times as the U-Net frames, so the comparison is fair.
- The U-Net's 64 kt zone separates outages almost as well as NOAA's. Its 34 kt zone is about twice as large
  as NOAA's (it finds 98% of NOAA's counties, but only half of what it marks is in NOAA's zone), which
  dilutes the effect.

## Doubly robust estimate (`dr.py`)

A proper causal-inference estimator (AIPW): one model for the chance a county like this is inside the zone, one for
the outage expected in and out of it, both fitted on other storms. It is right if either model is right.

| Zone | Plain difference | Doubly robust, county characteristics | + storm strength, soil, lead time |
|---|---|---|---|
| ≥ 34 kt | +9.5 | +8.8 (+4.9 to +13.9) | +8.6 (+5.0 to +13.3) |
| ≥ 50 kt | +26.3 | +18.9 (−5.5 to +45.7) | +7.7 (−23.1 to +32.5) |
| ≥ 64 kt | +66.7 | not reliable | not reliable |

- **34 kt: the effect holds.** After adjustment, being inside the 34 kt zone still means about 9 more customers
  out per 100. County make-up and storm strength explain almost none of the plain difference.
- **50 and 64 kt: no reliable estimate.** Too few counties are inside these zones (829 and 163), and they are too
  unlike the control counties: 41% to 87% of pairs have a chance of being in the zone below 2% or above 98%. The
  method needs comparable counties on both sides, and they are not there. The plain differences stay the best
  available numbers, as associations.
- Share of the 34 kt effect the 12 h models reproduce, estimated the same way: headline 52%, recommended model
  (`best_model/`) 69%, recommended + U-Net 73%; ranges are wide (33 to 119).
- Still not proof that wind alone causes it: rain and surge inside the zone are not measured separately.

## What this means

- The CATE score is a different test from hit rate or error removed: it asks whether the model reproduces
  the **step** in outages at each wind threshold. It reproduces roughly half to two thirds of it.
- It points at the same weakness the other reports found (big outages are pulled toward the average), and
  locates it: dense, coastal counties inside the 50 kt zone.
- It is now a standing check. Any new model can be scored with `cate/score.py`; a better model should move
  "recovered" toward 100% at all three thresholds.

## Limits

- 163 county-storm pairs from 24 storms are inside the 64 kt zone; its ranges are wide.
- NOAA's wind radii are the largest extent in each quadrant, so the zones are generous.
- Group differences are not causal effects: counties inside the zones also get more rain and surge.
- The tables were rebuilt on this machine from Cole's code. The 12 h headline scores 65.95% hit / 67.75%
  error removed here against the committed 66.51% / 68.09% (see `unet_features/REPORT.md` for why).

## How to rerun

```
.venv/bin/python cate/exposure.py <folder with the U-Net maps, pred_v4>   # which counties are in which zone
.venv/bin/python cate/extra_preds.py L12_pc                               # real-track and one-track versions
.venv/bin/python cate/score.py                                            # results/cate_scores.csv, cate_unet.csv
.venv/bin/python cate/figure.py
.venv/bin/python cate/dr.py                                               # doubly robust estimate (needs best_model/results)
```
