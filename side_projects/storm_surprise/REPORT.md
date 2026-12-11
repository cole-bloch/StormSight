# Storm surprise: do Florida's outages improve South Carolina's forecast?

**No. Using the outages already seen in counties the storm has passed does not improve the 12 h forecast for
counties with no outage yet: hit rate stays at 64.7% (random 8.5%), and no version passed the pre-set rule at any
lead.**

All numbers are density-weighted (population per km²) unless marked otherwise. "Hit rate" = flag as many counties as
were truly severe (y > 0.2); share of flagged counties that really were. "Error removed" = 1 - (average miss) /
(average miss of a naive guess), threshold-free. Leave-one-storm-out over all 46 storms throughout.

## 1. What was tested (fixed before scoring, PLAN.md sections 4-5)

- **Lead:** per-county lead L = the forecast for a county is issued L hours before the storm centre is nearest to
  it. Decision leads 24, 18, 12 h (12 h primary); 6 h for information.
- **Fair set E_L:** counties the storm has not reached yet, not yet at peak, and with **less than 1% of customers
  out** at forecast time. This removes the "tracking, not forecasting" problem of version C. E_L keeps 80% of pairs at
  24 h, 75% at 18 h, 70% at 12 h, 61% at 6 h.
- **Storm surprise** (how the storm did vs our forecast in counties it already passed, at least 12 h earlier):
  S0 = old definition (average log ratio over all passed counties); S1 = only passed counties with >= 5% out or
  forecast (customer-weighted); S2 = total customers out vs total forecast in passed counties.
- **Variants:** U0/U1/U2 = simple update, log(forecast) += beta x surprise x n/(n+k), beta and k fitted on the
  training storms only; M = surprise (S1, S2, number passed) as XGBoost inputs; Mn = M + nearby passed counties'
  outage (information only). Reference = version B (same model, no outage data).
- **Rule:** adopt if, at 12 h or 24 h on E_L: error-removed gain 95% interval > 0; hit rate not down > 1 pt; gain
  positive in both 2016-19 and 2020-25; placebo (surprise values swapped in from other storms) gain interval includes
  0 and is < half the real gain.

## 2. Results on the fair set E_L

| lead | version | hit % | error removed % | change in error removed [95% CI] | storms better | placebo change | passes |
|---|---|---|---|---|---|---|---|
| 24 h | **B** | **69.1** (random 9.5) | 64.4 | | | | |
| 24 h | U0 | 69.1 | 63.3 | -1.05 [-2.10, -0.24] | 14/46 | -0.24 | no |
| 24 h | U1 | 68.3 | 63.6 | -0.74 [-1.29, -0.26] | 17/46 | -0.14 | no |
| 24 h | U2 | 68.1 | 63.3 | -1.03 [-1.90, -0.39] | 13/46 | -0.10 | no |
| 24 h | M | 68.6 | 64.4 | +0.03 [-0.44, +0.57] | 23/46 | -0.12 | no |
| 24 h | Mn (info) | 67.8 | 64.0 | -0.36 [-0.86, +0.17] | 20/46 | | no |
| 18 h | **B** | **64.9** (random 9.1) | 66.0 | | | | |
| 18 h | U0 | 65.4 | 64.9 | -1.07 [-2.12, -0.30] | 14/46 | -0.19 | no |
| 18 h | U1 | 66.1 | 65.2 | -0.81 [-1.53, -0.21] | 21/46 | -0.45 | no |
| 18 h | U2 | 65.1 | 64.9 | -1.02 [-2.25, -0.06] | 17/46 | -0.13 | no |
| 18 h | M | 64.4 | 66.0 | -0.00 [-0.35, +0.44] | 17/46 | -0.02 | no |
| 18 h | Mn (info) | 65.6 | 66.2 | +0.20 [-0.19, +0.73] | 27/46 | | no |
| 12 h | **B** | **64.7** (random 8.5) | 67.3 | | | | |
| 12 h | U0 | 61.6 | 65.2 | -2.12 [-4.86, -0.12] | 16/46 | -0.46 | no |
| 12 h | U1 | 62.2 | 65.9 | -1.38 [-3.04, -0.06] | 20/46 | -0.07 | no |
| 12 h | U2 | 61.0 | 64.7 | -2.64 [-5.61, -0.07] | 17/46 | -0.17 | no |
| 12 h | M | 66.8 | 67.2 | -0.16 [-0.74, +0.48] | 27/46 | -0.02 | no |
| 12 h | Mn (info) | 65.9 | 67.6 | +0.24 [-0.53, +1.26] | 23/46 | | no |
| 6 h | **B** | **60.9** (random 7.0) | 70.7 | | | | |
| 6 h | U0 | 57.5 | 69.6 | -1.11 [-2.35, -0.06] | 24/46 | -0.95 | no |
| 6 h | U1 | 58.6 | 68.5 | -2.26 [-4.61, -0.19] | 24/46 | +0.86 | no |
| 6 h | U2 | 62.4 | 69.9 | -0.81 [-3.14, +0.50] | 18/46 | +0.26 | no |
| 6 h | M | 61.3 | 70.4 | -0.29 [-1.30, +0.39] | 27/46 | +0.51 | no |
| 6 h | Mn (info) | 60.3 | 70.6 | -0.11 [-0.77, +0.46] | 27/46 | | no |

Pairs in E_L: 8,416 / 7,948 / 7,438 / 6,484 at 24 / 18 / 12 / 6 h; of these, only 2,167 / 2,866 / 3,356 / 3,617 have
any passed county (the only pairs an update can change). On that subset the picture is the same or worse: simple
updates lose 1-4 pts of error removed (all intervals below 0); M and Mn are within +-0.5 (all intervals include 0).
Full numbers incl. year halves and placebo intervals: `results/summary.csv`. Version C (observed outages as model
inputs) on E_L, for comparison: +0.15 / +0.27 / -0.37 at 24 / 12 / 6 h, intervals include 0 (its gain came only from
counties already losing power, as found before).

![fair set vs lead](figures/fair_set_vs_lead.png)

**5 variants x 4 leads were tried, so one false pass was possible; none passed.** No variant even met rules 1-3, so
the placebo rule never decided anything.

## 3. Why the simple update fails (diagnostics, `why.py`, `results/fit_U*_L*.csv`)

- **One storm sets the direction.** Almost every training set that contains Sally (AL092020) picks beta = -0.5 (the
  edge of the grid: "lower the forecast when passed counties were hit harder"); this holds for U0 and U2 at all leads
  and for U1 at 24/18 h. The one fold that holds Sally out picks beta = +0.1 to +1.1 at 24-12 h (Cole's expected
  direction), and that fold is where most of the damage happens: Sally then gets the wrong-sign update. Applied to
  other storms (at 24 h: Michael AL142018, AL052021, AL032025), Sally's beta hurts them too.
- **Even with hindsight the best update is ~0.** Fitting beta on all 46 storms at once, the best value is between
  -0.2 and +0.2 at 12 and 6 h under every error measure (density-weighted, unweighted, log scale). The storm-average
  link is real (storm-level r about +0.28 at 12 h for S1/S2) but too weak next to county-to-county noise to move
  single-county forecasts usefully.
- **Little to gain anyway:** only 7-11% of the model's log-error variance is storm-wide, the rest is county-level.

## 4. Helene check (North Carolina, `results/helene_nc.csv`)

| lead | NC pairs in E_L | with any passed county | mean forecast | mean truth | MAE B | MAE M |
|---|---|---|---|---|---|---|
| 24 h | 22 | 0 | 17% | 50% | 0.35 | 0.34 |
| 12 h | 15 | 0 | 14% | 50% | 0.35 | 0.38 |

Helene moved so fast that when NC's 24 h and 12 h forecasts were issued, no Florida county was yet 12 h behind the
storm, so **no surprise signal existed for NC**. The simple updates leave NC unchanged; M is not better. B
under-forecasts NC by ~3x; the storm surprise cannot fix that under the 12 h "passed" rule.

## 5. Gust-filled table (model_fixes fix 3, information, 12 h)

| comparison (12 h, fair set E_L) | hit % | error removed % | change in error removed [95% CI] | storms better |
|---|---|---|---|---|
| B with gusts filled vs plain B | 64.7 -> **66.9** (random 8.5) | 67.3 -> 69.2 | +1.90 [-0.24, +5.19] | 22/46 |
| M vs B, both with gusts filled | 66.9 -> 66.9 | 69.2 -> 69.1 | -0.10 [-0.61, +0.29] (placebo -0.05) | 26/46 |

Same conclusion with gusts filled: the storm surprise adds nothing. Filling gusts itself helps B on the fair set
(+2.2 pts hit, +1.9 pts error removed, interval just touches 0), consistent with model_fixes fix 3.
(`results/summary_gust.csv`; B and nested B were refitted on `model_fixes/data/table_L12_pc.parquet`.)

## 6. The fair headline numbers for the project

Version B (no outage data used), scored only on counties with no outage yet (E_L):

| per-county lead | hit % (random) | error removed % | share of severe counties excluded (already >= 1% out or passed) |
|---|---|---|---|
| 24 h | **69.1** (9.5) | 64.4 | 19% |
| 18 h | 64.9 (9.1) | 66.0 | 26% |
| 12 h | 64.7 (8.5) | 67.3 | 35% |
| 6 h | 60.9 (7.0) | 70.7 | 51% |

For comparison on ALL pairs (random 8.7%): A, storm-level 36 h = 56.7% (59.9% with gusts filled) for crew staging;
B per-county 24 h = 68.0%, 12 h = 65.9%, 6 h = 66.8%. No outage-based variant beats B on the fair set.

**Recommended number to quote: 69.1% (random 9.5%)** = version B, forecast issued 24 h before the storm reaches each
county, scored on counties with no outage yet. It gives crews a full day, uses no outage data, and keeps 81% of the
severe counties in the test. Hit rates on different sets have different random baselines, so always quote the
baseline next to it. Note: the fair-set hit rate drops toward 6 h because the set loses its easier severe counties
(they are already out), not because the forecast gets worse.

## 7. Limits

- Storm-wide error is only 7-11% of the model's error, so even a perfect storm-wide correction gains little.
- Few passed counties at long leads: at 24 h only 26% of E_L pairs have any passed county (many storms are over
  within a day); "passed" needs the centre nearest >= 12 h before the forecast.
- S1 and S2 were defined after looking at these 46 storms (multiple testing); they still failed.
- The PLAN's storm-level r table (section 1) did not reproduce within 0.01: the inline script that made it is gone.
  With the same storm filter (storms with at least one big passed county) the storm counts match exactly
  (23/32/32/34) and r agrees in sign and size (S1/S2 +0.25 to +0.36 at 12/6/3 h, about 0 at 24 h; max difference
  0.11). The checks that guard the harness are exact: S0 = short_lead's surprise (diff 1e-7), short_lead's beta/k
  fits reproduce in 46/46 folds, nested fits match to 0 (`results/check.txt`).
- The beta grid is -0.5..1.5 (pre-set); most simple-update fits sit at -0.5, but that direction is Sally-driven and
  already hurts, so a wider grid would only make it worse.

## 8. Possible next step (not tested; would need its own pre-set rule)

Without Sally the simple-update fits point the expected way (beta +0.1 to +1.1 at 24-12 h). A fit that caps each storm's
influence (e.g. every storm counts equally in the beta/k loss, or the median over storms) might give a stable
positive beta. Expect a small gain at best (section 3).

## 9. How to rerun (from the repo root, ~15 min on 8 cores)

    .venv/bin/python storm_surprise/check.py      > storm_surprise/results/check.txt     # step 2 checks
    .venv/bin/python storm_surprise/prep18.py                                            # 18 h replay + nested B (~8 min)
    .venv/bin/python storm_surprise/run.py                                               # U0-U2, M, Mn + placebos, 4 leads
    .venv/bin/python storm_surprise/evaluate.py                                          # results/summary.csv
    .venv/bin/python storm_surprise/helene.py     > storm_surprise/results/helene.txt
    .venv/bin/python storm_surprise/context.py    > storm_surprise/results/context.txt
    .venv/bin/python storm_surprise/why.py        > storm_surprise/results/why.txt
    .venv/bin/python storm_surprise/gust.py --variant M                                  # ~10 min
    .venv/bin/python storm_surprise/figure.py

Code: `harness.py` (loaders, E_L, S0/S1/S2, beta/k fit, U and M runners, placebo, scoring). Nothing outside
`storm_surprise/` is written.
