# Short-lead forecasting: accuracy down to 3 h before landfall

Built 2026-12-03/04 from `short_lead/PLAN.md`. Model: the project's best XGBoost (Anthony's
`outage/best_xgboost.py`: true-track training, 200 simulated tracks, GEFS gusts, outage history), unchanged.
Scoring: leave-one-storm-out over all 46 storms (10,567 county-storm pairs, 1,739 severe).
**"Hit rate" below is density-weighted** (weight = `pop_density_per_km2`); random guess = **8.7%**.

## 1. Headline

| Version | 72 h | 48 h | 36 h | 24 h | 18 h | 12 h | 9 h | 6 h | 3 h |
|---|---|---|---|---|---|---|---|---|---|
| **A** storm lead (one forecast per storm) | 49.1 | 53.2 | 56.7 | 62.6 | 66.1 | 63.5 | 65.2 | 65.1 | 66.4 |
| **B** per-county lead (2a) | 53.4 | 56.7 | 60.9 | 68.0 | 65.4 | 65.9 | 66.9 | 66.8 | 66.7 |
| **C** per-county lead + outages already observed (2b) | | | | 69.8 | | 67.0 | | 70.7 | **71.8** |
| Error removed, A / B / C (%) | 59 / 60 | 61 / 63 | 63 / 64 | 64 / 66 / 67 | 65 / 66 | 66 / 67 / 69 | 66 / 67 | 66 / 67 / 70 | 66 / 68 / 70 |

- Today's report number is **A at 36 h: 57.2%** with Anthony's saved tracks (56.7% with a new draw of the 200
  simulated tracks; that ±0.5 pt is Monte Carlo noise).
- Not honest ceiling, same model given the **real track** (36 h inputs): **62.4%** density-weighted (61.6% unweighted,
  as Anthony found). Real track + real weather (HRRR analysis): 70.6% unweighted (Anthony; not recomputed).
- Main figure: `figures/accuracy_vs_notice.png` (x = median real notice per county, so A and B sit on one fair axis).

## 2. Did we reach 60%? (Cole's target: 57% -> 60%+)

- **At the same real notice as today (≈50 h from forecast to the storm reaching each county): no.** Per-county lead
  at matched notice is −2 to +1 pts vs the storm lead (noise; `results/notice_matched.csv`). Nothing new beats 57% by
  3 pts at that notice.
- **Anywhere on the curve: yes.** Every version passes 60% once the median real notice is ≤ ~37 h
  (A at 24 h = 62.6%). The highest honest number is **71.8% (C at a 3 h per-county lead)**.
- So the gain comes from **forecasting closer to the storm**, plus a smaller, real gain from **observed outages**.

## 3. The reframe (one paragraph)

The goal is prediction accuracy at every lead time, not only at the one lead crews need for staging. The curve above
is that answer: accuracy climbs from 49% at 72 h to about 65% by 18 h, and is then flat down to 3 h for the storm
lead, so most of what a short-lead forecast can gain is already in hand ~18–24 h out. Below that, the only thing that
still helped was looking at what the storm had already done (outages already reported), which takes the per-county
forecast from ~67% to ~70–72%.

## 4. What helped, what did not

| Idea | Result |
|---|---|
| Shorter lead (A) | **Helps a lot**: +9.6 pts at 3 h vs 36 h [95%: +2.5, +18.8]; gains are significant from 18 h on |
| Past track in front of the forecast (needed ≤ 18 h) | Required for honesty; **changes nothing at 24 h** (0 past points; hit −0.03 [−0.70, +0.63]) |
| Per-county lead (B), same nominal lead | +3.5 to +5.4 pts at ≥ 24 h (all CIs include 0), but this is mostly **shorter real notice** for inland counties |
| Per-county lead, notice-matched | **No gain** (−3.5 to +3.5, noise). Confirms Anthony's caution (REPORT §7.11) |
| B vs A at 24 h without Helene | +5.4 pts with Helene, **+1.2 without**: Helene drives most of it |
| HRRR forecast gusts (Phase 3) | **Dropped at every lead** (pre-set keep rule failed everywhere; no CI above 0). The 6-hourly long runs help 2020–25 storms (+2 pts error removed) but hurt 2016–19 (−3) |
| Fresher GEFS (all four daily runs, 2021+) | **No effect** (−3 to +3 pts, every CI includes 0) |
| Observed outages, simple storm-wide update (log pred += β·S) | **No gain**: β fitted to 0 in ≥ 45 of 46 folds at every lead. The storm "surprise" from passed counties has ~0 correlation with the errors still ahead (r = 0.03) |
| Observed outages as model inputs (C) | **Helps modestly** (next section) |

## 5. Version C: outages already observed (2b)

Inputs added at each county's issue time t_c (all from EAGLE-I rows ≤ t_c − 1 h; "passed" = closest approach of the
operational track ≥ 12 h before t_c, fixed beforehand from the peak-lag check: 77% of severe counties peak within 12 h
of closest approach): storm surprise so far, number of passed counties, the county's own outage so far, nearby passed
counties' outage. Surprise values for training storms come from nested folds (models that never saw either storm).

Fair test = counties **not yet passed and not yet peaked** at their issue time (slide: `figures/slide_observed.png`):

| Per-county lead | 24 h | 12 h | 6 h | 3 h |
|---|---|---|---|---|
| Hit rate B -> C | 69.2 -> 71.2 | 67.8 -> 68.5 | 68.4 -> 70.4 | 68.8 -> 71.5 |
| Difference [95%] | +2.0 [−1.7, +3.9] | +0.8 [−3.4, +4.3] | +2.0 [−3.8, +5.4] | +2.7 [−4.2, +7.6] |
| Error removed difference [95%] | **+0.5 [+0.0, +1.1]** | +0.8 [−0.2, +2.0] | **+2.0 [+0.0, +5.0]** | +0.4 [−1.8, +2.6] |
| ρ (unweighted) B -> C | 0.60 -> 0.62 | 0.62 -> 0.65 | 0.62 -> 0.67 | 0.62 -> 0.67 |
| Storms improved (all pairs) | 32/46 | 33 | 35 | 37 |

- The signal is mostly the **county's own early outage** (outer bands already there), not the storm-wide surprise.
  Examples (6 h per-county lead, true value 1.0): Robertson, KY (Helene) 0.17 -> **0.76**; Volusia, FL (Ian) 0.27 -> 0.40.
- **Helene's North Carolina counties do not benefit.** Helene crossed FL -> NC in ~12 h, so at NC's issue time FL had
  not "passed" by the 12 h rule; and with a 6 h rule (sensitivity only) NC sees 8–23 passed counties but its errors do
  not change (mean abs error ≈ 0.40 both), because FL's outages were not worse than predicted (surprise ≈ −0.1). The
  NC disaster (rain, terrain) was not foreshadowed by FL outages. `results/observed_margin_sensitivity.csv`
- Without Helene, C still beats B (error removed +0.5 to +2.4; at 6 h [+0.35, +5.2]).

**Helene, Ian and Michael individually** (density-weighted hit rate B -> C, not-passed-and-not-peaked counties;
one storm each, so these are noisy; `results/cases_summary.csv`, county rows in `results/cases.csv`):

| Storm (severe counties) | 24 h | 12 h | 6 h | 3 h |
|---|---|---|---|---|
| Helene 2024 (247) | 75.9 -> 79.3 | 70.9 -> 73.8 | 73.5 -> 79.2 | 82.1 -> 79.4 |
| Ian 2022 (45–59) | 73.0 -> 73.4 | 76.9 -> 74.2 | 77.2 -> 80.1 | 77.2 -> 79.1 |
| Michael 2018 (175) | 70.7 -> 73.1 | 55.3 -> 61.0 | 67.8 -> 65.7 | 65.2 -> 63.6 |

- Helene: C ranks the severe counties better at 24–6 h, but its error is slightly worse at 6 and 3 h (mean abs
  error 0.130 -> 0.142 at 6 h) because it cuts some SC counties that the storm had not reached yet
  (Anderson, SC 0.91 -> 0.38, true 1.0).
- Ian: error is lower at 12 h and 6 h (0.139 -> 0.126, 0.161 -> 0.141). Example: Carroll, VA (true 0.61), 0.08 -> 0.53
  at 6 h, from its own early outage (32% already out).
- Michael: it moved fast, so almost nothing had passed at the 24 h lead. The biggest gain is at 12 h (+5.7 pts); 6 h
  and 3 h are slightly worse. Examples: Gulf, FL (true 1.0) 0.64 -> 0.98 at 6 h; Hyde, NC (true 1.0) 0.27 -> 0.06 at
  3 h (worse).

## 6. Second table: unweighted (for comparison with Anthony)

| Version / lead | hit (unweighted, random 16.5%) | ρ | AUC | Anthony |
|---|---|---|---|---|
| A 72 / 48 / 36 / 24 / 12 h | 47.2 / 50.5 / 55.1 / 58.0 / 63.1 | .525 / .542 / .569 / .583 / .606 | .805 / .833 / .855 / .871 / .896 | 47.2 / 50.8 / 55.4 / 58.0 / 63.3 |
| A 18 / 9 / 6 / 3 h | 61.5 / 64.4 / 65.2 / 64.2 | .597 / .608 / .605 / .609 | .893 / .894 / .892 / .890 | new |
| B 36 h | 58.4 | .582 | .878 | 57.9 (C+GE+H2:RCT-MC) |
| B 24 / 12 / 6 / 3 h | 63.8 / 65.6 / 66.9 / 66.5 | .592 / .604 / .607 / .609 | .890 / .897 / .903 / .903 | new |
| C 24 / 12 / 6 / 3 h | 65.2 / 67.6 / 68.5 / 69.8 | .637 / .670 / .694 / .703 | .901 / .903 / .911 / .913 | new |

## 7. Label subsets and real leads

- **Already peaked at issue time** (PLAN §4.3): scores on pairs not yet peaked are within ~1 pt of all pairs
  (A 3 h: 67.1% vs 66.4%; B 3 h: 68.8% vs 66.7%). `results/curve_A.csv`, `curve_B.csv` (subset column).
- **Real lead**: NHC's 3-hourly intermediate ("A") advisories are already in Anthony's advisory list, so lead L means
  the latest advisory issued ≥ L h before landfall: median real storm lead 72, 48, 36.5, 25, 19, 13, 10, 7, **4 h**
  (not 3–9 h as PLAN feared).
- Median real notice per county (hours from forecast to the storm's actual closest approach; analysis only):
  A 84 -> 16 h; B 67 -> 5 h (`results/notice.csv`).
- Counties reached > 12 h after landfall: B beats A at 36 h (+11.9 [+1.2, +24.9]); at ≤ 18 h, B is not better there.

## 8. Phase 1 checks (all passed) and deviations

- `score.py` reproduces 57.2% / 55.4% / ρ 0.5697 / AUC 0.856; the rebuilt 36 h columns equal `outage/table.parquet`
  exactly; tracks equal `outage/simulated_tracks.npz` exactly once Anthony's random-number order is replayed
  (`results/phase1_checks.txt`, `check_tracks36.py`).
- Two hidden details found: Anthony's HRRR grid came from a 2016 file (≈70 m different from newer files; changes soil
  moisture per county), and his 36 h tracks consumed one extra random draw per storm. Both reproduced.
- Deviations: new leads use Anthony's `e21.py` random order (no extra draw); per-county soil moisture is read at each
  county's own advisory time (Anthony used the 36 h storm-level value, which can postdate a coastal county's
  forecast); `eaglei_filtered.parquet` covers only mid-2017 to 2022, so the replay uses the label pipeline's EAGLE-I
  cache instead (reproduces all 10,278 observed labels); the Phase 5 "model inputs" approach (PLAN step 2) is the
  version C shown, the simple update (step 1) gave nothing. The main figure's x-axis is median real notice per county
  rather than the nominal lead PLAN asked for, so A and B are on one fair axis (PLAN §6.3); the nominal leads are
  printed under the A points.

## 9. How to rerun (all from the repo root, `.venv/bin/python`)

```
pip install -r short_lead/requirements-extra.txt            # herbie, xarray, cfgrib, eccodes
short_lead/phase0.py grid | advisories                      # HRRR grid (2016 file), NHC advisory zips
short_lead/run_model.py outage ; short_lead/check_phase1.py ; short_lead/check_tracks36.py   # Phase 1
short_lead/curve.py A ; short_lead/curve.py B               # Phases 2 and 4 (builds cached in short_lead/data)
short_lead/hrrr_test.py ; short_lead/gefs4.py ; short_lead/check_prepend.py ; short_lead/ceiling.py
short_lead/observed.py --lead L ; short_lead/observed2.py --lead L     # Phase 5, L = 24 12 6 3
short_lead/analysis.py ; short_lead/figures.py              # tables in results/, figures in figures/
```
`short_lead/overnight.sh` runs Phases 3–6 in order. Downloads: ~5 GB GEFS, ~20 GB HRRR (byte ranges), cached.
