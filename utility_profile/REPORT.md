# Utility weather profiles, severe-county ranges, real-weather ceiling

**A. A utility's (or county's) weather profile does not help: the 12 h forecast stays at 63.5% (A) / 65.9% (B)
(random 8.7%); no variant passed. B. New ranges: removed (they made severe-county coverage worse). C. Real-weather
ceiling at 12 h (NOT honest): 71.8% (A) / 72.7% (B), vs 63.5% / 65.9% honest.**

All hit rates are density-weighted (population per km²) with the random baseline 8.7% unless marked "unweighted".
Hit rate = flag as many counties as were truly severe (y > 0.2); share of flagged that really were. Error removed =
1 - average miss / average miss of a naive guess. Leave one storm out over all 46 storms. Leads: A = storm-level
lead (hours before landfall), B = per-county lead (hours before the storm reaches each county).

## A. Utility and county weather profiles (new model inputs)

**Idea:** the model knows how often a county loses power on ordinary days (Anthony's history inputs) but not how
strong the weather was. A profile = outages **per unit of measured weather**: for every ordinary (non-hurricane) day
2014-2025, the county's worst outage (EAGLE-I) next to the strongest gust and the rain measured at nearby airport
stations (IEM, 1,360 stations, 50 km rule). Only days before each storm are used.

The profiles make sense: on 40+ kt days, Central Maine Power, Kentucky Power, Appalachian Power and rural co-ops lose
3-5% of customers; ConEd (underground), Long Island, CenterPoint, PSE&G, FPL and Duke Florida lose 0.05-0.5%. FPL and
Duke Florida restore fastest (median ~0.5-0.75 h at >= 1% out). Outage share rises calm -> 30 kt -> 40 kt for 97% of
the 98 utilities with >= 50k customers (`results/utility_profile_full.csv`).

![utility profiles](figures/utility_gust_profiles.png)

**Result (vs the reference forecast, `results/summary.csv`):**

| lead | variant | hit % (ref) | error removed % (ref) | change in error removed [95% CI] | 2016-19 / 2020-25 | storms better | passes |
|---|---|---|---|---|---|---|---|
| A 12 h | V1 utility profile | 61.5 (63.5) | 65.3 (65.6) | -0.4 [-1.0, +0.2] | -0.5 / -0.3 | 19/46 | no |
| A 12 h | V2 county profile | 64.4 (63.5) | 65.4 (65.6) | -0.2 [-0.7, +0.1] | -0.6 / -0.0 | 20/46 | no |
| A 12 h | V3 utility + track record | 64.0 (63.5) | 65.5 (65.6) | -0.1 [-0.7, +0.3] | -0.6 / +0.0 | 23/46 | no |
| B 12 h | V1 | 64.2 (65.9) | 66.3 (66.7) | -0.4 [-1.3, +0.5] | -0.7 / -0.2 | 20/46 | no |
| B 12 h | V2 | 67.0 (65.9) | 66.5 (66.7) | -0.2 [-0.8, +0.4] | -0.5 / -0.1 | 18/46 | no |
| B 12 h | V3 | 64.7 (65.9) | 66.3 (66.7) | -0.4 [-1.3, +0.4] | -1.1 / -0.2 | 21/46 | no |
| A 36 h | V1 | 55.9 (56.7) | 62.3 (62.7) | -0.4 [-1.1, +0.1] | -0.6 / -0.3 | 22/46 | no |
| A 36 h | V2 | 56.2 (56.7) | 62.7 (62.7) | -0.1 [-0.4, +0.2] | -0.5 / +0.1 | 25/46 | no |
| A 36 h | V3 | 54.8 (56.7) | 62.2 (62.7) | -0.5 [-1.2, -0.0] | -1.1 / -0.3 | 21/46 | no |

No variant met rules 1-3 (error-removed interval above 0, hit not down > 1 pt, both year halves positive), so no
placebo was needed and there is no winner to repeat on the gust-filled tables. 3 variants x 3 leads were tried.

**Why (`results/feature_info.csv`):** every profile feature is unrelated to the current model's errors at A 12 h
(|Spearman rho| <= 0.025), and none helps when added alone (error removed -0.4 to 0.0). The model already gets a
county's fragility from Anthony's history inputs (how often it loses power on ordinary days); "per unit of weather"
adds nothing on top. This matches the earlier error audit: the dominant utility's error repeats only weakly (+0.13).
Expected +1 to +3 pts; got about 0.

## B. Better 80% ranges for severe counties: REMOVED

New method: the same fix-6 ranges, but the residual pool depends on the predicted level (3 bins at the terciles of
the other storms' predictions). Point forecasts unchanged (asserted identical).

| lead | ranges | cover all | severe (density-wtd) | not severe | 2016-19 / 2020-25 | width | CRPS | state totals |
|---|---|---|---|---|---|---|---|---|
| A 12 h | fix 6 | 80.9 | **71.0** (57.0) | 82.9 | 78.4 / 82.0 | 0.271 | 0.0606 | 89.0 |
| A 12 h | new | 80.8 | 65.4 (52.7) | 83.8 | 78.3 / 81.9 | 0.245 | 0.0604 | 89.3 |
| B 12 h | fix 6 | 81.2 | **73.1** (62.8) | 82.8 | 78.5 / 82.4 | 0.249 | 0.0587 | 93.8 |
| B 12 h | new | 81.3 | 66.1 (57.5) | 84.3 | 77.5 / 82.9 | 0.231 | 0.0588 | 93.8 |
| A 36 h | fix 6 | 79.6 | **64.0** (48.9) | 82.7 | 79.3 / 79.7 | 0.290 | 0.0684 | 89.9 |
| A 36 h | new | 79.4 | 55.5 (44.1) | 84.1 | 78.9 / 79.7 | 0.255 | 0.0687 | 89.0 |

Coverage unweighted unless in brackets. **Decision: removed.** Failing rule lines: 2 (severe coverage must rise:
it FELL by 5.6 / 7.0 / 8.5 pts, intervals entirely below 0) at all leads, and 4 (CRPS not higher) at B 12 h and
A 36 h. Splitting by predicted level narrows the ranges of low-predicted counties, which is exactly where the missed
severe counties are. Fix-6 ranges stay (they reproduce model_fixes exactly at A 36 h: 79.6% / 64.0%).

![range coverage](figures/range_coverage.png)

## C. Where the accuracy goes (NOT HONEST ceilings, reference only)

| lead | honest | + real track | + real track + measured weather (R1: ERA5 gust, observed rain) | + real track + HRRR weather (R2) |
|---|---|---|---|---|
| A 12 h | 63.5 / 63.1 | 68.4 / 65.7 | 70.7 / 69.9 | **71.8 / 70.3** |
| B 12 h | 65.9 / 65.6 | 65.9 / 66.5 | 68.4 / 69.4 | **72.7 / 69.8** |
| A 36 h | 56.7 / 55.1 | 62.4 / 61.6 | 69.0 / 69.2 | **73.5 / 70.4** |

Hit % density-weighted / unweighted. Error removed (density-weighted): A 12 h 65.6 -> 67.4 -> 70.7 -> 70.9;
B 12 h 66.7 -> 67.4 -> 70.4 -> 70.4; A 36 h 62.7 -> 65.7 -> 70.9 -> 70.6 (`results/ceiling_weather.csv`).
Check: A 36 h R2 = 70.4% unweighted vs Anthony's 70.6% (within 2 pts). R2 = HRRR 1-hour forecasts valid every hour
from landfall - 24 h to + 96 h; 45 storms complete, Hermine 2016 (AL092016) had only 95/121 hours in the archive and
uses R1. **Reading (density-weighted hit):** knowing the real path adds +4.9 / +0.0 / +5.7 pts at A 12 h / B 12 h /
A 36 h, and the real HRRR weather another +3.4 / +6.8 / +11.1. Even with both, ~27-28% of the flagged counties are
wrong: that part is how each county's grid responds, not the storm.

## Limits

- Ordinary-day 40+ kt gusts are rare for some utilities (shrunk toward the state value, k = 20 county-days).
- Stations: county weather is the max of stations within 50 km (else the nearest within 100 km); 1,674 of 1,677
  counties covered. QC added after a first look: station daily gust > 100 kt or rain > 15 in treated as missing.
- Profiles use only days before each storm; EAGLE-I coverage starts at each county's first record (coverage grew
  2014-16); 9 system-wide gap days dropped.
- V3's training-side track records use the same fold's nested predictions (weak leak, favours V3; it still failed).
- Several variants tried (9 + 3 range checks); nothing passed, so no false pass to worry about.

## How to rerun (repo root; downloads ~35 min each on a fast line, run in parallel)

    .venv/bin/python utility_profile/check_reference.py           # step 1: references reproduce exactly
    .venv/bin/python utility_profile/eaglei_daily.py               # step 3: ~1 min of work (12 yearly files)
    .venv/bin/python utility_profile/iem_weather.py download       # step 4: IEM, 1 station per request, 3 s apart
    .venv/bin/python utility_profile/iem_weather.py county
    .venv/bin/python utility_profile/hrrr_real.py 0 3              # part C R2, three processes: 0 3, 1 3, 2 3
    .venv/bin/python utility_profile/nested.py A12 A36             # for V3 (~5 min each on 8 free cores)
    .venv/bin/python utility_profile/profiles.py                   # step 5
    .venv/bin/python utility_profile/variants.py run               # step 6 (~2 min); variants.py info (~2 min)
    .venv/bin/python utility_profile/ranges.py                     # part B (~2 min)
    .venv/bin/python utility_profile/ceiling.py --r2               # part C (~1 min)
    .venv/bin/python utility_profile/figures.py

Code shared through `harness.py` (named so it does not shadow model_fixes/common.py). Nothing outside
`utility_profile/` was written, except Herbie's temporary GRIB pieces in the gitignored `data/raw/hrrr`.
