# Stress tests for the outage model

Made-up storms given to the final StormSight outage model, to see where it behaves and where it breaks: no storm
at all, 10,000 mph winds, every category, every distance, conflicting inputs, fragile and sturdy counties, a real
storm scaled up and down, and broken inputs.

## Files

| File | What it is |
|---|---|
| `scenarios.csv` | **The test file.** 5,131 rows. One row = one county in one made-up situation, with all 64 inputs of the final outage model filled in. Column names are exactly the model's. |
| `run_stress.py` | Trains the final model (average of four XGBoost versions × 5 seeds), predicts every row, checks the results. About 10 s. |
| `RESULTS.md`, `results.csv` | Our model's results: pass/fail table, one table per test, and every row with its prediction (`pred`). |
| `make_scenarios.py` | Builds `scenarios.csv`. Edit it to change or add tests. |

## Run it

```bash
.venv/bin/python stress_test/run_stress.py                    # our final model -> RESULTS.md, results.csv
.venv/bin/python stress_test/run_stress.py --pred mine.csv    # score your own model's predictions instead
```

To test another model: read `scenarios.csv` and feed it the input columns it uses. Write `row_id,pred` to a CSV,
with `pred` as the share of customers out (0 to 1), and pass that file with `--pred`. You get the same pass/fail
table and per-test tables in `RESULTS_mine.md`.

Needs only what is already in the repo: `followup/data/table.parquet`, `followup/data/Z.txt`, `best_model/`,
`model_fixes/common.py`. No PyTorch.

## How the rows are made

- **Counties are real.** There are 20 counties: 10 from Helene 2024 and 10 from Ida 2021, spread from sturdy (Manhattan) to
  fragile (rural, forested, outage-prone). Their size, utilities, outage history, terrain, soil and county U-Net
  land measures are real. T9 uses all 593 counties of Michael 2018.
- **Storm inputs are made up, but match each other.** A small storm generator was fitted on the 10,567 real pairs.
  From the storm's wind and its distance to the county, it sets:
  - the county gust forecast (`ge_gust_max` = 10.1 + 0.226 × wind kt × e^(−km / 281))
  - the hours of strong gusts, from the gust and the storm's forward speed
  - the 34 / 50 / 64 kt wind chances, from typical wind radii and a 70 km path spread
  - the pressure, from the wind
- **No leak.** Each row names the storm it was copied from (`template_storm`). The runner trains without that storm,
  exactly as in leave-one-storm-out.
- **Self-check:** the runner reproduces the saved leave-one-storm-out predictions for Michael 2018. The largest
  difference is 1.2e-7.
- **Helper columns** (not model inputs):
  - `test`, `variant`, `step`: which test, which version of it, and its order
  - `expect`: what should happen
  - `real_similar_median`, `real_similar_n`: the median real outage, and the number of real pairs behind it, for
    storms with similar wind at a similar distance
  - `county_ordinary_day`: the county's normal daily outage share
  - `actual_in_template_storm`: what really happened (T9 replay only)

## The ten tests and our model's results

The pass rules were set before the first run.

| Test | What it gives the model | Should | Our model |
|---|---|---|---|
| T1 calm day | 11 or 27 mph gusts, no storm within 2,000 km | ~0, under 1% | **Fail:** 1.9% median, up to 5.1%. The county's ordinary day is 0.5%. The model has never seen a calm day, so it cannot go below the weakest storms it was trained on. |
| T2 absurd wind | 160, 300, 1,000 and 10,000 mph direct hit | ~100% | **Fail:** 90% median at every speed, flat from 160 mph up. Trees cannot extrapolate past the strongest storm in the data. Manhattan stays at 5.5% even at 10,000 mph. |
| T3 category ladder | Depression to Cat 5 to 230 mph, direct hit | Rise steadily | Tropical storm 5%, Cat 1 71%, Cat 2 89%, then flat. 2 of 20 counties dip by more than 1 point. |
| T4 distance ladder | Cat 3 at 0 to 1,000 km | Fall steadily | Falls sharply from 100 to 200 km. A dead-center hit is rated slightly lower than one 25 km away (in 11 of 20 counties), which fails the strict rule. Beyond 300 km it settles at 1.8%. |
| T5 right vs left | Cat 3 at 60 km on either side | Right side worse | **Pass:** +9.1 points; +3.6 from the side input alone. |
| T6 slow vs fast | Cat 2 at 5 to 60 km/h | Slow worse (longer winds) | **Fail:** a fast storm is worse (91% vs 83%). The model learned that fast storms do more damage. The model has no rain input, so stall flooding is invisible to it. |
| T7 conflicting inputs | Gust forecast and storm path disagree | Diagnostic | Gust forecast alone carries 31% of a Cat 4 hit; our storm path alone carries 54%. |
| T8 fragile vs sturdy | Same Cat 2; swap trees, outage history or soil | Fragile worse | **Pass** on all three. Trees +3.7 points, wet soil +3.5. Outage history moves the forecast **from 11% to 96%**: by far the strongest county trait. |
| T9 Michael 2018 scaled | Real inputs, wind × 0.5 to × 2 | Rises with wind | **Pass:** 1.1% → 24% of all customers. The replay forecasts 5.0% against 7.9% in reality. |
| T10 broken inputs | Missing and impossible values | No crash | **Pass**, but missing storm inputs give **68%**, not a cautious low number. A missing data feed would look like a big storm. |

**Strengths:** it gets the direction right for category, distance, side of track, trees, soil and history. It
stays near the floor for far-away storms and scales smoothly on a real storm.

**Weaknesses:**
- A floor of about 2% on calm days.
- A ceiling of about 90%, flat above the strongest storm in the data.
- Each county's ceiling is set by its outage history.
- Missing inputs are read as a big storm.
- Slow, stalling storms are rated less dangerous.

Ideas to try: monotone constraints on wind inputs, ordinary EAGLE-I days as calm training rows, and a missing-input
guard.
