# Leonida synthetic data and causal sandbox: report

Mark Hrytchak, 23 November 2026. Branch `leonida-synthetic`. How to run everything: see `README.md` in this folder.

## Summary

This is the just-for-fun GTA 6 side quest, not part of the main results. We generated the Milestone 2 fragility
model's 28 inputs for Leonida, the game's fictional state, ran the model on them, and then used the made-up world
to test causal-inference methods against a known answer.

- **The generated data works with the model as is**: 8,556 rows (1,426 storm cases x 6 regions), 28 columns, no missing values.
- **The forecasts behave sensibly**: outages peak when the storm passes just to the left of Leonida (which puts Leonida on the storm's stronger right side) and fall to about 2 to 3% at 300 km.
- **Over 20,000 synthetic years**, the worst storm of a 1-in-10 year takes out 38% of the state's customers.
- **Causal test**: a naive comparison overstates the effect of grid hardening by 38%. Regression adjustment, inverse-probability weighting and a doubly robust estimator all land within 5% of the truth.

There is no real outage data for Leonida, so none of the forecasts can be checked. This is inference only.

![Results](../../figures/leonida/synthetic_report.png)

## 1. Generating the model inputs

One row is one Leonida region in one storm case.

**Storm cases.** We take each of the 46 real storms in the dataset, place Leonida (10.9 x 16 km) at the storm's
mainland landfall point, and slide it sideways across the track from -300 to +300 km in 20 km steps.
That gives 46 x 31 = 1,426 cases.

**The 28 columns and where they come from.**

| Columns | Count | Source |
|---|---|---|
| Peak wind (two versions), hours above 34, 50 and 64 kt, distance to the track | 6 | Computed from the real storm track with the same wind model used for real counties |
| Rainfall | 1 | Observed rainfall of the real county nearest to where Leonida was placed |
| Trees, land cover, housing, income, grid reliability, elevation, roads, coast | 21 | Copied from each region's counterpart county |

Counterpart counties: Vice City = Miami-Dade, Leonida Keys = Monroe, Grassrivers = Collier, Ambrosia = Hendry,
Port Gellhorn = Bay, Mount Kalaga = Liberty.

The game itself supplies only the geography: the size of the state and where the six regions sit.
The footage is not used in this step; the game map is used in section 4.

## 2. Running the model

Example: Hurricane Ian (2022), 400 model draws per case.

| Where Leonida sits | Peak wind | Rain | State outage (median) | 80% range |
|---|---|---|---|---|
| Direct hit (0 km) | about 112 kt | 210 mm | 73% | 52% to 90% |
| 100 km to the side | about 56 kt | 166 mm | 66% | 46% to 86% |
| 300 km to the side | 28 kt | 114 mm | 4% | 1% to 11% |

Across all 46 storms (panel A), the median forecast is 17% at the landfall point, peaks at about 50% when Leonida
sits 40 km to the right of the track, and is 2 to 3% at 300 km on either side.

**Synthetic seasons.** Each imaginary year draws a Poisson number of storms at 0.8 per year (8 dataset storms
came within 300 km of Miami-Dade in 2016-2025), each picked at random from the 1,426 cases.

| Quantity | Value |
|---|---|
| Years with no storm | 46% |
| Worst storm of the year, median year | 1% of customers out |
| Worst storm of a 1-in-10 year | 38% |
| Worst storm of a 1-in-100 year | 80% |
| Years where the state reaches 20% out | 17% |
| Most exposed region | Mount Kalaga (reaches 20% out in 27% of years) |

## 3. Causal sandbox

**Question.** If Leonida Power & Light hardened a neighbourhood's grid, how much would outages fall?

**Why a made-up world helps.** With real data the true effect is never known. Here we choose it, so each method
can be scored.

**Setup.**

1. 600 neighbourhoods, 100 per region. Each has a hidden wealth value.
2. Wealth makes a neighbourhood richer, more built-up and less wooded, and so less outage-prone.
3. Wealth also makes hardening more likely (43% of neighbourhoods are hardened). This is confounding: hardened
   places would have had fewer outages anyway (13.3% against 15.3%).
4. The fragility model gives each neighbourhood's outages without hardening, over the same 1,000 storms.
5. The truth we set: hardening removes 30% of outages, which is 4.33 percentage points on average.

**Results (panel B).**

| Method | Estimate (points) | 95% interval | Error vs truth |
|---|---|---|---|
| Truth | -4.33 | | |
| Naive comparison | -5.97 | -6.96 to -5.12 | 38% too large |
| Regression, wealth-related features left out | -5.08 | -5.36 to -4.83 | 17% too large |
| Regression adjustment | -4.16 | -4.39 to -3.93 | 4% too small |
| Inverse-probability weighting | -4.54 | -4.88 to -4.22 | 5% too large |
| Doubly robust | -4.26 | -4.47 to -4.04 | 2% too small |

The three methods that adjust for the wealth-related features have intervals that contain the truth.
The two that do not adjust for them miss it. Intervals are from 500 bootstrap resamples of neighbourhoods.

**Asking the predictive model directly.** Setting the fragility model's grid-reliability inputs to "good"
(the best tenth of training counties) lowers its forecast by 0.6 points, or 4%, against the true 30%. The model's
reliability inputs are not the same thing as the invented hardening, so this is a loose comparison. It shows only
that a predictive model's response to an input should not be read as a causal effect.

## 4. Reading place features from the game map

Added after the sections above. `map_features.py` classifies every land pixel of the state map by colour
(built-up = grey, forest = dark green, open = light green, wetland and inland water = pale teal, sand = tan) and
assigns it to the nearest of a few hand-placed region seeds. Result: `map_features.csv` and
`figures/leonida/map_classes.png`.

![Map classes](../../figures/leonida/map_classes.png)

The map measures 12.2 x 18.0 km by its own scale bar, with 94 km2 of land.

| Region | Built-up %, borrowed | Built-up %, map | Tree cover %, borrowed | Tree cover %, map | Wetland %, borrowed | Wetland %, map |
|---|---|---|---|---|---|---|
| Vice City | 23 | 67 | 8 | 6 | 72 | 10 |
| Leonida Keys | 4 | 51 | 28 | 8 | 96 | 14 |
| Grassrivers | 11 | 33 | 35 | 16 | 76 | 12 |
| Ambrosia | 6 | 32 | 21 | 18 | 34 | 13 |
| Port Gellhorn | 18 | 30 | 38 | 19 | 43 | 9 |
| Mount Kalaga | 4 | 18 | 69 | 36 | 56 | 4 |

The game world is far more built-up and far less wet than the real counties it imitates. Real Miami-Dade is
72% wetland because it includes the Everglades; in-game Vice City is mostly city.

Swapping these five map-read columns into the model (`map_vs_borrowed.py`) changes the state forecast little:
Ian direct hit 73% to 72%, Ian at 100 km 67% to 69%, Michael 71% to 70%, Irma 59% to 55%. Regions move more:
Vice City under Ian at 100 km goes from 57% to 77%, and Mount Kalaga under Irma from 90% to 76%.

Known flaws of the map reading:
- Forest is detected only where the map is shaded dark, so tree cover is probably too low outside Mount Kalaga.
- Printed place names count as built-up, and part of the southern marsh is read as sea.
- Region borders are our own, drawn from seed points. The map's own five counties (Lummox, Kelly, Leonard, Vice-Dale, Mariana) are not used.
- The map file was downloaded from a fan site that presents it as Rockstar's official poster, upscaled. It is kept out of the repo.

## 5. Limits

- **Nothing is validated.** Leonida has no outage records.
- **The game contributes little data.** Storm tracks, storm strength, rain and all 21 place columns are real-world values. Five place columns can now be read from the game map (section 4); the default rows still use the borrowed values.
- **Some cases are outside the training range.** Peak winds above 109 kt (for example Ian's direct hit at 112 kt) are stronger than anything the model was trained on.
- **Two forecasts look too pessimistic.** Ian at 100 km still gives 66%, and Mount Kalaga gets a 37% chance of a severe outage even at 300 km. Its counterpart, Liberty County, is heavily wooded and was devastated by Michael.
- **The storm rate of 0.8 per year is a rough count** from ten years of data.
- **The causal world is invented.** The diagram and the 30% effect are our choices, so section 3 tests the methods and says nothing about real grid hardening. The effect also works only through features we measure; with an unmeasured confounder, all four methods would be biased.

## 6. Files

| File | Contents |
|---|---|
| `synthetic_seasons.py` | Generates the rows and the synthetic seasons |
| `synthetic_seasons_rows.parquet` | The 8,556 generated rows |
| `synthetic_seasons_library.csv`, `.json`, `.npz` | One line per storm case; season statistics |
| `try_model.py` | Prints inputs next to forecasts for any storm and offset |
| `causal_sandbox.py`, `.json`, `causal_sandbox_units.csv` | The causal test and its neighbourhood table |
| `synthetic_fig.py` | The figure above |
