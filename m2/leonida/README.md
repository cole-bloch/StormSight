# Leonida synthetic data and causal sandbox

A just-for-fun side quest: run the Milestone 2 outage model on Leonida, the fictional state in GTA 6.
There is no real outage data for Leonida, so nothing here is validated. It is inference only.

## What each script does

| Step | Script | What goes in | What comes out |
|---|---|---|---|
| 1 | `synthetic_seasons.py` | The 46 real storm tracks; the six Leonida regions and their real counterpart counties | `synthetic_seasons_rows.parquet`: the model's 28 inputs for 1,426 storm cases x 6 regions. `synthetic_seasons.json`: outage risk over 20,000 imaginary years |
| 2 | `try_model.py` | The rows from step 1 | Prints inputs next to the model's outage forecast for chosen cases |
| 3 | `causal_sandbox.py` | The rows from step 1 | `causal_sandbox.json`: can standard methods recover a known effect of grid hardening? |

Run from the repo root, in this order:

    python m2/leonida/synthetic_seasons.py      # about 10 minutes
    python m2/leonida/try_model.py              # or: try_model.py Michael -40
    python m2/leonida/causal_sandbox.py

## Step 1: how a row is generated

One row is one Leonida region in one storm case. It has the 28 columns the fragility network reads.

- **Storm case**: a real storm, with Leonida (10.9 x 16 km) placed at the storm's mainland landfall point and
  shifted sideways across the track by -300 to +300 km in 20 km steps. 46 storms x 31 positions = 1,426 cases.
- **6 wind columns** (`wind_peak_kt`, `wind_peak_max_kt`, `hrs_ge34kt`, `hrs_ge50kt`, `hrs_ge64kt`, `dist_km`):
  computed from the track with the same wind model used for real counties.
- **`rain_mm`**: observed rainfall of the real county nearest to where Leonida was placed.
- **21 place columns** (trees, housing, income, grid reliability, elevation, ...): copied from each region's
  counterpart county. Vice City = Miami-Dade, Leonida Keys = Monroe, Grassrivers = Collier, Ambrosia = Hendry,
  Port Gellhorn = Bay, Mount Kalaga = Liberty.

A synthetic year draws a Poisson number of storms (0.8 per year, the rate at which dataset storms came within
300 km of Miami-Dade in 2016-2025) and picks each one at random from the 1,426 cases.

## Step 3: the causal sandbox

Question: if the utility hardened a neighbourhood's grid, how much would outages fall?

1. Make 600 neighbourhoods. A hidden "wealth" value makes a neighbourhood richer, more built-up and less wooded.
2. Wealthier neighbourhoods are more likely to be hardened. This is the confounding.
3. The fragility model gives each neighbourhood's outages without hardening, over the same 1,000 storms.
4. We set the truth: hardening removes 30% of outages.
5. Estimate the effect from the "observed" data four ways and compare with the truth.

Result: the naive comparison overstates the effect by 38%; regression adjustment, inverse-probability weighting
and the doubly robust estimator land within 5% of the truth.

## Limits

- The game supplies only where things are. Storm strength and tracks, and all 21 place columns, come from real data.
- The causal diagram and the 30% effect are invented, so step 3 tests the methods, not real grid hardening.
- Some cases are stronger than anything in training (peak wind above 109 kt), where the model extrapolates.
