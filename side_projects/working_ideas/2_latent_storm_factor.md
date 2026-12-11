# Idea 2: a latent storm factor, for honest ranges and state totals

## What it is

- **The latent variable:** each storm gets one hidden number z, meaning "this storm turned out worse or better than
  its forecast". All of that storm's counties share it.
- **The model:** a neural network outputs each county's forecast and how strongly that county responds to z. z itself
  is never observed; it is learned, as in a mixed-effects model or a small variational autoencoder.
- **Forecasting a new storm:** z is unknown, so the model draws many values of z. Each draw moves all counties of the
  storm together, which makes the counties' ranges correlated the way real storms are.
- **Optional:** let z's spread depend on the storm. For example, weak or fast-moving storms are more uncertain.

## Why it's worth doing

- **It fixes our weakest results, not the 66.5%:**
  - The 80% ranges catch only 49–64% of severe counties (model_fixes fix 6). Better severe-county ranges were tried
    in utility_profile and removed.
  - The Milestone 3 state totals failed with independent county errors (coverage 0.34–0.39) and needed the post-hoc
    (d′) patch. A shared z is exactly what makes state totals come out right: county errors within a storm move
    together.
- **The data supports a shared storm component:**
  - A storm's early-county errors and late-county errors correlate (r ≈ 0.44 across 46 storms).
  - Storm-wide error is only 7–11% of total error. So z will barely change point accuracy; it is a tool for
    uncertainty.
- **For the course:** it is a deep latent-variable model with a clear reason to exist.

## How to test it

1. **Center:** start from the headline XGBoost predictions (`model_fixes/results/pred_best_B12.parquet`) as the
   forecast, so point accuracy is unchanged. Fit z's distribution and each county's response to z on the
   leave-one-storm-out errors, still storm-held-out.
2. **Score the ranges:**
   - 80% coverage overall and for severe counties (target 80%; now 49–64% for severe)
   - CRPS
   - state-total coverage (M3's check, `M3/run_m3.py` `state_totals`)
3. **Compare against:**
   - fix-6 ranges
   - the M3 (d′) joint method
   - a version with z switched off (independent counties), which shows what z adds
4. **Rule:** set it before running. Severe-county coverage closer to 80% and state totals covered, without worse
   CRPS overall.

## Cost

- A few days. Small network, CPU is fine, nothing to download.
- Mark's simulation (M3) is a related idea; reuse his storm-scenario code where possible.
