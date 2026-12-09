
---

## 2. What each input contributes

Five complementary analyses were run, because no single one answers the question. Retraining ablations show what the
forecast loses without an input. Attribution on the fitted model shows what the model leans on. Correlations and
regressions on the raw data show how each input relates to outages with no model involved. Simple rules and linear
models show how far a few inputs go alone.

The 64 inputs are grouped as follows: outage history (16), utilities (7), gust forecast from the weather model (6),
storm path (5), social vulnerability (5), coast and elevation (4), chance of strong wind (4), county size (3), power
lines (2), storm strength now (2), soil moisture (1), and the county U-Net land measures (9).

### 2.1 Ablation: remove a group and retrain

For each group the whole model (four specifications, five seeds, leave-one-storm-out) was retrained without it and
compared with the final model on the same storms.

![Group ablation](figures/ablation_groups.png)

| Group removed | Error removed | Hit rate | Change in error removed (95% range) | Change in hit rate (95% range) |
|---|---|---|---|---|
| None (final model) | 69.29 | 71.2 | | |
| Gust forecast (weather model) | 66.03 | 65.5 | **−3.27 (−5.74 to −1.32)** | −5.7 (−11.0 to 0.0) |
| Outage history | 67.39 | 67.0 | **−1.90 (−3.44 to −0.32)** | −4.2 (−9.2 to +0.5) |
| Storm path (5 track measures) | 68.06 | 68.8 | **−1.23 (−2.31 to −0.24)** | −2.4 (−6.4 to +0.4) |
| Chance of strong wind | 68.83 | 70.2 | −0.47 (−1.72 to +0.96) | −1.0 (−4.2 to +2.9) |
| County U-Net land measures | 69.04 | 70.5 | −0.25 (−0.55 to +0.02) | −0.7 (−2.4 to +1.6) |
| Soil moisture | 69.13 | 71.0 | −0.17 (−0.76 to +0.45) | −0.2 (−1.8 to +1.8) |
| Storm strength now | 69.17 | 70.4 | −0.12 (−0.44 to +0.18) | −0.7 (−2.6 to +1.4) |
| Coast and elevation | 69.27 | 71.2 | −0.03 (−0.13 to +0.09) | +0.1 (−1.0 to +2.3) |
| Power lines | 69.31 | 71.7 | +0.01 (−0.09 to +0.11) | +0.6 (−0.9 to +2.2) |
| County size | 69.33 | 71.0 | +0.04 (−0.05 to +0.15) | −0.2 (−1.1 to +1.7) |
| Utilities | 69.38 | 70.7 | +0.09 (−0.04 to +0.22) | −0.5 (−1.9 to +1.9) |
| Social vulnerability | 69.39 | 70.7 | +0.09 (−0.01 to +0.23) | −0.5 (−1.3 to +1.5) |
| *All storm inputs (path, strength, wind chances)* | 65.34 | 61.5 | **−3.95 (−5.81 to −2.52)** | **−9.7 (−16.0 to −3.4)** |
| *All weather-model inputs (gusts and soil moisture)* | 65.75 | 66.0 | **−3.55 (−6.18 to −1.45)** | −5.2 (−12.0 to 0.0) |
| *All county inputs (everything fixed across storms)* | 59.41 | 39.8 | **−9.89 (−13.87 to −6.61)** | **−31.4 (−46.3 to −9.3)** |

- **Three groups are individually necessary:** the gust forecast, outage history and the storm path. Each loss
  excludes zero.
- **The county inputs are necessary as a block but not one by one.** Removing all of them costs 9.9 points of error
  removed and 31 points of hit rate, while removing county size, utilities, social vulnerability, power lines or
  coast and elevation one at a time changes nothing measurable. These groups describe the same counties and stand in
  for one another.
- **The storm inputs together are worth 4.0 points of error removed and 9.7 points of hit rate.** Within them the
  path measures matter most; the chance of strong wind and the current strength are largely recoverable from the
  path.
- **The county U-Net land measures add 0.25 points** (range −0.55 to +0.02 when removed), the fifth largest effect
  of the twelve groups.

**Each group alone.** A model trained on one group shows what that group knows by itself. The hit rate is the
informative column here; picking counties at random would score 8.7%.

| Group alone | Inputs | Error removed | Hit rate |
|---|---|---|---|
| Gust forecast (weather model) | 6 | 56.6 | 47.1 |
| All storm inputs | 11 | 57.3 | 43.8 |
| Storm path | 5 | 47.4 | 43.6 |
| Chance of strong wind | 4 | 51.9 | 38.9 |
| Social vulnerability | 5 | 54.3 | 22.9 |
| Outage history | 16 | 52.6 | 22.2 |
| County U-Net land measures | 9 | 54.1 | 21.6 |
| County size | 3 | 54.7 | 20.1 |
| Soil moisture | 1 | 46.6 | 19.6 |
| Power lines | 2 | 52.0 | 16.4 |
| Coast and elevation | 4 | 51.9 | 14.7 |
| Storm strength now | 2 | 38.9 | 13.7 |
| Utilities | 7 | 52.4 | 11.5 |

Wind inputs locate the severe counties (hit rates of 39 to 47%). County inputs alone cannot, since they do not change
from storm to storm, but each identifies the counties that are fragile in general (hit rates of 15 to 23%). The nine
land measures alone do as well as the sixteen outage-history inputs alone. For reference, a constant prediction with
no inputs scores 44.8% error removed.

**Building the model up.** Adding groups in order: all county inputs 52.3% error removed and 21% hit rate; plus soil
moisture 52.0% and 27%; plus the gust forecast 65.0% and 61%; plus the storm path 68.0% and 68%; plus storm strength
68.9% and 70%; plus the chance of strong wind 69.0% and 70%; plus the land measures 69.3% and 71%.

### 2.2 Attribution: what the fitted model leans on

The final model was fitted on 45 storms and applied to the held-out storm, and two measures were taken on those
held-out forecasts. SHAP gives each input's contribution to each forecast in log-odds. Permutation shuffles an input
across all pairs and records how much the score falls. Neither lets the model make up for the missing input, so both
show reliance rather than necessity.

![Attribution by input](figures/attribution_inputs.png)

| Group | Share of SHAP contributions | Error removed lost when shuffled | Hit rate lost when shuffled |
|---|---|---|---|
| Outage history | 28.6% | 15.8 | 23.6 |
| Storm path | 21.5% | 4.1 | 5.1 |
| Gust forecast | 18.6% | 9.6 | 20.4 |
| Chance of strong wind | 13.3% | 5.6 | 8.0 |
| Utilities | 4.3% | 0.2 | 0.2 |
| Storm strength now | 4.3% | 0.4 | 0.7 |
| County U-Net land measures | 4.0% | 0.4 | 0.0 |
| Soil moisture | 2.0% | 0.4 | −0.2 |
| Coast and elevation | 1.6% | 0.1 | −0.7 |
| Social vulnerability | 0.8% | 0.0 | −0.3 |
| Power lines | 0.6% | 0.0 | 0.0 |
| County size | 0.4% | 0.0 | −0.2 |

- **Wind and history push the forecast.** The four leading single inputs are the 9-point gust forecast (10.6% of all
  contributions), the county's signed distance from the path (8.9%), outages in the last 90 days (7.1%) and the chance
  of 39 mph wind (6.1%). All push in the expected direction: stronger gusts and a history of outages raise the forecast, the forecast differs by side of the path, and distance from the path lowers it.
- **Reliance and necessity differ, and both are reported.** Shuffling outage history costs 15.8 points while removing
  it and retraining costs 1.9. The model leans on history heavily, and when history is absent the other county inputs
  appear to recover most of what it knew.
- **Among the land measures,** the model uses the share of built-up land within 30 m of trees most (1.07%), then the
  share of land under trees (0.91%) and the share under trees taller than 10 m (0.86%). The dependence curves below
  show that all three raise the forecast as they increase, and more steeply in the windiest quarter of pairs.

![How the land measures move the forecast](figures/shap_terrain.png)

### 2.3 Correlation of each input with outages, with no model

For each input, three rank correlations with the share of customers out were computed: over all pairs; within each
storm, averaged over storms (which removes the fact that some storms are stronger); and after removing both the storm
and the county's wind exposure (gust forecast, distance to the path, wind at closest approach, chances of 39, 58 and
74 mph wind). The third answers the question "in the same storm and at the same wind, do counties with more of this
lose more power?". Ranges come from redrawing the 46 storms 1,000 times. The full table of 64 inputs is in
`results/correlations_inputs.csv`; the strongest are below.

| Input | All pairs | Within storm | Same storm and same wind (95% range) |
|---|---|---|---|
| Gust forecast (9-point maximum) | +0.45 | +0.31 | (a wind control) |
| Chance of 39 mph wind | +0.43 | +0.36 | (a wind control) |
| Distance to the path | −0.32 | −0.31 | (a wind control) |
| Outage history: mean on quiet days | +0.39 | +0.42 | +0.47 (+0.43 to +0.51) |
| Outage history: last 90 days | +0.38 | +0.40 | +0.44 (+0.41 to +0.49) |
| Side of the path (signed distance) | +0.23 | +0.21 | +0.14 (+0.07 to +0.20) |
| Share of land under trees taller than 10 m | +0.08 | +0.05 | +0.17 (+0.10 to +0.22) |
| Share of land under trees | +0.09 | +0.07 | +0.16 (+0.10 to +0.21) |
| Share of mobile homes | +0.14 | +0.13 | +0.13 (+0.09 to +0.17) |
| Soil moisture | +0.16 | +0.14 | +0.08 (+0.02 to +0.13) |
| Share of customers on public utilities | −0.12 | −0.13 | −0.13 (−0.16 to −0.11) |
| Customers (log) | −0.10 | −0.10 | −0.12 (−0.15 to −0.09) |
| Population density (log) | −0.09 | −0.09 | −0.11 (−0.15 to −0.07) |
| Share of built-up land | −0.09 | −0.09 | −0.11 (−0.14 to −0.07) |
| Elevation (mean) | −0.10 | −0.18 | +0.02 (−0.06 to +0.09) |
| Distance to the coast | −0.08 | −0.20 | −0.01 (−0.07 to +0.04) |

- **Wind is the strongest raw correlate,** followed closely by outage history, which is the strongest correlate once
  wind is held fixed.
- **The tree measures gain strength when wind is held fixed** (from about +0.08 to +0.17). Forested counties are
  often inland, away from the strongest wind, which hides part of their fragility in the raw correlation.
- **Coast and elevation lose their correlation entirely when wind is held fixed.** They describe where storms go, not
  how fragile a county is, which matches their zero effect in the ablation.
- **Dense, built-up and publicly served counties lose less power** at the same wind; counties with more mobile homes
  lose more.

### 2.4 Terrain and outages, one terrain type at a time

The county U-Net maps every 10 m of land into terrain classes and tree height. For each county the share of land in
each class was computed from its tiles and related to outages.

![Terrain correlations](figures/terrain_correlations.png)

| Terrain type (share of land) | All pairs (95% range) | Within storm | Storms with a positive correlation | Same storm, same wind (95% range) | Effect per SD on log-odds (p) |
|---|---|---|---|---|---|
| Trees (64.0%) | +0.09 (+0.03 to +0.14) | +0.07 | 32 of 46 | **+0.16 (+0.10 to +0.21)** | +0.39 (<0.001) |
| Mean tree height | +0.07 (+0.02 to +0.13) | +0.05 | 28 | **+0.17 (+0.11 to +0.22)** | +0.43 (<0.001) |
| Grassland (16.1%) | −0.09 (−0.15 to −0.03) | −0.13 | 8 | **−0.08 (−0.13 to −0.04)** | −0.22 (<0.001) |
| Cropland (12.0%) | −0.03 (−0.09 to +0.03) | −0.03 | 18 | **−0.06 (−0.12 to −0.01)** | −0.18 (0.007) |
| Built-up (3.1%) | −0.09 (−0.14 to −0.05) | −0.09 | 10 | **−0.11 (−0.14 to −0.08)** | −0.24 (<0.001) |
| Open water (3.1%) | +0.04 (0.00 to +0.09) | +0.05 | 32 | 0.00 (−0.04 to +0.03) | −0.08 (0.014) |
| Wetland (1.0%) | +0.06 (0.00 to +0.14) | +0.10 | 35 | 0.00 (−0.05 to +0.04) | −0.03 (0.25) |
| Shrubland (0.6%) | −0.03 (−0.09 to +0.01) | −0.02 | 22 | −0.04 (−0.11 to 0.00) | −0.03 (0.55) |
| Bare ground (under 0.1%) | −0.05 (−0.08 to −0.02) | −0.04 | 14 | **−0.06 (−0.09 to −0.03)** | −0.02 (0.30) |
| Mangroves (under 0.1%) | +0.04 (+0.02 to +0.07) | +0.05 | 30 | +0.02 (0.00 to +0.04) | −0.03 (0.02) |

The effect column is an ordinary regression of logit outage share on the standardised terrain share, with storm fixed
effects and the wind controls, and errors clustered by storm. Snow and moss do not occur in the U-Net's output for
these counties.

- **Trees and tree height are the terrain types tied to more outages.** At the same wind in the same storm, one
  standard deviation more tree cover raises the odds of a customer being out by about 47% (exp 0.39), and one
  standard deviation more tree height by about 53%.
- **Built-up land, grassland and cropland are tied to fewer outages,** each with a range that excludes zero. These
  are open or urban landscapes with fewer trees near the lines.
- **Water and wetland are correlated with outages only through wind.** Their raw correlations are positive because
  coastal counties get the strongest wind; at the same wind they are zero.
- **The U-Net's maps and the reference 2021 land-cover map give the same correlations** to within 0.04 for every
  type, so the pattern does not depend on the U-Net's errors.
- **The nine measures in the model follow the same pattern:** share of built-up land near tall trees +0.13 (+0.08 to
  +0.18) at the same wind, share of trees near built-up land −0.07, share under tall trees +0.17.

**Does terrain matter more in strong wind?** Each terrain share was interacted with an indicator for the county lying
inside the storm's real 58 mph wind zone.

| Terrain type | Slope outside the 58 mph zone | Slope inside it | Extra slope in strong wind (p) |
|---|---|---|---|
| Mean tree height | +0.39 | +0.76 | +0.38 (0.013) |
| Share under trees taller than 10 m | +0.39 | +0.76 | +0.37 (0.013) |
| Built-up land near tall trees | +0.27 | +0.62 | +0.35 (0.016) |
| Trees | +0.35 | +0.57 | +0.22 (0.10) |
| Built-up | −0.21 | −0.36 | −0.15 (0.019) |
| Trees near built-up land | −0.16 | −0.33 | −0.17 (0.012) |
| Grassland | −0.20 | −0.24 | −0.05 (0.74) |
| Cropland | −0.18 | −0.27 | −0.09 (0.56) |

Tall trees matter about twice as much inside the 58 mph zone as outside it, and built-up land protects more there.
The rank correlations by wind zone, which are noisier, keep the same sign in all three zones for every major type
(figure below).

![Terrain by wind zone](figures/terrain_by_wind.png)

### 2.5 Spatial regression of outages on terrain, without weather data

Neighbouring counties are alike, so an ordinary regression can credit terrain with what is really location. A
county-level spatial regression addresses this. The outcome for each of 1,677 counties is how much more power it
loses than the other counties hit by the same storms (the mean over its storms of its logit outage share minus that
storm's mean). The regressors are the terrain shares only; no wind, gust or storm input enters. Three estimators are
compared: ordinary least squares, a spatial lag model and a spatial error model, both fitted by maximum likelihood
with the 8 nearest counties as neighbours.

- **The outcome is strongly clustered in space** (Moran's I = 0.44, p = 0.001), and ordinary regression leaves
  clustered residuals (I = 0.22 to 0.45). Both spatial models remove the clustering (residual I of −0.01 to −0.03,
  with a spatial coefficient of 0.54 to 0.73).
- **Terrain alone explains 15% of the county-to-county variation,** 41 to 42% together with the spatial term.

Standardised coefficients, one terrain type at a time (z statistics in brackets):

| Terrain type | Ordinary regression | Spatial lag | Spatial error |
|---|---|---|---|
| Trees | +0.43 (10.9) | +0.20 (6.4) | +0.31 (6.1) |
| Mean tree height | +0.35 (8.8) | +0.19 (5.7) | +0.37 (6.3) |
| Cropland | −0.41 (−10.4) | −0.15 (−4.7) | −0.23 (−4.1) |
| Grassland | −0.27 (−7.2) | −0.12 (−4.2) | −0.17 (−3.6) |
| Built-up | −0.14 (−4.9) | −0.13 (−5.0) | −0.24 (−6.9) |
| Open water | +0.21 (5.7) | +0.09 (3.0) | +0.09 (2.3) |
| Wetland | +0.21 (5.5) | +0.07 (2.6) | +0.05 (1.6) |
| Shrubland | −0.02 (−0.6) | −0.03 (−0.8) | −0.02 (−0.4) |

- **The terrain signs survive the spatial models.** Trees and tree height stay positive and cropland, grassland and
  built-up land stay negative, with z statistics of 3.6 to 6.9. For trees, cropland and grassland the coefficients are 40 to 75% of the
  ordinary-regression size, so part of the plain correlation was shared location and the rest is terrain.
- **Adding the county's wind exposure sharpens the tree effect** (trees +0.36, tree height +0.42 in the spatial error
  model, z = 6.9 and 7.0) and removes water and wetland (z below 1.7), the same pattern as in the pair-level
  correlations.
- **With every terrain type entered together,** tree cover and tree height are too collinear to separate, and their
  individual coefficients become unstable. With the other county facts also entered, cropland (−0.15 to −0.19) and,
  more weakly, tree height (+0.20 to +0.26, z of 1.8 to 2.1) remain. The one-at-a-time rows are the ones to quote.

TERRAIN_ABLATION

### 2.7 Simple rules and linear models

The simplest possible models were fitted and scored on held-out storms like every other model.

![Simple models](figures/simple_models.png)

**A threshold rule.** A decision tree limited to one split on the gust forecast gives the rule: *if the forecast gust
is above 58 mph, expect a bad outcome.* Counties above the threshold (1,480 pairs) lost a mean of 41% of customers
and 63% of them had more than 20% out. Counties below it (9,087 pairs) lost a mean of 7% and 9% of them had more than
20% out. With a second level the thresholds are 40, 58 and 67 mph, and the mean share out rises 4%, 12%, 31%, 55%
across the four bands.

**A linear model with wind and trees.** Linear regression on the logit outage share:

| Model | Inputs | Error removed (95% range) | Hit rate | Below the final model by (95% range) |
|---|---|---|---|---|
| Rule: gust forecast, 1 split | 1 | 44.7 (15.7 to 64.1) | 38.2 | 24.6 (12.7 to 42.9) |
| Rule: gust forecast, 2 levels | 1 | 47.5 (20.4 to 65.4) | 28.7 | 21.8 (11.0 to 39.4) |
| Tree on wind and trees, 3 levels | 6 | 50.0 (27.8 to 65.4) | 40.3 | 19.3 (11.8 to 30.8) |
| Tree on every input, 5 levels | 64 | 63.8 (51.0 to 74.2) | 62.1 | 5.5 (3.1 to 9.3) |
| Linear: gust forecast | 1 | 51.4 (35.4 to 63.8) | 40.6 | 17.9 (12.4 to 23.8) |
| Linear: gust forecast + tree share | 2 | 59.6 (48.2 to 69.0) | 51.5 | 9.7 (7.3 to 12.5) |
| Linear: gust + trees + gust × trees | 3 | 60.0 (49.8 to 68.8) | 53.4 | 9.3 (5.4 to 12.9) |
| Linear: wind and trees, 6 inputs | 6 | 64.1 (52.1 to 73.7) | 69.2 | 5.2 (2.8 to 8.1) |
| Linear (ridge) on every input | 64 | 64.8 (52.4 to 74.4) | 68.6 | 4.5 (3.0 to 6.3) |
| Final model (boosted trees) | 64 | 69.3 (57.6 to 78.6) | 71.2 | |

- **Adding tree share to the gust forecast raises error removed from 51.4% to 59.6%.** In that two-input model one
  standard deviation of gust raises the log-odds by 1.36 (range 1.12 to 1.54) and one standard deviation of tree
  share by 0.34 (range 0.19 to 0.49), an odds ratio of 1.40.
- **Six inputs reach 64.1% error removed and a 69.2% hit rate:** gust forecast (+1.06 per SD), chance of 58 mph wind
  (+0.66), tree share (+0.31, range 0.17 to 0.45), population density (−0.19), wind at closest approach and distance
  to the path. This is within two points of the final model's hit rate.
- **The final model's advantage over the best linear model is 4.5 points of error removed** (range 3.0 to 6.3), which
  is what nonlinearity and interactions add.
- The gust × trees interaction is positive (+0.48 per SD) with a range that includes zero (−0.16 to +1.04).
