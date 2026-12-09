# StormSight follow-up analyses

This document reports three additions to the StormSight study: a comparison of the two-stage design with single
unified models, an account of what each input contributes to the outage forecast (with a separate look at every
terrain type from the county U-Net), and a storm-by-storm view of all 46 hurricanes. Every model is scored as in the
main study: leave-one-storm-out over the 46 storms (10,567 storm-county pairs), with error removed and hit rate
weighted by county density, and 95% ranges from a paired bootstrap over storms. The final model scores 69.3% error
removed and a 71.2% hit rate; the same model without any storm input scores 65.0% and 61.3%.

**Summary of findings**

- **The two-stage design is the right one for 46 storms.** Seven unified models (boosted trees and neural networks
  that go from the satellite network straight to county outages) all land within one point of a model with no storm
  information, and 3.6 to 4.9 points of error removed below the two-stage model. A neural network given the
  two-stage storm forecast recovers most of the gap, so the gain comes from the storm forecast step.
- **Three groups of inputs carry the forecast:** the weather model's gust forecast, the county's outage history, and
  the storm path forecast. Removing any one of them and retraining lowers the score by a margin that excludes zero.
- **Terrain is related to outages in the expected direction.** Counties with more and taller trees lose more power in
  the same storm at the same wind; built-up, grassland and cropland counties lose less. The link holds for each
  terrain type separately, survives a spatial regression, and is about twice as steep for tree height inside the
  58 mph wind zone. Its contribution to forecast accuracy is small (0.25 points), since the other county inputs
  already describe much of the same fragility.
- **A one-line rule captures much of the signal.** "Gust forecast above 58 mph" separates counties with a mean of 41%
  of customers out from counties with 7%. A linear model with the gust forecast and tree share reaches 59.6% error
  removed, and six inputs reach 64.1%; the full model's remaining advantage is 5 points.
- **Across storms,** the model's forecast total tracks the real total with a correlation of 0.93, and it is the best
  of the three models on 26 of 46 storms.

---

## 1. One unified model against the two-stage design

**Question.** The pipeline works in two stages: the satellite network and seven weather models produce a storm
forecast (a path, a strength, and the chance of strong wind in each county), and an outage model turns that forecast
and the county's own data into the share of customers out. The alternative is a single model that takes what the
satellite network sees, together with the same weather, county and county U-Net inputs, and outputs county outages
directly, with no storm forecast in between.

**Design.** Seven unified models were built, in two families, and scored exactly like the final model. All use the
satellite network trained on 2000-2015 storms only, which never saw any of the 46 outage storms. None uses NOAA's
hurricane forecast.

| Family | Model | What the outage model receives about the storm |
|---|---|---|
| Boosted trees | Unified, readings | The satellite network's readings at forecast time: storm position relative to the county, motion over the last 12 h, peak wind, pressure, reach of 39/58/74 mph winds toward the county |
| Boosted trees | Unified, embedding | The county's position relative to the storm and 8 principal components of the network's hidden layer |
| Boosted trees | Unified, readings + embedding | Both |
| Boosted trees | Unified, readings, no land maps | Readings, without the county U-Net measures |
| Neural network | Unified, encoder fixed | The satellite picture itself: a global embedding and the encoder's feature map sampled at the county's position |
| Neural network | Unified, end to end | The same, with the picture encoder trained through the outage loss |
| Neural network | Two-stage network (control) | The two-stage storm forecast, with a neural network in place of boosted trees |

The boosted-tree models use the final model's four specifications and loss. The networks use the same loss as the
outage model, squared error on logit(y) with a constant of 0.001, with an MLP head of two hidden layers of 128 units;
the number of epochs is chosen inside each training fold and nothing is chosen on held-out storms.

![Unified and two-stage models](figures/unified.png)

| Model | Error removed | Hit rate | Against two-stage, error removed (95% range) | Against no storm input (95% range) |
|---|---|---|---|---|
| **Two-stage (final model)** | **69.3%** | **71.2%** | | +4.3 (+2.8 to +6.2) |
| Two-stage, one forecast path instead of 200 | 69.1% | 70.1% | −0.2 (−1.3 to +1.2) | +4.1 (+2.1 to +6.3) |
| Two-stage with a neural network as outage model | 67.4% | 71.7% | −1.9 (−3.5 to −0.7) | +2.3 (+0.6 to +4.4) |
| Unified, readings (trees) | 65.7% | 63.1% | −3.6 (−6.5 to −1.7) | +0.6 (−1.3 to +2.5) |
| Unified, readings, no land maps (trees) | 65.7% | 62.3% | −3.6 (−6.6 to −1.7) | +0.6 (−1.3 to +2.6) |
| Unified, embedding (trees) | 65.5% | 61.1% | −3.8 (−6.7 to −1.7) | +0.4 (−1.9 to +2.6) |
| Unified, readings + embedding (trees) | 65.4% | 61.7% | −3.9 (−6.9 to −1.6) | +0.4 (−1.8 to +2.7) |
| Unified network, end to end | 64.8% | 60.9% | −4.6 (−7.3 to −2.0) | −0.3 (−2.4 to +2.3) |
| Unified network, encoder fixed | 64.4% | 61.8% | −4.9 (−7.3 to −2.8) | −0.7 (−2.5 to +1.7) |
| No storm input (boosted trees) | 65.0% | 61.3% | −4.3 (−6.2 to −2.8) | |
| No storm input (neural network) | 64.5% | 64.1% | −4.8 (−7.4 to −2.7) | −0.5 (−2.3 to +1.2) |
| Straight-line path, no forecast model | 62.7% | 57.5% | −6.6 (−11.3 to −3.7) | −2.3 (−6.1 to +0.7) |

**Findings.**

- **Every unified model is level with a model that has no storm input.** The largest gain over it is 0.6 points of
  error removed, with a range that includes zero. All seven are below the two-stage model by 3.6 to 4.9 points of
  error removed and 8 to 10 points of hit rate, and every range excludes zero.
- **The gain belongs to the storm forecast step, not to boosted trees.** The same network that gains nothing from the
  picture gains 2.9 points of error removed (range +1.2 to +4.9) and 7.6 points of hit rate (range +2.6 to +12.7)
  once it is handed the two-stage storm forecast. Its hit rate, 71.7%, equals the final model's.
- **Training the picture encoder end to end adds 0.4 points** over the fixed encoder (range −0.4 to +1.3).
- **The forecast model matters, not just the path idea.** Extending the storm's last 12 hours of motion in a straight
  line scores 62.7%, below a model with no storm input. The weather models' tracks, corrected by the satellite
  readings, are what make the path useful.
- **Boosted trees stay ahead of the network on identical two-stage inputs** by 1.9 points of error removed.

**Why the two-stage design wins here.** A satellite picture shows where the storm is now. Outages depend on where it
will be 12 or more hours later, which is decided by the large-scale winds that steer it. The two-stage design takes
that step from weather models and from the tracks of every Atlantic storm since 2000. A unified model must learn it
from 45 training storms. The inner validation agrees: the unified networks reach their lowest validation loss after 3
to 8 passes over the pictures, against 12 to 14 for the tabular networks.

**Caveats.** This is a result for 46 storms; with several hundred storms carrying outage labels a unified network
could learn the steering step itself. The picture is 1,500 km wide, so 48% of storm-county pairs lie outside it and
are described only by their position relative to the storm; restricted to pairs inside the picture, the ordering is
the same (unified network 62.7%, no storm input 62.7%, two-stage network 68.5%, final model 70.9%). The two-stage
network is trained on forecast-path inputs, while the final model trains on true tracks and predicts over 200
simulated paths, so the two recipes are not identical. A variant with a randomly initialised picture encoder was not
run. The unified models see a single picture; a version given the storm's recent motion from several pictures would
be a step back toward a path forecast, and the readings models, which do receive 12 hours of motion, show that this
alone does not close the gap.

Full architecture and training details of the networks are in `results/SECTION_unified_nn.md`.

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

### 2.6 Ablation of the county U-Net output, one terrain type at a time

The model without any land measure scores 69.04% error removed and a 70.5% hit rate. Each terrain share was added to it alone and the whole model retrained; then each of the nine land measures was removed from the final model in turn.

![Terrain ablation](figures/terrain_ablation.png)

| Added to the model without land measures | Error removed | Hit rate | Change in error removed (95% range) | Change in hit rate (95% range) |
|---|---|---|---|---|
| Trees | 69.17 | 71.6 | +0.13 (−0.08 to +0.38) | +1.11 (−0.82 to +2.52) |
| Shrubland | 69.08 | 70.3 | +0.04 (−0.08 to +0.17) | −0.15 (−1.35 to +1.02) |
| Grassland | 69.15 | 69.8 | +0.11 (−0.07 to +0.32) | −0.64 (−1.72 to +0.98) |
| Cropland | 69.10 | 70.3 | +0.06 (−0.06 to +0.20) | −0.17 (−1.36 to +0.87) |
| Built-up | 69.04 | 70.3 | +0.00 (−0.13 to +0.13) | −0.12 (−1.13 to +1.29) |
| Bare ground | 69.07 | 70.4 | +0.03 (−0.08 to +0.16) | −0.04 (−1.13 to +1.24) |
| Open water | 69.07 | 70.5 | +0.04 (−0.06 to +0.14) | +0.01 (−1.27 to +1.35) |
| Wetland (herbaceous) | 69.03 | 70.4 | −0.01 (−0.16 to +0.14) | −0.10 (−1.13 to +1.08) |
| Mean tree height | 69.15 | 71.5 | +0.12 (−0.06 to +0.31) | +1.03 (−0.75 to +2.36) |
| All terrain shares and tree height (instead of the nine measures) | 69.24 | 71.9 | +0.20 (−0.09 to +0.56) | +1.39 (−0.94 to +2.83) |
| Nine measures plus all terrain shares | 69.34 | 71.2 | +0.30 (−0.02 to +0.69) | +0.70 (−1.78 to +2.78) |
| The nine land measures (final model) | 69.29 | 71.2 | +0.25 (−0.02 to +0.55) | +0.70 (−1.63 to +2.38) |

| Removed from the final model | Error removed | Hit rate | Change in error removed (95% range) | Change in hit rate (95% range) |
|---|---|---|---|---|
| Share of land under trees | 69.33 | 70.9 | +0.03 (−0.06 to +0.14) | −0.27 (−1.70 to +0.98) |
| Mean height of trees | 69.36 | 71.0 | +0.07 (−0.02 to +0.17) | −0.16 (−1.45 to +0.75) |
| Share under trees taller than 10 m | 69.30 | 71.1 | +0.00 (−0.08 to +0.09) | −0.07 (−1.49 to +1.43) |
| Share of built-up land | 69.33 | 70.8 | +0.03 (−0.06 to +0.14) | −0.35 (−1.29 to +0.97) |
| Share of built-up land within 30 m of trees | 69.28 | 71.1 | −0.02 (−0.10 to +0.10) | −0.07 (−1.53 to +1.45) |
| Share of built-up land within 30 m of tall trees | 69.26 | 70.4 | −0.03 (−0.14 to +0.07) | −0.74 (−1.48 to +0.76) |
| Share of land that is trees within 30 m of built-up land | 69.28 | 70.5 | −0.02 (−0.09 to +0.08) | −0.64 (−1.26 to +1.38) |
| Share of open water | 69.31 | 71.0 | +0.02 (−0.06 to +0.10) | −0.14 (−1.20 to +1.01) |
| Share of cropland | 69.29 | 71.5 | −0.00 (−0.07 to +0.10) | +0.30 (−1.28 to +1.14) |

- **Trees and tree height are the terrain types that help the forecast most when added alone** (+0.13 and +0.12
  points of error removed, +1.1 and +1.0 points of hit rate), followed by grassland (+0.11). Built-up land, water,
  wetland, shrubland and bare ground add nothing alone. This is the same ordering as the correlations in 2.4.
- **No single terrain type has a range that excludes zero.** The plain shares of every type together add 0.20 points
  (range −0.09 to +0.56) and the nine measures add 0.25; using both adds 0.30. The nine measures, which describe trees
  next to built-up land, do slightly better than plain shares, and the difference between them is not measurable.
- **No single one of the nine measures is necessary.** Removing any one changes error removed by −0.03 to +0.07
  points. The measures describe the same tree cover in overlapping ways, so the model recovers each from the others.
- **Why a clear correlation gives a small forecast gain.** Terrain is fixed for a county, and the county's outage
  history already records how it fared in past weather. The likely reason the forecast gains little from being told about
  the trees is that they are already part of why the history looks as it does.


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

---

## 3. Every storm, one by one, and what separates comparable storms

All numbers come from the headline run: 46 storms, 10,567 storm-and-county cases, forecasts made about half a day
before landfall, each storm forecast by models trained on the other 45. Script: `followup/storms.py`.

### 3.1 Pictures and maps of all 46 storms

- `figures/storm_grid_satellite.png`: the infrared satellite picture of every storm at the time its forecast was
  made, labelled with the landfall wind and the hours before landfall. These are the pictures the satellite network
  reads. They range from clear eyes (Michael 2018, Laura 2020, Ian 2022) to loose cloud clusters with no visible
  centre (Emily 2017, Imelda 2019, Danny 2021).
- `figures/storm_grid_maps_1.png` to `storm_grid_maps_4.png`: for every storm, the real outage map beside the
  StormSight forecast on one colour scale, with the real path (black) and the StormSight forecast path (blue).
  The blue line includes the satellite network's earlier readings, which is why it is jagged for a few weak
  storms (Colin 2022, Henri 2021, Emily 2017).
- `results/storm_summary.csv` and `storm_summary.md`: one row and one sentence per storm.

![Satellite pictures of the 46 storms](figures/storm_grid_satellite.png)

![Real and forecast outage maps, storms 1 to 12](figures/storm_grid_maps_1.png)

The other three pages of maps are `figures/storm_grid_maps_2.png` to `storm_grid_maps_4.png`.

### 3.2 What the per-storm table shows

- **StormSight has the lowest error of the three models on 26 storms, the NOAA-fed model on 17 and the weather-only
  model on 3.** Head to head, StormSight has lower error than the NOAA-fed model on 28 of 46 storms.
- **The outages are concentrated in a few storms.** 13 storms put more than a million customers out; together they
  hold 80% of all customers out. The five storms with the most counties above 20% hold half of all such counties.
- **StormSight finds the right places in the big storms.** In the 17 storms with 30 or more counties above 20%, 1,060
  of 1,483 such counties (71%) are in its top list. In the 19 storms with 1 to 12 such counties, only 28 of 125 (22%)
  are. The hit rate is therefore a statement about large events; isolated severe counties in weak storms are
  mostly missed.
- **Totals are forecast too low.** Summed over all storms StormSight forecasts 44.5 million customers out against
  56.6 million real (79%); the NOAA-fed model forecasts 40.9 million (72%). StormSight is below the real total in
  33 of 46 storms, and in 12 of the 13 storms above a million customers (median forecast 73% of the real total).
- **Largest misses.** Too low: Isaias 2020 (34% of the real total; the outages were in the dense Northeast, far up
  the path), Alberto 2018 (40%), Nicholas 2021 (43%), Imelda 2019 (44%), Beryl 2024 (47%; Houston). Too high:
  Nicole 2022 (3.0 times the real total) and Eta 2020 (1.6 times), both late-season Florida storms.
- **Where StormSight and the NOAA-fed model differ most.** StormSight is better by more than 2 customers per 100
  on Helene 2024, Matthew 2016 and Harvey 2017. The NOAA-fed model is better by more than 2 on Nicole 2022 and
  Francine 2024.
- **Ranking counties within a storm works in every storm.** The within-storm rank correlation between forecast and
  real outage has a median of 0.63 (range 0.24 to 0.87).

### 3.3 Storms with comparable wind inputs and different outages

![Comparable storms](figures/comparable_storms.png)

`figures/comparable_storms.png`, `results/comparable_storms.md` (top pairs), `comparable_storms.csv` (all 166 pairs),
`storm_level.csv` (the storm-level inputs and outcomes), `comparable_stats.csv`.

Each storm was described by five wind inputs known at forecast time: the satellite network's wind reading, the
peak wind on the forecast path, the gust forecast within 100 km of the path, the 90th-percentile gust forecast
over the storm's counties, and the customer-weighted chance of 58 mph wind. Two storms are called comparable when
these differ by at most half a standard deviation on average. That gives 166 of 1,035 pairs. The outcome is the
share of customers out within 100 km of the forecast path.

- **Comparable wind does not mean comparable outage.** 62 of the 166 comparable pairs differ by 5 points of outage
  or more. Examples: Beryl 2024 (62% out) against Nate 2017 (4%), Henri 2021 (7%) and Hermine 2016 (9%); Ida 2021
  (69%) and Laura 2020 (46%) against Harvey 2017 (5%); Matthew 2016 (66%) against Dorian 2019 (29%); Zeta 2020
  (36%) against Nate 2017 (4%).
- **StormSight usually names the worse storm but understates the gap.** It forecast the right storm as the worse
  one in 74% of those 62 pairs (67% of all comparable pairs). Its forecast gap was only about a quarter of the real
  gap (median 24%). Ida against Harvey is a pair it gets right (73% vs 9% forecast); Beryl is the storm it misses
  (28% forecast, 62% real).
- **No single other input explains the gaps.** Among comparable pairs with a gap of 2 points or more (88 pairs),
  the worse storm had wetter soil in 51%, more tree cover in 50%, more customers near the path in 56%, denser
  counties in 55%, a worse outage history in 58% and a higher forward speed in 41%. All are close to a coin flip.
  The only differences with any correlation to the size of the gap are outage history (+0.26) and month (−0.22,
  earlier in the season is worse). The gaps are specific to the storm and place (for example which city the core
  crossed), not to one measured factor.
- **Storm totals are forecast well in relative terms.** Across the 46 storms, the correlation between the forecast
  and real share of customers out is 0.93 (0.92 on the log scale, rank correlation 0.88). On the log scale
  StormSight explains 80% of the storm-to-storm variance, the NOAA-fed model 76%, the weather-only model 70%, and a
  straight-line fit on the five wind inputs alone 63% (each storm left out in turn).
- **How much storms differ beyond their inputs.** 16% of the variance of the outage (logit scale) lies between
  storms and 84% between counties within a storm. After StormSight's forecast is subtracted, 7% of the remaining
  error variance still lies between storms (8% for the weather-only model, 6% for the NOAA-fed model). So about
  one fourteenth of what the model misses is a whole-storm effect that no county-level input captured; the rest is
  county-to-county error within storms.

### 3.4 Caveats

- These are 46 storms; the pair comparisons reuse the same storms many times (Beryl appears in five of the top
  seven pairs), so they are illustrations, not independent tests.
- "Comparable" depends on the five inputs and the half-standard-deviation cut-off chosen here. Storm size and
  where the core meets dense counties are not in the five numbers.
- Harvey 2017 shows only 5% of customers out near the path at 132 mph. Its damage was mostly flooding, and outage
  reporting for Texas in 2017 may be incomplete; pairs that include Harvey should be read with that in mind.
- The "top list" behind the caught counts is pooled over all storms (1,739 cases, the number truly above 20%), the
  same list as the hit rate. Within a weak storm a county can be ranked first and still not make the pooled list.
- Customers out is the forecast share times the county's customer count, summed. Peaks in different counties need
  not happen at the same hour, so these sums are larger than a storm's simultaneous peak.
- The per-storm sentences are generated from the table, with no outside facts.

### 3.5 Summary of each storm

Forecasts made about half a day before landfall, each by models trained on the other 45 storms. Error = density-weighted mean absolute error in customers per 100. "Caught" = counties above 20% that are in StormSight's pooled top list (the list behind the hit rate).

| Storm | Landfall | Wind (mph) | Counties | Customers out: true / StormSight / NOAA-fed | Over 20%: true / caught | Error: StormSight / NOAA-fed / weather | Rank corr. | Best |
|---|---|---|---|---|---|---|---|---|
| Colin 2016 | 2016-06-07 | 52 | 266 | 188 k / 161 k / 204 k | 5 / 0 | 1.3 / 1.6 / 1.8 | 0.51 | StormSight |
| Hermine 2016 | 2016-09-02 | 81 | 418 | 878 k / 946 k / 790 k | 37 / 23 | 1.4 / 1.3 / 2.2 | 0.74 | NOAA-fed |
| Matthew 2016 | 2016-10-08 | 86 | 228 | 3.43 M / 1.81 M / 1.48 M | 103 / 71 | 16.2 / 18.4 / 16.7 | 0.84 | StormSight |
| Cindy 2017 | 2017-06-22 | 52 | 148 | 91 k / 77 k / 87 k | 4 / 0 | 1.5 / 1.6 / 1.5 | 0.71 | StormSight |
| Emily 2017 | 2017-07-31 | 58 | 55 | 113 k / 147 k / 89 k | 0 / 0 | 0.9 / 0.8 / 0.9 | 0.30 | NOAA-fed |
| Harvey 2017 | 2017-08-26 | 132 | 189 | 265 k / 228 k / 637 k | 18 / 4 | 3.8 / 6.0 / 3.8 | 0.68 | StormSight |
| Irma 2017 | 2017-09-10 | 132 | 250 | 8.36 M / 6.66 M / 5.80 M | 162 / 134 | 21.5 / 22.6 / 23.4 | 0.87 | StormSight |
| Nate 2017 | 2017-10-08 | 86 | 172 | 139 k / 173 k / 294 k | 6 / 1 | 2.7 / 4.0 / 3.0 | 0.54 | StormSight |
| Alberto 2018 | 2018-05-28 | 46 | 98 | 102 k / 41 k / 43 k | 7 / 1 | 3.0 / 3.1 / 3.1 | 0.58 | StormSight |
| Gordon 2018 | 2018-09-03 | 52 | 158 | 203 k / 223 k / 165 k | 4 / 2 | 1.4 / 1.5 / 1.4 | 0.54 | Weather only |
| Florence 2018 | 2018-09-14 | 92 | 256 | 1.03 M / 742 k / 842 k | 36 / 30 | 4.6 / 5.0 / 5.8 | 0.72 | StormSight |
| Michael 2018 | 2018-10-10 | 161 | 593 | 2.65 M / 1.62 M / 1.73 M | 176 / 89 | 4.8 / 5.0 / 5.0 | 0.77 | StormSight |
| Barry 2019 | 2019-07-13 | 75 | 177 | 350 k / 255 k / 187 k | 22 / 11 | 3.1 / 3.4 / 4.5 | 0.74 | StormSight |
| Dorian 2019 | 2019-09-06 | 98 | 140 | 718 k / 546 k / 492 k | 35 / 20 | 5.4 / 4.5 / 5.4 | 0.75 | NOAA-fed |
| Imelda 2019 | 2019-09-17 | 46 | 67 | 119 k / 53 k / 43 k | 4 / 0 | 2.1 / 2.3 / 2.3 | 0.60 | StormSight |
| Bertha 2020 | 2020-05-27 | 52 | 100 | 103 k / 68 k / 60 k | 0 / 0 | 1.8 / 1.7 / 1.8 | 0.36 | NOAA-fed |
| Cristobal 2020 | 2020-06-07 | 52 | 224 | 251 k / 153 k / 183 k | 11 / 1 | 2.0 / 2.1 / 2.3 | 0.58 | StormSight |
| Fay 2020 | 2020-07-10 | 52 | 217 | 286 k / 240 k / 262 k | 0 / 0 | 0.6 / 0.6 / 1.0 | 0.36 | NOAA-fed |
| Hanna 2020 | 2020-07-25 | 92 | 41 | 290 k / 326 k / 235 k | 10 / 8 | 8.2 / 8.5 / 8.9 | 0.67 | StormSight |
| Isaias 2020 | 2020-08-04 | 92 | 524 | 5.54 M / 1.87 M / 1.84 M | 129 / 63 | 7.7 / 7.2 / 8.0 | 0.72 | NOAA-fed |
| Laura 2020 | 2020-08-27 | 150 | 253 | 1.10 M / 1.04 M / 1.24 M | 70 / 61 | 6.7 / 7.5 / 6.8 | 0.77 | StormSight |
| Sally 2020 | 2020-09-16 | 109 | 166 | 708 k / 500 k / 361 k | 22 / 14 | 5.6 / 6.4 / 7.9 | 0.65 | StormSight |
| Beta 2020 | 2020-09-22 | 52 | 80 | 64 k / 75 k / 86 k | 0 / 0 | 0.9 / 1.0 / 1.0 | 0.47 | StormSight |
| Delta 2020 | 2020-10-09 | 98 | 205 | 915 k / 847 k / 830 k | 63 / 53 | 5.5 / 4.6 / 7.1 | 0.84 | NOAA-fed |
| Zeta 2020 | 2020-10-28 | 115 | 848 | 3.77 M / 3.60 M / 3.08 M | 140 / 107 | 3.8 / 3.8 / 4.2 | 0.72 | StormSight |
| Eta 2020 | 2020-11-09 | 63 | 203 | 319 k / 500 k / 411 k | 8 / 0 | 2.7 / 2.3 / 2.7 | 0.46 | NOAA-fed |
| Claudette 2021 | 2021-06-19 | 46 | 347 | 276 k / 260 k / 224 k | 12 / 0 | 1.8 / 1.7 / 1.8 | 0.48 | NOAA-fed |
| Danny 2021 | 2021-06-28 | 40 | 112 | 47 k / 46 k / 49 k | 1 / 0 | 1.1 / 1.2 / 1.1 | 0.24 | StormSight |
| Elsa 2021 | 2021-07-07 | 63 | 676 | 1.25 M / 661 k / 799 k | 26 / 1 | 1.2 / 1.3 / 1.2 | 0.44 | Weather only |
| Fred 2021 | 2021-08-16 | 63 | 180 | 180 k / 122 k / 103 k | 9 / 3 | 1.6 / 1.6 / 1.6 | 0.57 | NOAA-fed |
| Henri 2021 | 2021-08-22 | 63 | 92 | 268 k / 330 k / 472 k | 1 / 1 | 0.6 / 0.7 / 0.6 | 0.61 | StormSight |
| Ida 2021 | 2021-08-29 | 150 | 389 | 1.95 M / 1.72 M / 1.82 M | 53 / 47 | 1.4 / 1.4 / 1.8 | 0.64 | StormSight |
| Mindy 2021 | 2021-09-09 | 58 | 151 | 128 k / 83 k / 72 k | 10 / 0 | 1.6 / 1.6 / 1.6 | 0.49 | NOAA-fed |
| Nicholas 2021 | 2021-09-14 | 75 | 98 | 539 k / 231 k / 162 k | 10 / 6 | 6.4 / 6.9 / 7.0 | 0.57 | StormSight |
| Colin 2022 | 2022-07-01 | 40 | 151 | 212 k / 102 k / 187 k | 5 / 0 | 2.2 / 2.4 / 2.3 | 0.38 | StormSight |
| Ian 2022 | 2022-09-28 | 127 | 201 | 3.93 M / 4.37 M / 3.12 M | 59 / 24 | 13.2 / 14.1 / 16.7 | 0.39 | StormSight |
| Nicole 2022 | 2022-11-10 | 75 | 146 | 561 k / 1.66 M / 1.23 M | 7 / 5 | 12.2 / 9.5 / 17.4 | 0.73 | NOAA-fed |
| Harold 2023 | 2023-08-22 | 58 | 46 | 73 k / 41 k / 41 k | 7 / 0 | 2.6 / 2.6 / 2.6 | 0.61 | Weather only |
| Idalia 2023 | 2023-08-30 | 115 | 292 | 954 k / 817 k / 700 k | 59 / 43 | 3.4 / 3.1 / 4.6 | 0.74 | NOAA-fed |
| Ophelia 2023 | 2023-09-23 | 69 | 203 | 236 k / 263 k / 264 k | 17 / 10 | 2.6 / 2.7 / 4.0 | 0.70 | StormSight |
| Beryl 2024 | 2024-07-08 | 92 | 130 | 2.90 M / 1.36 M / 1.55 M | 41 / 32 | 12.4 / 11.3 / 12.2 | 0.82 | NOAA-fed |
| Debby 2024 | 2024-08-05 | 81 | 326 | 976 k / 513 k / 615 k | 34 / 17 | 3.7 / 3.7 / 3.9 | 0.60 | NOAA-fed |
| Francine 2024 | 2024-09-11 | 104 | 115 | 527 k / 716 k / 520 k | 26 / 23 | 8.1 / 5.6 / 7.9 | 0.84 | NOAA-fed |
| Helene 2024 | 2024-09-27 | 138 | 664 | 5.88 M / 5.41 M / 4.58 M | 255 / 219 | 9.8 / 12.1 / 11.4 | 0.86 | StormSight |
| Milton 2024 | 2024-10-10 | 115 | 50 | 3.60 M / 2.61 M / 2.70 M | 31 / 27 | 13.7 / 15.0 / 21.5 | 0.84 | StormSight |
| Chantal 2025 | 2025-07-06 | 52 | 122 | 176 k / 233 k / 179 k | 4 / 0 | 2.4 / 2.1 / 2.9 | 0.37 | NOAA-fed |

## One sentence per storm

- **Colin 2016.** A moderate outage: 188,000 customers out across 266 counties at 52 mph landfall wind. StormSight forecast 161,000, within 14% of the total. Of 5 counties above 20%, 0 were in its top list. Error 1.3 per 100 against 1.6 for the NOAA-fed model (StormSight better).
- **Hermine 2016.** A large outage: 878,000 customers out across 418 counties at 81 mph landfall wind. StormSight forecast 946,000, within 8% of the total. Of 37 counties above 20%, 23 were in its top list. Error 1.4 per 100 against 1.3 for the NOAA-fed model (NOAA-fed better).
- **Matthew 2016.** A very large outage: 3.43 million customers out across 228 counties at 86 mph landfall wind. StormSight forecast 1.81 million, too low by 47%. Of 103 counties above 20%, 71 were in its top list. Error 16.2 per 100 against 18.4 for the NOAA-fed model (StormSight better).
- **Cindy 2017.** A moderate outage: 91,000 customers out across 148 counties at 52 mph landfall wind. StormSight forecast 77,000, within 15% of the total. Of 4 counties above 20%, 0 were in its top list. Error 1.5 per 100 against 1.6 for the NOAA-fed model (StormSight better).
- **Emily 2017.** A moderate outage: 113,000 customers out across 55 counties at 58 mph landfall wind. StormSight forecast 147,000, within 31% of the total. No county passed 20% and none was flagged. Error 0.9 per 100 against 0.8 for the NOAA-fed model (NOAA-fed better).
- **Harvey 2017.** A large outage: 265,000 customers out across 189 counties at 132 mph landfall wind. StormSight forecast 228,000, within 14% of the total. Of 18 counties above 20%, 4 were in its top list. Error 3.8 per 100 against 6.0 for the NOAA-fed model (StormSight better).
- **Irma 2017.** A very large outage: 8.36 million customers out across 250 counties at 132 mph landfall wind. StormSight forecast 6.66 million, within 20% of the total. Of 162 counties above 20%, 134 were in its top list. Error 21.5 per 100 against 22.6 for the NOAA-fed model (StormSight better).
- **Nate 2017.** A moderate outage: 139,000 customers out across 172 counties at 86 mph landfall wind. StormSight forecast 173,000, within 24% of the total. Of 6 counties above 20%, 1 was in its top list. Error 2.7 per 100 against 4.0 for the NOAA-fed model (StormSight better).
- **Alberto 2018.** A moderate outage: 102,000 customers out across 98 counties at 46 mph landfall wind. StormSight forecast 41,000, too low by 60%. Of 7 counties above 20%, 1 was in its top list. Error 3.0 per 100 against 3.1 for the NOAA-fed model (StormSight better).
- **Gordon 2018.** A moderate outage: 203,000 customers out across 158 counties at 52 mph landfall wind. StormSight forecast 223,000, within 10% of the total. Of 4 counties above 20%, 2 were in its top list. Error 1.4 per 100 against 1.5 for the NOAA-fed model (StormSight better).
- **Florence 2018.** A very large outage: 1.03 million customers out across 256 counties at 92 mph landfall wind. StormSight forecast 742,000, within 28% of the total. Of 36 counties above 20%, 30 were in its top list. Error 4.6 per 100 against 5.0 for the NOAA-fed model (StormSight better).
- **Michael 2018.** A very large outage: 2.65 million customers out across 593 counties at 161 mph landfall wind. StormSight forecast 1.62 million, too low by 39%. Of 176 counties above 20%, 89 were in its top list. Error 4.8 per 100 against 5.0 for the NOAA-fed model (StormSight better).
- **Barry 2019.** A large outage: 350,000 customers out across 177 counties at 75 mph landfall wind. StormSight forecast 255,000, within 27% of the total. Of 22 counties above 20%, 11 were in its top list. Error 3.1 per 100 against 3.4 for the NOAA-fed model (StormSight better).
- **Dorian 2019.** A large outage: 718,000 customers out across 140 counties at 98 mph landfall wind. StormSight forecast 546,000, within 24% of the total. Of 35 counties above 20%, 20 were in its top list. Error 5.4 per 100 against 4.5 for the NOAA-fed model (NOAA-fed better).
- **Imelda 2019.** A moderate outage: 119,000 customers out across 67 counties at 46 mph landfall wind. StormSight forecast 53,000, too low by 56%. Of 4 counties above 20%, 0 were in its top list. Error 2.1 per 100 against 2.3 for the NOAA-fed model (StormSight better).
- **Bertha 2020.** A moderate outage: 103,000 customers out across 100 counties at 52 mph landfall wind. StormSight forecast 68,000, too low by 34%. No county passed 20%, but 1 was in its top list (a false alarm). Error 1.8 per 100 against 1.7 for the NOAA-fed model (NOAA-fed better).
- **Cristobal 2020.** A large outage: 251,000 customers out across 224 counties at 52 mph landfall wind. StormSight forecast 153,000, too low by 39%. Of 11 counties above 20%, 1 was in its top list. Error 2.0 per 100 against 2.1 for the NOAA-fed model (StormSight better).
- **Fay 2020.** A large outage: 286,000 customers out across 217 counties at 52 mph landfall wind. StormSight forecast 240,000, within 16% of the total. No county passed 20%, but 1 was in its top list (a false alarm). Error 0.6 per 100 against 0.6 for the NOAA-fed model (level).
- **Hanna 2020.** A large outage: 290,000 customers out across 41 counties at 92 mph landfall wind. StormSight forecast 326,000, within 13% of the total. Of 10 counties above 20%, 8 were in its top list. Error 8.2 per 100 against 8.5 for the NOAA-fed model (StormSight better).
- **Isaias 2020.** A very large outage: 5.54 million customers out across 524 counties at 92 mph landfall wind. StormSight forecast 1.87 million, too low by 66%. Of 129 counties above 20%, 63 were in its top list. Error 7.7 per 100 against 7.2 for the NOAA-fed model (NOAA-fed better).
- **Laura 2020.** A very large outage: 1.10 million customers out across 253 counties at 150 mph landfall wind. StormSight forecast 1.04 million, within 5% of the total. Of 70 counties above 20%, 61 were in its top list. Error 6.7 per 100 against 7.5 for the NOAA-fed model (StormSight better).
- **Sally 2020.** A large outage: 708,000 customers out across 166 counties at 109 mph landfall wind. StormSight forecast 500,000, within 29% of the total. Of 22 counties above 20%, 14 were in its top list. Error 5.6 per 100 against 6.4 for the NOAA-fed model (StormSight better).
- **Beta 2020.** A moderate outage: 64,000 customers out across 80 counties at 52 mph landfall wind. StormSight forecast 75,000, within 18% of the total. No county passed 20% and none was flagged. Error 0.9 per 100 against 1.0 for the NOAA-fed model (level).
- **Delta 2020.** A large outage: 915,000 customers out across 205 counties at 98 mph landfall wind. StormSight forecast 847,000, within 7% of the total. Of 63 counties above 20%, 53 were in its top list. Error 5.5 per 100 against 4.6 for the NOAA-fed model (NOAA-fed better).
- **Zeta 2020.** A very large outage: 3.77 million customers out across 848 counties at 115 mph landfall wind. StormSight forecast 3.60 million, within 5% of the total. Of 140 counties above 20%, 107 were in its top list. Error 3.8 per 100 against 3.8 for the NOAA-fed model (level).
- **Eta 2020.** A large outage: 319,000 customers out across 203 counties at 63 mph landfall wind. StormSight forecast 500,000, too high by a factor of 1.6. Of 8 counties above 20%, 0 were in its top list. Error 2.7 per 100 against 2.3 for the NOAA-fed model (NOAA-fed better).
- **Claudette 2021.** A large outage: 276,000 customers out across 347 counties at 46 mph landfall wind. StormSight forecast 260,000, within 6% of the total. Of 12 counties above 20%, 0 were in its top list. Error 1.8 per 100 against 1.7 for the NOAA-fed model (NOAA-fed better).
- **Danny 2021.** A small outage: 47,000 customers out across 112 counties at 40 mph landfall wind. StormSight forecast 46,000, within 2% of the total. Of 1 counties above 20%, 0 were in its top list. Error 1.1 per 100 against 1.2 for the NOAA-fed model (level).
- **Elsa 2021.** A very large outage: 1.25 million customers out across 676 counties at 63 mph landfall wind. StormSight forecast 661,000, too low by 47%. Of 26 counties above 20%, 1 was in its top list. Error 1.2 per 100 against 1.3 for the NOAA-fed model (StormSight better).
- **Fred 2021.** A moderate outage: 180,000 customers out across 180 counties at 63 mph landfall wind. StormSight forecast 122,000, within 32% of the total. Of 9 counties above 20%, 3 were in its top list. Error 1.6 per 100 against 1.6 for the NOAA-fed model (level).
- **Henri 2021.** A large outage: 268,000 customers out across 92 counties at 63 mph landfall wind. StormSight forecast 330,000, within 23% of the total. Of 1 counties above 20%, 1 was in its top list. Error 0.6 per 100 against 0.7 for the NOAA-fed model (StormSight better).
- **Ida 2021.** A very large outage: 1.95 million customers out across 389 counties at 150 mph landfall wind. StormSight forecast 1.72 million, within 12% of the total. Of 53 counties above 20%, 47 were in its top list. Error 1.4 per 100 against 1.4 for the NOAA-fed model (StormSight better).
- **Mindy 2021.** A moderate outage: 128,000 customers out across 151 counties at 58 mph landfall wind. StormSight forecast 83,000, too low by 35%. Of 10 counties above 20%, 0 were in its top list. Error 1.6 per 100 against 1.6 for the NOAA-fed model (level).
- **Nicholas 2021.** A large outage: 539,000 customers out across 98 counties at 75 mph landfall wind. StormSight forecast 231,000, too low by 57%. Of 10 counties above 20%, 6 were in its top list. Error 6.4 per 100 against 6.9 for the NOAA-fed model (StormSight better).
- **Colin 2022.** A moderate outage: 212,000 customers out across 151 counties at 40 mph landfall wind. StormSight forecast 102,000, too low by 52%. Of 5 counties above 20%, 0 were in its top list. Error 2.2 per 100 against 2.4 for the NOAA-fed model (StormSight better).
- **Ian 2022.** A very large outage: 3.93 million customers out across 201 counties at 127 mph landfall wind. StormSight forecast 4.37 million, within 11% of the total. Of 59 counties above 20%, 24 were in its top list. Error 13.2 per 100 against 14.1 for the NOAA-fed model (StormSight better).
- **Nicole 2022.** A large outage: 561,000 customers out across 146 counties at 75 mph landfall wind. StormSight forecast 1.66 million, too high by a factor of 3.0. Of 7 counties above 20%, 5 were in its top list. Error 12.2 per 100 against 9.5 for the NOAA-fed model (NOAA-fed better).
- **Harold 2023.** A moderate outage: 73,000 customers out across 46 counties at 58 mph landfall wind. StormSight forecast 41,000, too low by 43%. Of 7 counties above 20%, 0 were in its top list. Error 2.6 per 100 against 2.6 for the NOAA-fed model (level).
- **Idalia 2023.** A large outage: 954,000 customers out across 292 counties at 115 mph landfall wind. StormSight forecast 817,000, within 14% of the total. Of 59 counties above 20%, 43 were in its top list. Error 3.4 per 100 against 3.1 for the NOAA-fed model (NOAA-fed better).
- **Ophelia 2023.** A moderate outage: 236,000 customers out across 203 counties at 69 mph landfall wind. StormSight forecast 263,000, within 12% of the total. Of 17 counties above 20%, 10 were in its top list. Error 2.6 per 100 against 2.7 for the NOAA-fed model (StormSight better).
- **Beryl 2024.** A very large outage: 2.90 million customers out across 130 counties at 92 mph landfall wind. StormSight forecast 1.36 million, too low by 53%. Of 41 counties above 20%, 32 were in its top list. Error 12.4 per 100 against 11.3 for the NOAA-fed model (NOAA-fed better).
- **Debby 2024.** A large outage: 976,000 customers out across 326 counties at 81 mph landfall wind. StormSight forecast 513,000, too low by 47%. Of 34 counties above 20%, 17 were in its top list. Error 3.7 per 100 against 3.7 for the NOAA-fed model (level).
- **Francine 2024.** A large outage: 527,000 customers out across 115 counties at 104 mph landfall wind. StormSight forecast 716,000, within 36% of the total. Of 26 counties above 20%, 23 were in its top list. Error 8.1 per 100 against 5.6 for the NOAA-fed model (NOAA-fed better).
- **Helene 2024.** A very large outage: 5.88 million customers out across 664 counties at 138 mph landfall wind. StormSight forecast 5.41 million, within 8% of the total. Of 255 counties above 20%, 219 were in its top list. Error 9.8 per 100 against 12.1 for the NOAA-fed model (StormSight better).
- **Milton 2024.** A very large outage: 3.60 million customers out across 50 counties at 115 mph landfall wind. StormSight forecast 2.61 million, within 27% of the total. Of 31 counties above 20%, 27 were in its top list. Error 13.7 per 100 against 15.0 for the NOAA-fed model (StormSight better).
- **Chantal 2025.** A moderate outage: 176,000 customers out across 122 counties at 52 mph landfall wind. StormSight forecast 233,000, within 32% of the total. Of 4 counties above 20%, 0 were in its top list. Error 2.4 per 100 against 2.1 for the NOAA-fed model (NOAA-fed better).

## Totals

- Lowest error on: StormSight 26 storms, NOAA-fed 17 storms, Weather only 3 storms.
- StormSight has lower error than the NOAA-fed model on 28 of 46 storms.
- Customers out over all storms: true 56.6 M, StormSight 44.5 M (79% of the true total), NOAA-fed 40.9 M.
- Storms with at least one county above 20%: 42; the five largest hold 50% of all such counties.

---

## 4. Limits that apply throughout

- **46 storms.** Every range is a bootstrap over storms and is wide. Orderings supported by a range that excludes
  zero are stated as findings; the others are reported as measured.
- **Correlation and regression results are associations.** Tree cover is not assigned at random: forested counties
  differ from open ones in line construction, utility type and location. The storm fixed effects, wind controls and
  spatial models remove the main alternative explanations but not every one.
- **Ablation measures necessity given the other inputs,** and attribution measures reliance of one fitted model. An
  input with a small ablation effect can still be closely related to outages, as terrain is.
- **The terrain analyses use county averages** of 8 map tiles per county, not the land along each power line.
- **Synthetic counties** (extreme or invented counties passed through the model) are not part of this document.

## 5. Files and how to rerun

Everything is in `followup/`. Scripts are run from the repository root with `.venv/bin/python followup/<script>`.
XGBoost scripts and PyTorch scripts are separate processes.

| Script | Produces |
|---|---|
| `export_table.py` | `data/table.parquet`, `data/headline_pred.parquet` (final-model inputs and forecasts for the other scripts) |
| `sat_features.py` (PyTorch) | `data/sat_features.parquet` (satellite network readings and features per storm) |
| `unified_xgb.py` | `results/unified_xgb.csv`, `pred_unified_xgb.parquet` |
| `unified_nn.py`, `nnlib.py` (PyTorch) | `results/pred_unified_nn.parquet`, `unified_nn_scores.csv`, `unified_nn_pairs.csv`, `SECTION_unified_nn.md` |
| `ablation.py` | `results/ablation_groups.csv` (remove, alone, build-up) |
| `attribution.py` | `results/attribution_inputs.csv`, `attribution_groups.csv`, `data/shap.parquet` |
| `correlations.py`, `correlations.py terrain` | `results/correlations_inputs.csv`, `correlations_terrain.csv`, `terrain_by_wind.csv`, `terrain_interaction.csv` |
| `terrain_tiles.py` (PyTorch) | `data/terrain_tiles.parquet` (terrain shares per tile from the county U-Net) |
| `spatial.py` | `results/spatial_regression.csv`, `spatial_summary.csv` |
| `terrain_ablation.py` | `results/ablation_terrain.csv` |
| `simple_models.py` | `results/simple_models.csv`, `simple_rules.txt`, `simple_linear_coefs.csv` |
| `storms.py` | `figures/storm_grid_*.png`, `comparable_storms.png`, `results/storm_summary.*`, `comparable_storms.*`, `storm_level.csv` |
| `figures.py` | the other figures in `figures/` |
| `scoring.py`, `fu.py` | shared scoring and model-running helpers |
