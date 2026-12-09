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
