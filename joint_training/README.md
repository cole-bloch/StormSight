# Joint training: the three networks trained together with the outage model

**Status:** design only. Nothing has been run. Written 2026-12-09.

## The idea

- **Today:** each network is trained against its own answer key.
  - Satellite CNN: HURDAT2 position, wind, pressure and radii.
  - Boundary U-Net: HURDAT2 wind radii and cloud edges.
  - County U-Net: WorldCover land cover and Meta canopy height.
  - Only the outage XGBoost is trained against EAGLE-I outages.
- **Joint training:** the three networks are also graded on the final outage error, so they learn what matters for
  outages, not only what matters for drawing the storm or the land.
- **The pipeline doesn't change:** satellite CNN → boundary U-Net → storm forecast → 200 paths → outage model, with
  the county U-Net's land measures going into the outage model.

## How this differs from Anthony's unified models (`followup/`, branch `anthony_cnn`)

| | Anthony's unified network (`nn_unified_e2e`) | Joint training (this design) |
|---|---|---|
| Storm forecast step | Removed: satellite picture → county outage directly | Kept |
| Networks trained by the outage error | Satellite CNN only | Satellite CNN, boundary U-Net, county U-Net |
| Each network's own loss | Dropped | Kept, alongside the outage loss |
| Final outage model | A neural network | The four-XGBoost average, refitted |
| Result (A 12 h, 46 storms) | 64.8% error removed, level with no storm input (65.0%) | Not run |

- **What Anthony's result shows:** removing the storm-forecast step fails. A picture shows where the storm is now,
  not where it will be in 15 h, and 45 storms are too few to learn that.
- **What it doesn't test:** training the current pipeline together.
- **His other useful results:**
  - Training the picture encoder end to end added +0.4 over keeping it fixed (range −0.4 to +1.3).
  - His neural outage model on the two-stage inputs (`nn_twostage`) scores 67.4% / 71.7% hit rate. That's the
    stand-in this design needs, and it already exists.

## Why XGBoost has to be swapped out during training

- **How networks learn:** after each batch, the error tells every weight which direction to move. For the outage
  error to train a network, that signal has to pass backward through every step between the network and the outage
  prediction.
- **Four steps block the signal today:**

  | Step | Why it blocks | Stand-in during joint training |
  |---|---|---|
  | Outage XGBoost (step 4) | If-then splits: a small change in an input usually changes nothing | Neural outage model (Anthony's `nn_twostage` head: 2 layers of 128, ReLU, dropout 0.1, squared error on logit(y + 0.001)) |
  | Storm-forecast trees (step 3) | Same reason | Small neural network with the same inputs and target: the km correction to the 7-model average, trained on HURDAT2 tracks |
  | Own wind chances (step 3b) | A county is inside a path's wind radius or not (0/1) | A soft step: sigmoid of (radius − distance) over about 10 km |
  | County land measures (step 5) | Computed from hard labels (`argmax` in `cnn/land_features.py`) | Shares computed from the U-Net's class probabilities; "near trees" by max-pooling the probabilities |

- **The stand-ins are scaffolding.** After training, XGBoost goes back in and stays the final model.

## Training

- **Loss:** outage loss + λ1·L1 (satellite CNN) + λ2·L2 (boundary U-Net) + λ3·L3 (track) + λ5·L5 (county U-Net).
  - Keeping each network's own loss is what stops the networks from memorizing 46 storms.
  - Fix the λ weights in advance so each term starts about equal to the outage term. Don't tune them on held-out
    storms.
- **Start from the trained weights and fine-tune for a few epochs.** Don't train from scratch.
  - Use the 2000–2015 copy of the satellite CNN for any fold that holds out a 2016–17 storm.
  - Keep BatchNorm statistics fixed, as Anthony did: batches hold only a few pictures.
- **The 200 paths:** keep the error draws fixed per storm and add them to the stand-in's path. Then the path inputs
  and soft wind chances respond smoothly to the network.

## After training: put XGBoost back

1. Freeze all networks.
2. Recompute their outputs: readings, outlines and land measures.
3. Refit the storm-forecast trees and the four-XGBoost average on those outputs, exactly as in `homemade/`
   (`paths.py` → `build.py` → `run.py`).
4. Score with the same harness, against the final model: 69.3% error removed and 71.2% hit rate at A 12 h
   (random 8.7%).

## No leakage

- **Retraining per fold:** once the outage error trains a network, that network has seen outages. For every
  held-out storm, the networks must be trained without it.
  - Use 10 groups of storms (4–5 each) for the joint training.
  - Score leave-one-storm-out as always, with each storm's network outputs coming from the run that didn't see its
    group.
- **Decision for the team, cross-fitting the training storms' inputs:** XGBoost's training storms also need network
  outputs.
  - **(a) Nested runs:** the training storms' outputs also come from runs that didn't see them. This is clean, but
    10 × 9 runs.
  - **(b) Their own run's outputs:** cheap, but those inputs are a little too good on the training storms. The
    pipeline already accepts something similar when it trains on true tracks.
  - Run (b) first and confirm any gain with (a).

## Order to run

1. **County U-Net + neural outage model only.**
   - The simplest case: land measures go straight into the outage model, with no storm step.
   - Today the land measures add +0.25 (−0.02 to +0.55).
2. **Add the satellite CNN and the storm-forecast stand-in,** at 12 h and at 36–48 h. The path matters more at
   longer leads.
3. **Add the boundary U-Net last.** It doesn't move the score today (69.0% with it, 68.9% without).

## What to expect

- **At 12 h there's little room.**
  - The true track scores only 0.4 above our forecast path (69.5% vs 69.1%).
  - Training the encoder end to end added +0.4 in Anthony's runs.
  - A gain at 12 h, if any, will likely be under 1 point.
- **More room at 36–48 h,** where the path is worth more.
- **Either way it's a deep-learning result for the paper:** does grading the networks on outages change what they
  learn? Compare each network's own accuracy before and after (position error, wind-zone overlap, pixel accuracy).
  If those get worse while outages improve, the networks are trading storm accuracy for outage accuracy.

## Keep rule (set before running)

- Same "do no harm" rule as the U-Net tests: keep it if the upper end of the 95% range for error removed vs the final
  model is ≥ 0, and the hit rate drops by no more than 1 point.
- Report the result either way.

## Code to reuse (branch `anthony_cnn`)

| What | Where |
|---|---|
| Picture loading, satellite encoder, neural outage head, per-fold epoch choice | `followup/nnlib.py`, `followup/unified_nn.py` |
| Satellite CNN and its loss | `satellite/train.py` (2000–2015 copy: `homemade/sat_early.py`) |
| Boundary U-Net | `boundary/train.py` |
| County U-Net and land measures | `cnn/train_pretext.py`, `cnn/land_features.py` |
| Storm-forecast trees, 200 paths, outage XGBoost, scoring | `homemade/paths.py`, `homemade/build.py`, `homemade/run.py` |

- **Compute:** GPU only (Anthony's or the friend's RTX 4080), not Cole's laptop. For scale, the county U-Net took
  about 2 h for 20 epochs on Anthony's laptop GPU (`cnn/REPORT.md`).
