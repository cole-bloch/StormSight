## A single unified network: satellite picture straight to county outage

**Result.** A network that goes from the satellite picture directly to the county outage, with no storm-path
forecast in between, does no better than a model given no storm information at all. The two-stage design
(forecast the storm first, then predict outages) is worth about 3 points of error removed and about 10 points of
hit rate over it, and both gaps exclude zero.

### What was compared

All models are scored exactly like the poster: leave-one-storm-out over the 46 storms (10,567 storm-county
pairs), density-weighted error removed and hit rate, forecast made at the same time as the two-stage pipeline
(about 15 h before landfall). Every network shares the same weather, county and land inputs (53 columns: gust
forecast, soil moisture, county size, utilities, outage history, and the county U-Net's nine land measures; no
NOAA hurricane forecast).

| Model | Storm information it gets |
|---|---|
| `nn_weather` | none (the neural floor) |
| `nn_unified_frozen` | the forecast-time satellite picture, read by the satellite network with its weights fixed |
| `nn_unified_e2e` | the same picture, with the satellite network trained end to end through the outage loss |
| `nn_twostage` | the two-stage pipeline's 11 storm inputs (path measures, strength now, chance of strong wind): the current pipeline with a neural outage model in place of XGBoost |

`nn_twostage` is the control: it separates "unified against two-stage" from "neural network against boosted trees".

### Architecture and loss

- **Picture encoder.** The satellite network (a small residual CNN, 2.9 million weights) in its 2000-2015
  version, which never saw any of the 46 outage storms. The picture is the same 192 x 192 infrared and
  water-vapour crop (about 1,500 km across), cut on the pipeline's own centre reading.
- **What the unified network takes from the picture.** (1) A global embedding of the whole picture (the 512
  pooled features and the 256 hidden units, reduced to 16 numbers). (2) The encoder's 12 x 12 feature map read off
  at the county's own place in the picture (bilinear sampling, reduced to 16 numbers; zero with a flag when the
  county lies outside the picture, which is the case for 48% of pairs). (3) The county's position relative to the
  picture centre: east, north and distance in km.
- **Head.** These are joined with the tabular inputs and passed through an MLP with two hidden layers of 128
  units (ReLU, dropout 0.1) to one output. `nn_weather` and `nn_twostage` are the same MLP on tabular inputs only.
- **Loss.** The outage model's own loss: squared error on logit(y) with a small constant of 0.001. Predictions
  are mapped back with the matching inverse and clipped to [0, 1].
- **Extra pictures.** The unified networks also train on each training storm's pictures 6, 12, 18 and 24 h
  earlier (191 pictures of the 46 storms in all), with county positions recomputed for each. The held-out storm
  is always predicted from its forecast-time picture only.

### Results (46 storms, leave-one-storm-out)

| Model | Error removed | Hit rate | vs StormSight, error removed (95% range) | vs weather-only XGBoost, error removed (95% range) |
|---|---|---|---|---|
| XGBoost, weather only (poster) | 65.0% | 61.3% | −4.3 (−6.2 to −2.8) | |
| **XGBoost, two-stage = StormSight (poster)** | **69.3%** | **71.2%** | | +4.3 (+2.8 to +6.2) |
| `nn_weather` | 64.5% | 64.1% | −4.8 (−7.4 to −2.7) | −0.5 (−2.3 to +1.2) |
| `nn_unified_frozen` | 64.4% | 61.8% | −4.9 (−7.3 to −2.8) | −0.7 (−2.5 to +1.7) |
| `nn_unified_e2e` | 64.8% | 60.9% | −4.6 (−7.3 to −2.0) | −0.3 (−2.4 to +2.3) |
| `nn_twostage` | 67.4% | 71.7% | −1.9 (−3.5 to −0.7) | +2.3 (+0.6 to +4.4) |

Network against network, on the same storms (paired storm bootstrap, 1,000 draws):

| Comparison | Error removed (95% range) | Hit rate (95% range) |
|---|---|---|
| Unified (frozen) minus weather-only network | −0.2 (−1.3 to +1.4) | −2.3 (−5.4 to +3.4) |
| Unified (end to end) minus weather-only network | +0.2 (−1.3 to +2.0) | −3.2 (−6.4 to +3.4) |
| Unified (end to end) minus unified (frozen) | +0.4 (−0.4 to +1.3) | −0.9 (−3.6 to +3.2) |
| **Unified (end to end) minus two-stage network** | **−2.6 (−5.0 to −0.4)** | **−10.9 (−16.2 to −2.2)** |
| Unified (frozen) minus two-stage network | −3.0 (−4.9 to −1.3) | −9.9 (−15.2 to −3.0) |
| Two-stage network minus weather-only network | +2.9 (+1.2 to +4.9) | +7.6 (+2.6 to +12.7) |

- **The picture adds nothing the network can use.** Both unified networks are level with the weather-only
  network (differences within ±0.4 points of error removed, ranges straddling zero).
- **The same network with the path forecast gains 2.9 points and 7.6 hit-rate points.** So the gap is the missing
  path forecast, not the choice of a neural network.
- **Training the encoder end to end changes little** (+0.4, range −0.4 to +1.3 against the frozen encoder).
- **Boosted trees stay ahead of the network on the same two-stage inputs** by 1.9 points of error removed (range
  −3.5 to −0.7), with the same hit rate (71.7% against 71.2%).
- **Inside the picture only** (the 52% of pairs within the frame): weather-only XGBoost 62.7%, weather-only
  network 62.3%, unified (frozen) 62.7%, two-stage network 68.5%, StormSight 70.9%. The unified network does not
  help even where it can see the county's patch of cloud.

### Why the unified network fails here

- **It has 45 training storms to learn where a storm goes.** The picture shows where the storm is now. The outage
  depends on where it will be 15 or more hours later, which is set by the large-scale winds that steer it. The
  two-stage design learns that step from HURDAT2 tracks of every Atlantic storm since 2000 and from seven weather
  models. The unified network must learn it from 45 outage storms.
- **The inner validation points the same way.** For the unified networks the inner validation loss is lowest
  after only 3 to 8 passes over the pictures (12 to 14 for the tabular networks), so little can be learned from
  the pictures before the network starts to fit the training storms.
- This is a statement about 46 storms, not about the idea. With hundreds of labelled storms a unified network
  could learn the steering step itself.

### Training details

- **Fixed in advance, not tuned:** hidden width 128, dropout 0.1 (0.5 on the global picture embedding), AdamW,
  learning rate 0.001 for the head and 0.0001 for the encoder when it is trained, weight decay 0.0001, batch of
  1,024 pairs (tabular) or 8 pictures with all their counties (unified), 3 seeds averaged per model, inputs
  standardised with training-fold statistics, missing values set to 0 with a missing flag.
- **Chosen inside each fold:** the number of epochs only. Every 5th of the 45 training storms is set aside, the
  network is trained on the other 36, the epoch with the lowest (3-epoch smoothed) inner loss is taken, and the
  network is refitted on all 45 for that many epochs. Median epochs: 14 (`nn_weather`), 12 (`nn_twostage`), 7
  (unified). The end-to-end network reuses the frozen network's epoch count for the same fold.
- **Nothing was chosen with held-out storms.** Each model above was run once with these settings; no other
  configuration was scored. One cap was changed before any score existed, for running time: the maximum for the
  unified networks was lowered from 40 to 20 epochs (the chosen values, 3 to 8, are far below both).
- With the encoder trained end to end, its BatchNorm statistics are kept at their pretrained values (batches hold
  only 8 pictures).
- **Not run:** the variant with a randomly initialised encoder. It was optional and the end-to-end run already
  took most of the available time.

### Caveats

- **46 storms.** Ranges are wide; the ordering "unified = weather only < two-stage" is clear, exact sizes are not.
- The encoder was trained on 2000-2015 storms with HURDAT2 labels (position, wind, pressure, wind reach). It has
  never seen an outage storm or an outage label before the end-to-end training.
- The two-stage network is trained on forecast-path inputs for the training storms. The XGBoost pipeline trains
  on true tracks and predicts over 200 simulated paths, so the two are not identical recipes.
- The unified networks see one picture. They are not given the storm's recent motion; a version that is given
  motion would be a step back toward a path forecast.
- The picture frame is 1,500 km wide, so 48% of storm-county pairs lie outside it and are described only by
  their position relative to the storm and the global embedding.

### Files

- `followup/sat_features.py` → `data/sat_features.parquet`: per storm, the encoder's 16 outputs, 256 hidden
  units (21 of them vary), 512 pooled features, and the pipeline's readings now and 6 and 12 h earlier.
- `followup/nnlib.py`, `followup/unified_nn.py`: the networks; `unified_nn.py MODEL` trains one model (resumable
  per fold), `unified_nn.py score` scores all.
- `results/pred_unified_nn.parquet`: predictions for every pair. `results/unified_nn_scores.csv`,
  `results/unified_nn_pairs.csv`: the tables above. `results/nn/`: per-fold predictions, epochs and logs.
- PyTorch only; XGBoost is never loaded in these scripts.
