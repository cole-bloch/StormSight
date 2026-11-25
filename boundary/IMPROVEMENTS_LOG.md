# Boundary tracker: improvement log (night of 22–23 November 2026)

Everything tried, in the order it was tried, with the numbers. Scores are always on storms the
model never trained on. "Overlap" is intersection over union (IoU, 0 to 1) inside 1000 km of the
storm, averaged per storm and then over storms.

Starting point ("version 3"): U-Net, six infrared inputs, focal + Dice loss, centre map.
Cloud shield 0.614, 34 kt 0.315, 50 kt 0.175, 64 kt 0.134. Path: 109 km mean error, found in 85% of frames.

## Ideas considered

| # | Idea | Needs retraining | Tried | Outcome |
|---|---|---|---|---|
| 1 | Choose a separate probability cut-off for each boundary | no | yes | no gain, dropped |
| 2 | Force the rings to nest (64 inside 50 inside 34) | no | yes | no change, dropped |
| 3 | Average each map with the previous frame's map | no | yes | worse, dropped |
| 4 | Keep only pieces of boundary that contain a storm centre the model drew | no | yes | helps the cloud shield, kept |
| 5 | Sturdier storm-path tracker | no | yes | large gain, kept |
| 6 | Give the model latitude and a land/sea map as extra inputs | yes | yes | see below |
| 7 | Train on more hurricanes (storms outside the 46) | yes | yes | see below |
| 8 | Wider or deeper network, longer training | yes | no | not enough time tonight |
| 9 | Predict storm strength as an extra output to help the wind rings | yes | no | left as future work |
| 10 | Add microwave or scatterometer satellite data, which sense wind more directly | yes | no | new data source, future work |

## Part A: improvements without retraining

Scripts: `lab_post.py` (boundaries), `lab_track.py` (path). Results: `data/processed/boundary/lab_post.csv`, `lab_track.csv`.

### A1. Per-boundary cut-offs (idea 1)

The cut-off for each boundary was chosen on the storms of the other four folds, then applied.

| Cut-off (probability) | Shield | 34 kt | 50 kt | 64 kt |
|---|---|---|---|---|
| 0.25 | 0.520 | 0.241 | 0.188 | 0.130 |
| 0.38 | 0.574 | 0.289 | 0.185 | 0.131 |
| 0.50 (current) | 0.614 | 0.315 | 0.175 | 0.134 |
| 0.56 | 0.617 | 0.309 | 0.170 | 0.133 |
| 0.69 | 0.561 | 0.266 | 0.156 | 0.133 |

Cross-fitted result: 0.612 / 0.315 / 0.185 / 0.126. The curves are flat near 0.5, so the Dice loss
already left the model well calibrated. **Not adopted.**

### A2. Nesting and A3. smoothing in time (ideas 2, 3)

- Nesting changed nothing to three decimals: the model's rings already nest.
- Averaging with the previous frame: 30% weight gave 0.602 / 0.317 / 0.167 / 0.139, 50% weight gave
  0.549 / 0.311 / 0.156 / 0.112. The storm moves between frames, so averaging blurs it. **Not adopted.**

### A4. Tie each piece of boundary to a storm centre (idea 4)

The raw cloud-shield map also lights up cold cloud that belongs to no cyclone. A piece is kept only
if the model's own centre map has a spot (probability at least 0.25) inside it.

| Variant | Shield | 34 kt | 50 kt | 64 kt |
|---|---|---|---|---|
| none | 0.614 | 0.315 | 0.175 | 0.134 |
| all four, centre at least 0.125 | 0.645 | 0.317 | 0.175 | 0.134 |
| all four, centre at least 0.25 | 0.648 | 0.317 | 0.174 | 0.134 |
| all four, centre at least 0.5 | 0.543 | 0.304 | 0.169 | 0.135 |

**Adopted for the cloud shield** (`refine.clean_shield`). Full rescoring: shield overlap 0.614 to
0.648, mean edge error 76 km to 57 km, worst miss 440 km to 279 km, precision 0.70 to 0.77.

### A5. Storm-path tracker (idea 5)

| Tracker | Frames with a fix | Median error | Mean error per storm | Fixes over 500 km off |
|---|---|---|---|---|
| old: nearest spot to the previous fix | 85% | 53 km | 109 km | 1.3% |
| told the start position once, then nearest spot | 85% | 52 km | 109 km | 1.3% |
| same, accepting weaker spots | 87% | 54 km | 118 km | 1.8% |
| expecting steady motion | 61–85% | 51–53 km | 127–182 km | 1–2% |
| whole path at once (dynamic programming) | 94% | 52 km | 79 km | 0.1% |

The whole-path tracker scores every possible chain of centre spots (strong spots good, sudden jumps
bad, gaps allowed) and keeps the best chain. Settings were checked on two separate halves of the
storms and behaved the same on both. Nicole (2022) went from 985 km to a normal error.

Two honest caveats: it is told the storm's position once, at the first frame, to know which cyclone
to follow; and it uses later frames to settle earlier ones, so it is an after-the-fact path.
**Adopted** (`refine.global_path`).

## Part B: retraining experiments

Each experiment was first trained on two of the five folds (0 and 3, 19 storms, 598 frames) and
compared with version 3 on exactly those storms.

Version 3 on those 19 storms: shield 0.612 (0.651 after the centre clean-up), 34 kt 0.328,
50 kt 0.197, 64 kt 0.142; path 86 km mean per storm, fix found in 94% of frames, 70% of fixes
within 100 km. Scores are appended by `lab_score.py` to `data/processed/boundary/lab_score.log`.

### B1. Latitude and a land/sea map as extra inputs (idea 6)

Reasoning: wind fields widen as storms move north and collapse over land, and neither fact is
visible in a cloud-top picture. Two constant channels were added (`train.py --static`).

| | Shield (cleaned) | 34 kt | 50 kt | 64 kt | Path mean | Within 100 km |
|---|---|---|---|---|---|---|
| version 3 | 0.612 (0.651) | 0.328 | 0.197 | 0.142 | 86 km | 70% |
| with latitude and land | 0.594 (0.626) | 0.326 | 0.211 | 0.130 | 143 km | 63% |

Mixed on the rings, clearly worse on the shield and the path. With only 37 training storms the
network probably used the map position as a shortcut ("storms live here") instead of looking at
the cloud. **Not adopted.**

### B2. More hurricanes (idea 7)

`extra_times.py` picked frames of 69 other Atlantic hurricanes whose times fall at least one day
outside the lifetime of every one of the 46 test storms, so no test picture or neighbouring
picture can leak into training. `fetch_extra.py` downloaded 1,503 frames (1,375 used for training,
128 as the "three hours earlier" context). They were added to the training set of every fold
(`train.py --extra`); the test storms and the folds did not change.

Two-fold check (same 19 storms):

| | Shield (cleaned) | 34 kt | 50 kt | 64 kt | Path mean | Within 100 km |
|---|---|---|---|---|---|---|
| version 3 | 0.612 (0.651) | 0.328 | 0.197 | 0.142 | 86 km | 70% |
| with extra hurricanes | 0.653 (0.690) | 0.337 | 0.241 | 0.216 | 72 km | 77% |

Better on every measure, so all five folds were trained (about 32 minutes each, tag `v4`).
**Adopted as the final model.**

## Final result (all 46 storms, every storm drawn by a model that never saw it)

| | Shield overlap | Shield edge gap | 34 kt | 50 kt | 64 kt | Path: mean error per storm | Frames with a fix |
|---|---|---|---|---|---|---|---|
| version 1 (pixel-by-pixel loss) | 0.615 | n/a | 0.247 | 0.121 | 0.022 | n/a | n/a |
| version 3 (start of tonight) | 0.614 | 76 km | 0.315 | 0.175 | 0.134 | 109 km | 85% |
| version 3 + clean-up + new tracker | 0.648 | 57 km | 0.315 | 0.175 | 0.134 | 79 km | 94% |
| version 4 raw (extra hurricanes) | 0.655 | 60 km | 0.336 | 0.237 | 0.180 | n/a | n/a |
| **version 4 + clean-up + live tracker (final, see B3)** | **0.687** | **49 km** | **0.336** | **0.237** | **0.180** | **66 km** | **95%** |

Other final numbers: shield precision 0.80, recall 0.83, worst miss 225 km (was 440 km);
wind edge gaps 85 / 40 / 27 km for 34 / 50 / 64 kt (were 89 / 49 / 31 km); median path error per
storm 54 km. "All cold cloud" baseline for the shield: 0.537.

Still weak: Emily 2017 (shield 0.12), Danny 2021, Fay 2020, Cindy 2017: all weak, lopsided
tropical storms. Worst path: Colin 2016 (204 km), a storm with almost no organised centre.

### B3. Live tracker (added the morning of 23 November, after review)

The whole-path tracker of A5 used later pictures to settle earlier positions. Nobody tracking a
storm as it happens has those, so it was changed: the fix at each frame is now the end of the best
chain through the frames up to that moment (`refine.global_path(..., live=True)`, compared in `lab_live.py`).

| Tracker (final model, 46 storms) | Frames with a fix | Median error | Mean error per storm | Within 100 km |
|---|---|---|---|---|
| after the fact | 95.8% | 43 km | 65 km | 83% |
| live | 94.6% | 43 km | 66 km | 83% |

Almost no cost. **The live tracker is what the scores, slides and viewer now use.** The one
remaining use of NOAA's record is the storm's position at the first frame, which tells the tracker
which cyclone to follow.

## Not tried

- Wider or deeper network, longer training, several models averaged (idea 8): no time left.
- Storm strength as an extra output (idea 9).
- Microwave or scatterometer data (idea 10): the most promising for the wind rings, because those
  instruments sense the sea surface, but it is a new data pipeline.
- Tuning the tracker settings again for version 4: left as they were, to avoid fitting to the test storms.

## Caveats to keep in mind

- The tracker is told the storm's first position (from NOAA's record) once. After that it uses only
  the pictures up to each moment (see B3). The boundaries themselves use nothing but the pictures.
- The cut-off for the centre clean-up (0.25) and the tracker settings were chosen on these same 46
  storms. The choices were coarse and behaved the same on two halves of the storms, but the gains
  from A4 and A5 are slightly optimistic for that reason. The retraining gain (B2) is not affected.
- NOAA's own uncertainty figures quoted in the slides (about 74 / 56 / 46 km for the 34 / 50 / 64 kt
  radii) come from a 2018 workshop report that summarises Landsea and Franklin (2013). The original
  paper could not be opened from this machine, so check it before quoting the figures elsewhere.
- The cloud-shield answer key is our own image-processing construction, not an official product.

## Files

- Code: `train.py` (`--tag`, `--only`, `--extra`, `--static`), `refine.py`, `evaluate.py`,
  `export_viewer.py`, `draw.py`, `extra_times.py`, `fetch_extra.py`, labs `lab_post.py`, `lab_track.py`, `lab_score.py`.
- Final predictions `data/processed/boundary/pred_v4/`, models `model_v4_fold*.pt`,
  scores `metrics_v4.parquet`, `metrics_storm_v4.csv`. Version 3 is kept alongside (`pred/`, `model_fold*.pt`, `metrics*.`).
- Slides: `report/StormSight_boundary_tracker.pdf`, built by `report/make_figures.py pred_v4` then `report/build_deck.py`.
- Nothing has been committed to git.
