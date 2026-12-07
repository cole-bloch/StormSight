# The home-made pipeline: our own hurricane forecast in place of NOAA's

**Headline.** With no NOAA hurricane forecast anywhere in the pipeline, the outage forecast removes **69.3%** of
the error of a simple guess and has a hit rate of **71.2%** (46 storms, forecast made about 15 h before landfall,
density-weighted; a simple guess removes 0%, random picks hit 8.7%). The same outage model fed NOAA's own
hurricane forecast gets 68.5% and 67.4%. The difference is +0.8 points of error removed (95% range −0.6 to +2.4):
**a tie, not a win.** Weather and county data alone get 65.0% and 61.3%.

Short version for Cole and Mark: `StormSight_homemade_pipeline.pdf` (two pages).
Every number below, for ours and for the NOAA-fed model, is in `results/final_comparison.csv`.

![Ours vs NOAA by lead time](figures/leads.png)

## The pipeline

![Pipeline](figures/pipeline.png)

| Step | What it does | Trained against |
|---|---|---|
| 1. Satellite network (CNN, `satellite/`) | Reads position, peak wind, pressure and 34 / 50 / 64 kt radii from the current pictures | HURDAT2 (NOAA's post-season record) |
| 2. Boundary tracker (U-Net, `boundary/`) | Draws the cloud shield and the 34 / 50 / 64 kt wind boundaries | HURDAT2 radii; cloud edges from the pictures |
| 3. Our storm forecast (boosted trees) | Position, wind and radii 6, 12, 18, 24, 36, 48, 60, 72 h ahead, from steps 1-2 and seven everyday global weather models | HURDAT2: where the storm really went |
| 3b. Monte Carlo | 200 simulated paths per storm, from the errors our forecast made on other storms; share of paths that put each county inside the 34 / 50 / 64 kt radius = our own wind chances | nothing to train |
| 4. Outage model | Average of four XGBoost models: share of customers out per county | EAGLE-I measured outages; true tracks of the other storms |
| 5. County U-Net (`cnn/`) | Maps land cover and tree height from Sentinel-2 pictures taken before each county's first storm; nine land measures per county (share of trees, tree height, buildings near trees, ...) go to step 4 | ESA WorldCover 2021 land cover and Meta canopy height |

- **Three deep-learning models:** the satellite network, the boundary tracker and the county U-Net.
- **No model is trained with a NOAA forecast as the answer.** Every answer key is measured after the fact.
- **Rule for inputs:** anything observed at forecast time is allowed; everyday weather-model forecasts are
  allowed; NOAA's hurricane-specific forecasts of the future (official track, wind probabilities, HWRF, HMON,
  HAFS, COAMPS-TC) are not.
- The outage model keeps Cole's weather and county inputs (gust forecast, soil moisture, grid, terrain, outage
  history). NHC's seven inputs are removed and the track geometry comes from our own path.

## Results at 12 h (46 storms, 10,567 storm-county pairs)

Simple-guess error: 12.29 customers out per 100.

| Storm information given to the outage model | Error (per 100) | Error removed | Hit rate | vs weather only (95% range) | vs NOAA (95% range) |
|---|---|---|---|---|---|
| None (weather and county data only) | 4.30 | 65.0% | 61.3% | | −3.5 (−5.6 to −1.5) |
| Our path, single forecast | 3.80 | 69.1% | 69.2% | +4.1 (+2.1 to +6.3) | +0.6 (−0.8 to +2.3) |
| Our path, Monte Carlo + our own wind chances | 3.81 | 69.0% | 70.5% | +4.0 (+2.6 to +5.9) | +0.5 (−0.8 to +2.1) |
| **... + county U-Net land measures (final)** | **3.78** | **69.3%** | **71.2%** | +4.3 (+2.8 to +6.2) | +0.8 (−0.6 to +2.4) |
| NOAA's hurricane forecast | 3.87 | 68.5% | 67.4% | +3.5 (+1.5 to +5.6) | |
| NOAA's hurricane forecast + county U-Net land measures | 3.85 | 68.7% | 67.6% | +3.7 (+1.8 to +5.8) | +0.2 (−0.1 to +0.4) |

- Hit rate vs NOAA: +3.7 points (−1.1 to +8.4). Also a tie.
- **Like for like:** against the NOAA-fed model given the same county U-Net measures, ours is +0.6 (−0.8 to +2.2).
- Better than NOAA's version on 28 of 46 storms.
- **Real-time split** (no later same-year storm in training): ours 69.2% / 71.9%, NOAA 68.5% / 68.9%,
  difference +0.7 (−0.9 to +2.5). Same picture.
- **Wind-zone step recovered (CATE, 34 / 50 / 64 kt):** ours 69% / 67% / 86%; NOAA version 62% / 60% / 79%;
  weather only 64% / 53% / 61%.

## Other lead times

| Forecast made before landfall | Ours (removed / hit) | NOAA (removed / hit) | Weather only | Ours vs NOAA, error removed (95% range) |
|---|---|---|---|---|
| 6 h | 68.9% / 69.2% | 68.2% / 65.1% | 65.3% / 61.6% | +0.7 (−1.2 to +3.5) |
| 12 h | 69.3% / 71.2% | 68.5% / 67.4% | 65.0% / 61.3% | +0.8 (−0.6 to +2.4) |
| 24 h | 67.1% / 68.2% | 65.4% / 63.4% | 65.6% / 59.3% | +1.7 (−1.2 to +5.5) |
| 36 h | 65.4% / 63.0% | 63.5% / 61.2% | 63.2% / 59.5% | +1.9 (−0.4 to +5.6) |
| 48 h | 61.8% / 57.2% | 61.6% / 56.9% | 59.1% / 52.5% | +0.1 (−1.3 to +1.5) |

- Ours is level with or above the NOAA version at every lead; no range excludes zero.

## The project's headline setting: 12 h before the storm reaches each county ("B 12 h")

Each county has its own forecast time (Cole's per-county table). Our picture is never newer than the data behind
the NOAA advisory used for that county. 88 of 10,567 pairs have no picture yet at that time and are left out of
every row.

| Storm information | Error (per 100) | Error removed | Hit rate | vs NOAA, error removed (95% range) |
|---|---|---|---|---|
| None (weather and county data only) | 3.93 | 68.2% | 67.2% | −1.6 (−3.6 to +0.3) |
| Ours without the county U-Net | 3.69 | 70.1% | 69.0% | +0.4 (−0.6 to +1.4) |
| **Ours (final)** | **3.65** | **70.5%** | **72.5%** | +0.7 (−0.2 to +1.7) |
| NOAA's hurricane forecast | 3.74 | 69.7% | 69.2% | |
| NOAA's hurricane forecast + county U-Net land measures | 3.75 | 69.7% | 69.0% | −0.1 (−0.3 to +0.1) |

- Same result: level with the NOAA-fed model. The county clock itself comes from NHC's arrival forecast, as in
  Cole's table, for every row.
- Run with `homemade/build.py pictures_global_unet 12pc` and `homemade/run.py pictures_global_unet 12pc`.

## Which parts matter (all at 12 h; forecast versions compared without the county U-Net)

| Storm forecast built from | 12 h position error | 72 h position error | Error removed | Hit rate |
|---|---|---|---|---|
| Pictures only (no weather model) | 121 km | 807 km | 64.4% | 63.1% |
| Pictures + GFS and GEFS only + boundary tracker | 57 km | 264 km | 68.2% | 69.6% |
| Pictures + 7 global models (no boundary tracker) | 54 km | 229 km | 68.9% | 71.5% |
| **Pictures + 7 global models + boundary tracker (the forecast used)** | 54 km | 229 km | **69.0%** | **70.5%** |
| ... + NOAA's real-time reading of the storm now | 54 km | 227 km | 68.9% | 70.2% |
| ... + NOAA's hurricane models (not allowed; reference) | 50 km | 219 km | 68.8% | 71.1% |

- **The path was the fix.** The first attempt used one forecast point 12 h ahead and added +0.2 over weather
  only. A full path adds +4.1.
- **The weather models carry the track.** From pictures alone the path is too poor to help.
- **The boundary tracker is part of the forecast but does not move the outage score.** With and without it the
  result is the same (69.0% and 68.9%; with the county U-Net added, 69.3% and 69.2%). It does no harm.
- **The county U-Net adds a little.** Its nine land measures lift ours from 69.0% to 69.3% (+0.25, −0.02 to +0.55)
  and the hit rate from 70.5% to 71.2%. The gain has the same sign for weather only (+0.3) and for the NOAA-fed
  model (+0.2), and at 6, 12 and 24 h and in the per-county setting; at 36 and 48 h it is zero. Small and inside
  the noise, never harmful.
- **Monte Carlo and wind chances** change error removed by less than 0.4 points either way and lift the 64 kt step recovered from
  79% to 86%. Not a clear gain on their own.
- **Not kept (tested, no gain):** boundary-tracker outlines given straight to the outage model (68.5%); wind chances from
  the tracker's own zones instead of the forecast radii (67.3%; both tested on the version with NOAA's real-time reading); the satellite network's hidden layer, 24 units
  or 8 components (68.8 to 68.9%).
- NOAA's hurricane models and NOAA's real-time analysis add nothing measurable, so leaving them out costs
  nothing.

**What was fixed when.** The form "Monte Carlo + wind chances" was fixed before the 46-storm runs. The choice
between the versions with and without NOAA's real-time reading was made after seeing both (0.1 apart); the one
that uses less of NOAA was taken. The county U-Net measures were added after the first results, because the
project's first U-Net should be part of the pipeline; the rule was "keep if it does no harm", and both forms are
reported everywhere.

## Leak checks

The path checks use the single-path form, without the county U-Net (the land measures do not depend on the storm).

| Check | Error removed | Hit rate | Reading |
|---|---|---|---|
| Weather only | 65.0% | 61.3% | floor |
| Our path, single forecast | 69.1% | 69.2% | |
| Another storm's path given to this storm | 61.6% | 56.6% | worse than no path: the gain is storm-specific |
| Our path shuffled among the storm's counties | 62.1% | 57.1% | worse than no path: the gain is county-specific |
| The true track (not a forecast) | 69.5% | 68.7% | ceiling; ours is 0.4 below it |

An independent read-only audit of the code and data files looked for look-ahead, forbidden NOAA products, and
held-out answers reaching a model. It found none of those. It did find the points below; each was measured.

| Point raised | What was done | Result |
|---|---|---|
| Our clock is not NOAA's: our picture is 6 h newer than the data behind NOAA's advisory in 15 storms, 12 h newer in 2 | **Strict-clock rerun:** picture no newer than NOAA's data, and every weather-model run used only 12 h after its start (instead of 6 h) | 68.4% / 70.2%; vs NOAA −0.2 (−2.1 to +2.0). Still a tie |
| Same, on the 26 storms where both clocks agree | Rescored (`subsets.py`) | ours 69.1%, NOAA 68.3%, +0.8 (−1.0 to +3.5) |
| Satellite pictures are cut around NOAA's post-season position (within 250 km), and the tracker starts there | Compared with the position NOAA had in real time | they differ by 11 km (median), 45 km (95th percentile); the network's own error is 42 km |
| In 7 storms the forecast is made at the storm's first picture, where the tracker has just been given the position | Rescored without them (39 storms) | ours 70.4%, NOAA 69.6%, +0.7 (−0.6 to +2.5) |
| Boundary-tracker maps exist only near landfall, so "tracker present" hints that landfall is near | Compared track error with and without the tracker | same within 1-2 km |
| Gust and soil inputs are timed by NOAA's advisory cycle, not our picture | They are identical in all three rows | no effect on the comparison |

## Limits

- **46 storms.** Ranges are wide. The honest claim is "as good as the NOAA-fed model", not "better".
- The outage score responds weakly to track quality: the true track is worth only 0.4 points more than ours.
  This test cannot rank good forecasts against each other.
- The global models' storm positions come from NOAA's public guidance file, where NOAA's tracker has located
  the storm in each model's output and started it from NHC's real-time position.
- Three storms (Bertha 2020, Colin 2022, Imelda 2019) are forecast 5 to 6.5 h before NHC's first advisory. The
  picture times come from the post-season record, which knows the storm existed.
- The outage model's settings were chosen with NOAA inputs on these storms. If anything that favours NOAA.
- The county U-Net was trained on 2021 land-cover and canopy maps, so its weights have seen land as it was after
  the 2016-2020 storms. Its inputs are pictures taken before each county's first storm.
- Large outages are under-forecast by every version (counties with more than 20% out: forecast 33%, actual 53%).

## How to rerun

```
.venv/bin/python homemade/sat_early.py                 # PyTorch only: 2000-2015 network, reads 2016-17 storms
.venv/bin/python homemade/latents.py                   # PyTorch only: hidden layer (optional)
.venv/bin/python homemade/paths.py                     # XGBoost only: forecasts 6-72 h, six versions (30 min)
.venv/bin/python homemade/build.py pictures_global_unet [lead]   # path, Monte Carlo, wind chances
.venv/bin/python homemade/run.py pictures_global_unet [lead]     # outage model (10-25 min)
.venv/bin/python homemade/leakcheck.py                 # leak checks
.venv/bin/python homemade/realtime.py                  # real-time split
.venv/bin/python homemade/cate_hm.py                   # wind-zone step
.venv/bin/python homemade/land.py; .venv/bin/python homemade/subsets.py; .venv/bin/python homemade/summary.py
HM_LAG=12 .venv/bin/python homemade/paths.py && .venv/bin/python homemade/build.py strict2 && .venv/bin/python homemade/run.py strict2
.venv/bin/python homemade/figure.py; .venv/bin/python homemade/diagram.py; .venv/bin/python homemade/make_pdf.py
```

- PyTorch and XGBoost are never loaded in the same process.
- `best_model/cache/` is keyed by run settings and a table name, not by the data. After rebuilding an input
  file, clear the cache or use a new variant name.
- The county U-Net's land measures come from `cnn/land_features.py --stage tiles` (PyTorch) ->
  `data/processed/cnn/land_tiles.parquet`, which is in the repository.
- Tables: `results/final_comparison.csv` (ours, the NOAA-fed model and weather only in every setting),
  `outage2_<version>[_L<lead>][_pc].csv`, `leakcheck2_*.csv`, `realtime_*.csv`, `cate_*.csv`, `subsets_*.csv`,
  `land_*.csv`, `unet_role_final.csv`.
- Predictions of every row for each storm-county pair, the NOAA-fed model included: `results/pred2_*.parquet`.
