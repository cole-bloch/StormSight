# StormSight — hurricane power-outage prediction (STAT 4243)

## The final pipeline (December 2026)

County-level power outages forecast with **our own hurricane forecast in place of NOAA's**. Full write-up:
`homemade/REPORT.md`; two-page summary: `homemade/StormSight_homemade_pipeline.pdf`.

| Step | Folder | What it is |
|---|---|---|
| 1. Satellite network (CNN) | `satellite/` | Reads storm position, peak wind, pressure and wind radii from satellite pictures |
| 2. Boundary tracker (U-Net) | `boundary/` | Draws the cloud shield and the 34 / 50 / 64 kt wind boundaries |
| 3. Our storm forecast | `satellite/forecast.py`, `homemade/paths.py`, `homemade/build.py` | Boosted trees: path, wind and radii 6 to 72 h ahead; 200 simulated paths; our own wind chances |
| 4. Outage model | `best_model/`, `homemade/run.py` | Average of four XGBoost models: share of customers out per county |
| 5. County U-Net | `cnn/` | Maps trees, tree height and buildings from Sentinel-2; nine land measures per county for step 4 |

Result at 12 h before landfall (46 storms, each forecast by models that never saw it): ours removes 69.3% of the
error of a simple guess with a 71.2% hit rate; the same outage model fed NOAA's hurricane forecast gets 68.5% and
67.4%. The difference is inside its 95% range, so it is a tie.

**Comparison models and records** (kept for the paper):

| What | Where |
|---|---|
| Ours against the NOAA-fed model, every setting, one table | `homemade/results/final_comparison.csv` |
| Predictions of every row for each storm-county pair, NOAA-fed model included | `homemade/results/pred2_*.parquet` |
| NOAA-fed recommended outage model and the search behind it | `best_model/REPORT.md`, `best_model/results/` |
| Other versions of our forecast (pictures only, fewer weather models, with NOAA's hurricane models, strict clock) | `homemade/REPORT.md` |
| Boundary-tracker outlines given straight to the outage model (Cole's PLAN.md tests) | `unet_features/REPORT.md` |
| Wind-zone step (CATE, 34 / 50 / 64 kt) and stability check | `cate/`, `pcs/` |
| Earlier XGBoost work: short leads, fixes, storm surprise, utility profiles | `side_projects/WHAT_HELPED.md` and the folders it names |
| Old CNN and transformer experiments (write-up and result tables; code removed) | `cnn/REPORT.md`, `cnn/EXPERIMENTS_LOG.md`, `data/processed/cnn/` |
| Milestone 1-3 material (GRU, Mark's simulation, notebooks, write-ups) | not on this branch; see below |

PyTorch and XGBoost must not be loaded in the same Python process on this machine; every script loads only one.

## Start here: what to download after cloning

The repository holds the code, the reports, the small result tables and the five trained boundary-tracker
models. The large data (about 25 GB on the original machine) is not in git. Everything below is public and
needs no login except Earth Engine.

**1. Set up Python** (once):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On a PC with an Nvidia card, install PyTorch first from https://pytorch.org/get-started/locally/ (choose the
CUDA build), then run the line above. On Windows the commands are `.venv\Scripts\python` and `.venv\Scripts\pip`.

**2. Boundary tracker (`boundary/`): nothing to download by hand.**

| What | Source | How it arrives |
|---|---|---|
| Trained models (5 files, 31 MB each) | in this repository, `data/processed/boundary/model_v4_fold*.pt` | already there |
| Viewer data for all 46 storms | in this repository, `boundary/viewer/data/` | already there |
| Storm records (HURDAT2) | https://www.nhc.noaa.gov/data/hurdat/ | downloaded by the scripts on first use |
| Coastlines and borders (Natural Earth 1:50m) | https://github.com/nvkelso/natural-earth-vector/tree/master/geojson | downloaded by the scripts on first use |
| Satellite pictures (GridSat-B1, 1.6 GB after cropping) | public NOAA bucket on Amazon S3, https://noaa-cdr-gridsat-b1-pds.s3.amazonaws.com/index.html (described at https://www.ncei.noaa.gov/products/gridded-geostationary-brightness-temperature) | run the two fetch commands below |

Works straight after cloning, with no data download:

```bash
cd boundary/viewer && python3 -m http.server 8765      # then open http://localhost:8765
.venv/bin/python boundary/draw.py --tag v4 2025-10-28T12   # outline any date; fetches the three pictures it needs
```

To retrain or rescore, fetch the pictures and rebuild the answer keys first (about 20 minutes), then train
(about 2 hours 40 minutes on an Apple M4 Pro):

```bash
.venv/bin/python boundary/fetch_gridsat.py        # pictures of the 46 storms
.venv/bin/python boundary/fetch_extra.py          # pictures of the 69 extra training hurricanes
.venv/bin/python boundary/labels.py               # answer keys
.venv/bin/python boundary/train.py --tag v4 --extra
cd boundary && ../.venv/bin/python evaluate.py pred_v4 && ../.venv/bin/python export_viewer.py pred_v4
```

What was done and every score: `boundary/IMPROVEMENTS_LOG.md` and `boundary/report/StormSight_boundary_tracker.pdf`.

**3. Outage models (notebooks and `cnn/`): one manual download.**

| What | Source | Where to put it |
|---|---|---|
| EAGLE-I outage records, `eaglei_outages_2014.csv` to `eaglei_outages_2025.csv` and `coverage_history.csv` | https://doi.org/10.6084/m9.figshare.24237376 | `data/raw/eaglei/` |
| Earth Engine access for Sentinel-2 imagery | https://earthengine.google.com/ (sign up, then `.venv/bin/earthengine authenticate`) | no files; an account |

HURDAT2, Census boundaries and population, and the TIGER roads are downloaded by the notebooks themselves.
The intermediate files of the CNN and transformer experiments (image tiles, weather caches, embeddings, about
18 GB) are not hosted anywhere; they are rebuilt by the scripts in `cnn/` (see `cnn/REPORT.md` and
`cnn/EXPERIMENTS_LOG.md`). Their result tables are in `data/processed/cnn/`.

Predict county-level power-outage severity (peak share of customers out, from EAGLE-I) for US-landfalling Atlantic tropical cyclones, using pre-storm data: HURDAT2 storm features and Sentinel-2 imagery.

## Setup

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
brew install libomp                          # needed by xgboost on macOS
.venv/bin/earthengine authenticate --auth_mode=notebook   # Earth Engine project: cole-stat4243
```

Jupyter kernel: **Python (stat4243-m1)**.

## Data (not in the repo)

`data/raw/` is about 12 GB and is excluded from git. The notebooks download HURDAT2, the Census boundaries and population estimates, MCC.csv and the TIGER roads/urban areas themselves. EAGLE-I is the only data you need to fetch by hand:

1. Download the yearly files `eaglei_outages_2014.csv` … `eaglei_outages_2025.csv` and `coverage_history.csv` from the public ORNL figshare record: https://doi.org/10.6084/m9.figshare.24237376 (no login needed).
2. Put them in `data/raw/eaglei/`.

Small processed outputs (labels, Sentinel-2 checks, patch counts, learning curves, model inputs) are in `data/processed/`. `data_inputs.ipynb` downloads all of its own sources (about 7 GB: NHC a-decks, wind probabilities, P-Surge, WPC QPF, TIGER roads, EIA-861, SVI, OSM, HIFLD) on a first run that takes a few hours. The ACS variables for storms before 2022 need a free Census API key in `data/raw/census/api_key.txt` (gitignored; never commit it). The big EAGLE-I scan caches are rebuilt on the first run, which takes a few minutes.

## Files

| Path | What it is |
|---|---|
| `final_report/` | The paper (LaTeX, tables, figures) |
| `followup/` | Paper sections 6.2-6.6: unified models, what drives the forecast, terrain, every storm, decision scoring |
| `stress_test/` | Paper section 6.7: synthetic counties (stress tests) |
| `homemade/` | The final pipeline: our own storm forecast, Monte Carlo, outage runs, checks, report and PDF |
| `best_model/` | The outage model (average of four XGBoost versions), the NOAA-fed reference and the search behind it |
| `satellite/` | Satellite network (CNN), the boosted-tree storm forecast and their scores |
| `boundary/` | Boundary tracker (U-Net), viewer and report |
| `cnn/` | County U-Net (Sentinel-2 tiles, training, land measures) and the weather-feature builders the tables use |
| `outage/` | The earlier best XGBoost (`best_xgboost.py`), its table and the county land test |
| `short_lead/`, `model_fixes/`, `weighted_scoring/` | Build the lead-time tables and the NOAA-fed XGBoost results; scoring |
| `unet_features/`, `cate/`, `pcs/` | Boundary-tracker outlines in the outage model; wind-zone step (CATE); stability check |
| `outage_pipeline.py`, `inputs_pipeline.py`, `feature_sets.py`, `modeling_prep.py` | Shared data pipeline: storms, labels, inputs, folds |
| `label_check.py`, `leakage_check.py` | Data checks |
| `data_inputs.md`, `DECISIONS.md` | What the tabular inputs are and the judgment calls behind them |
| `paper_style.py`, `figures/paper/` | Shared figure style and paper figures |
| `data/processed/`, `data/satellite/` | Small tables, trained models and score files; `data/raw/` is not in git |

## Side projects (not in the paper)

Work that is not part of the paper lives in `side_projects/`, so nothing is lost:

| Path | What it is |
|---|---|
| `side_projects/storm_surprise/` | Using outages already seen earlier in a storm (Florida) to update later counties (South Carolina); did not help |
| `side_projects/utility_profile/` | Utility and county weather profiles; did not help |
| `side_projects/working_ideas/` | Ideas not started (TabPFN, latent storm factor, gust correction, typhoons, literature) |
| `side_projects/WHAT_HELPED.md` | Every XGBoost experiment and whether it helped |
| `side_projects/cole_images/` | Milestone 1 figures as PNGs and a PDF |
| `side_projects/presentations/` | Poster, slide deck and the visual guide to the storm models |
| `side_projects/imagery_preview.py` | Milestone 1 Sentinel-2 preview check |
| `joint_training/` | Joint training of the three networks with the outage model (future work; to move into `side_projects/` once its downloads are stopped) |

## What is not on this branch

Removed on 2026-12-07 to keep this branch to the final pipeline and its comparison models: the Milestone 1-3
folders (`Cole_Milestone_2/`, `m2/`, `M3/`, `milestone2/`, `xgb_selection/`, `paper/`, `cv_section/`,
`slides_addendum/`, `cole_images/`, `tools/`), the notebooks, and the code of the old CNN, transformer and
nightlight experiments in `cnn/`. Everything is still on branch `model-fixes`, for example:

```bash
git checkout origin/model-fixes -- M3 m2 Cole_Milestone_2
```
