# STAT 4243 — Hurricane power-outage prediction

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
| Earlier XGBoost work: short leads, fixes, storm surprise, utility profiles | `WHAT_HELPED.md` and the folders it names |
| Milestone material | `milestone1.ipynb`, `milestone2/`, `m2/`, `Cole_Milestone_2/`, `M3/`, `paper/` |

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
| **`visualizations.ipynb`** | **Start here.** The Milestone 1 data description and visualization tour (sections A–I). It runs in about 1 minute from cached files. Figures are saved as PDF and PNG in `figures/paper/`. |
| `MISSING.md` / `DECISIONS.md` | What's done or missing (including the CV side), and the judgment calls to review. |
| `milestone1.ipynb` | Milestone 1: download, load, visualize, and describe the data (2017–2022). Figures are in `figures/`. |
| `data_sufficiency.ipynb` / `data_sufficiency.md` | Is there enough data for the CNN? Covers cleaning, expansion to 2014–2025, learning curves, and the verdict. Figures are in `figures/data_sufficiency/`. |
| `data_inputs.ipynb` / `data_inputs.md` | Tabular model inputs: NHC forecasts per advisory, Holland wind model (best track and forecast), wind and surge probabilities, rain (WPC QPF, IMERG), soil moisture, exposure, vulnerability, utilities. Outputs `data/processed/inputs/inputs_pairs.parquet` and `inputs_forecast.parquet`. Figures are in `figures/data_inputs/`. |
| `inputs_pipeline.py` | Builders for every input in `data_inputs.ipynb` (download, clean, cache), including the utility ownership mix, the mainland landfall and the Holland best-track arrival. |
| `feature_sets.py` | Feature groups and the three model feature sets (hindcast / ~48 h snapshot / lead buckets). Hindcast and forecast columns are never mixed. |
| `modeling_prep.py` | Builds `data/processed/inputs/forecast_leads.parquet` (72/48/24/12 h lead buckets) and `data/processed/folds.json` (leave-one-storm-out plus a temporal holdout). |
| `leakage_check.py` | Automated PASS/FAIL leakage tests (exits 1 on any FAIL). |
| `label_check.py` | Label cleaning before/after table, and EAGLE-I state peaks vs. DOE situation reports. |
| `imagery_preview.py` | Sentinel-2 composite for Lee County before Ian, plus example tiles (needs Earth Engine once; cached in `data/processed/imagery/`). |
| `paper_style.py` | Shared figure style (validated colorblind-safe palette) and PDF/PNG export. |
| `outage_pipeline.py` | Shared pipeline: HURDAT2 parsing, storm selection, county–storm pairs with hazard features, EAGLE-I scanning, cleaned labels. |
| `tools/build_*_notebook.py` | Scripts that regenerate each notebook (`.venv/bin/python tools/build_data_sufficiency_notebook.py data_sufficiency.ipynb`). |
| `tools/nightlights_prototype.py` | Black Marble nightlights vs. EAGLE-I test on 14 storms. Plot: `figures/nightlights/`. |
| `data/raw/eaglei/` | EAGLE-I 2014–2022 from the local zip, plus MCC.csv and coverage_history.csv. |
| `data/raw/eaglei_figshare/` | EAGLE-I 2022–2025 from the public ORNL figshare record (MD5-verified). |
| `data/processed/` | Caches (EAGLE-I scans, Sentinel-2 checks, patch counts, learning curves) and `data_sufficiency_summary.json`. |

## Status (2026-10-29)

- **Milestone 1 data work complete** on branch `milestone1` (draft PR). See `MISSING.md`.
- ACS now covers every storm year. The utility ownership mix comes from service territories. Lead-bucket forecast table and folds are built; leakage check is 29/29 PASS.
- Labels agree with DOE state peaks within 25% for 14 of 18 comparisons.
- No models trained yet; the architecture and loss are being designed separately.

## Status (2026-10-28)

- **Tabular inputs done** (`data_inputs.md`):
  - 10,567 pairs × 60 model features.
  - 194,556 forecast rows (768 NHC advisories).
  - The only real gap is ACS for 2016–2021, which needs a Census key.

## Status (2026-10-22)

- **Data:**
  - 49 US landfalls from 2014–2025; 46 are usable for modeling (Arthur, Ana and Bill are dropped).
  - 10,567 county–storm pairs, 1,739 of them severe (more than 20% of customers out).
- **Verdict** (see `data_sufficiency.md`):
  - XGBoost baselines: yes, enough data.
  - Pretrained SSL4EO CNN: yes, with a frozen backbone, fused late.
  - CNN from scratch: no, not with EAGLE-I county-level labels.
- **The bottleneck is labels, not images.** EAGLE-I gives one label per county per storm, and there are only 46 storms.
- **Nightlights (Black Marble) can't replace EAGLE-I as the label.** County-level Spearman with EAGLE-I is only about 0.2, because clouds and rural noise drown the signal. They do work for big urban outages: Lee County during Ian scores 73% in EAGLE-I and 80% in nightlights.

## Ideas to make a from-scratch CNN possible (not started)

1. **Add non-hurricane events** that EAGLE-I also records (derechos, thunderstorms, nor'easters, ice storms), using ERA5/HRRR gridded wind. That could take the event count from 46 to hundreds.
2. **Train the CNN from scratch on free per-pixel labels** (Meta 1 m canopy height, WorldCover, building footprints, distance to OSM power lines and roads), then add an outage head.
3. **Self-supervised pretraining** on our own ~1.3M Sentinel-2 tiles.
4. **One map-shaped model per storm** whose outage map is scored against EAGLE-I county totals.
5. **Finer or proxy labels:** PowerOutage.us academic access, archived utility outage maps, post-storm vegetation damage, xBD/FEMA damage data.
6. **A tiny CNN trained from scratch** on derived layers, as a cheap baseline.
7. **NAIP 1 m imagery plus OSM power lines** to measure tree-near-line directly.
