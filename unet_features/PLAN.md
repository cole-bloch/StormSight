# Plan: feed Anthony's U-Net storm outlines into the outage model (add test + swap test)

Written 2026-12-05 for a new chat. Read this whole file first; it has everything needed. All new code and outputs go
in `unet_features/` (this folder). No commits unless Cole asks.

## 1. Why we are doing this

- STAT 4243 is a deep-learning course, and the project has to use deep learning. Anthony built a U-Net
  (`boundary/`) that looks at infrared satellite pictures and draws, every 3 h:
  - the storm's center (a "live" tracker)
  - the cloud shield
  - the 34 / 50 / 64 kt wind rings
- Its outlines are close to NOAA's after-the-fact record. Wind-ring edges are off by about 85 / 40 / 27 km for
  34 / 50 / 64 kt, roughly NOAA's own uncertainty. The center is off by 66 km on average.
- The point was always to feed this into the outage model. It has never been wired in. This plan does that, two ways:
  - **Add test:** the headline model plus U-Net inputs. Does it get better, or at least not worse?
  - **Swap test:** remove NHC's description of the storm right now and put the U-Net's in its place. How much of
    NOAA's information does the U-Net recover from satellite pictures alone? This is the deep-learning result for
    the report.
- **Honest expectation, to state in the report:**
  - The add test will probably gain little. Anthony gave the model NOAA's *real* wind radii, which is not honest,
    and rank correlation moved −0.005 ("radii barely matter even when real", `cnn/EXPERIMENTS_LOG.md` line 217).
  - At 12 h, even the real storm path adds nothing (65.9% → 65.9%).
  - The swap test is where the U-Net can look good.

## 2. Hard rules

- **Never run or load the U-Net** (`boundary/train.py`, `model_v4_fold*.pt`, torch). Cole's laptop can't handle it.
  Use only its saved outputs (section 3).
- **Folder rule:**
  - New code and outputs go in `unet_features/` only.
  - Import from `model_fixes/` and `short_lead/`; never edit them.
  - Name the local helper module `uf.py`, not `common.py`, because `common.py` would shadow
    `model_fixes/common.py` on `sys.path`.
- **Environment:**
  - Use `.venv/bin/python` from the repo root and `nice` for long runs.
  - Reports are plain English, short bullets and tables.
  - Lead with one % number: density-weighted, with the random baseline.
- **Status updates:**
  - Give Cole a short status update about every 5 minutes while jobs run, with a realistic time left.
  - Past runs here took 4–8× less time than first estimated, so calibrate from measured run times.
- **Scope:** don't re-propose ideas that already failed:
  - storm surprise
  - utility profiles
  - forecast rain
  - XGBoost tuning
  - yes/no classifier
  - ensemble tracks
  - transformers

## 3. The data (all local, already checked)

**U-Net outputs: `data/processed/boundary/metrics_v4.parquet`**

- 1,420 rows: one per storm × 3-hourly satellite frame, all 46 storms.
- Frames run from 72 h before landfall to 36 h after; median 36 frames per storm.
- **Every frame was drawn by a U-Net that never saw that storm.** It was trained in 5 folds by storm; see
  `data/processed/boundary/folds.csv` (`storm_id`, `fold`, `frames`).
- **Columns to use:**
  - `storm_id`, `time` (dtype `datetime64[us]`: cast to `[ns]` before `merge_asof`)
  - `track_lat`, `track_lon`: the U-Net's own live center. NaN in 5.4% of frames (no center found).
  - `shield_pred_km2`, `wind34_pred_km2`, `wind50_pred_km2`, `wind64_pred_km2`: area the U-Net marks (probability
    ≥ 0.5) inside a 1000 km circle around the storm (`boundary/evaluate.py` `scores()`). Never NaN.
- **Columns NOT to use as U-Net inputs** (they are NOAA's or are scores against NOAA):
  - `lat`, `lon`, `vmax_kt`, `status`
  - `*_label_km2`
  - `*_iou`, `*_edge_km`, etc.
  - `track_err_km`
- Spearman correlation of `wind34_pred_km2` with NOAA's 34 kt area is 0.64 across frames.

**NOAA's own ring areas** (for the reference variants only, not honest):
`data/processed/boundary/labels.parquet`, columns `time, storm_id, lat, lon, vmax_kt, shield_km2, wind34_km2,
wind50_km2, wind64_km2`. This is the same answer key the U-Net was trained on.

**Model table for the headline: `model_fixes/data/table_L12_pc.parquet`**

- 10,567 rows; per-county 12 h lead; gust-filled ("fix 3").
- Key columns:
  - `storm_id`, `fips`, `y`
  - `issued`: the advisory issue time for that county, `datetime64[ns]`, about 13 different times per storm
  - `rc_dist_km`: county distance to NHC's forecast track
  - `rc_vmax_now_kt`, `rc_pmin_now_mb`: NHC's current strength at the advisory
  - `rc_p34`, `rc_p50`, `rc_p64`: NHC's wind-speed probabilities
- Load it with `model_fixes/common.py` `load("L12_pc", table_dir=ROOT / "model_fixes/data")`. That returns
  `(d, tracks)` and adds `pop_density_per_km2` and `year`.
- **County centroids:** `cnn/radii_features.py` `county_latlon(fips)` returns lat, lon arrays. It needs
  `outage_pipeline`; the `model_fixes/common.py` imports already put `cnn/` and the root on `sys.path`.

**Coverage (measured):** with "latest frame ≤ `issued` − 1 h":
- every pair has a frame
- 88.2% have one at most 6 h old (median age 2 h)
- 9 storms have inland counties issued after the last frame

## 4. Harness (reuse; do not rewrite)

From `model_fixes/common.py`:
- `load`
- `features(per_county=True)`: the 51 inputs of the headline model, i.e. `outage/features.txt` plus `rc_notice_h`
- `run_split(d, Z, tracks, loso_splits(storms))`: leave-one-storm-out over 46 storms. It trains on the true track
  and averages the held-out storm over 200 simulated tracks around NHC's forecast.
- `evaluate(pred, reference, label, placebo=...)`: density-weighted hit rate and error removed, a paired storm
  bootstrap (1,000 draws, seed 0) against the reference, signs in 2016–19 vs 2020–25, storms better, and
  `passes`. `show(row)` prints it.
- New inputs: add columns to `d` and append their names to `Z`. `xfold` uses `Z` for both training and held-out rows.
  The 5 track inputs `G` are handled separately, so don't touch them.
- **Reference = the headline:** `model_fixes/results/pred_best_B12.parquet`. It scores 66.5% density-weighted hit
  (random 8.7%) and 68.1% error removed (made by `model_fixes/best_short.py`).

## 5. U-Net inputs (exact definitions; fix these before running anything)

For each (storm, county): frame f = the latest U-Net frame of that storm with `time ≤ issued − 1 h`. If f is more
than 6 h old, every U-Net input is NaN (XGBoost handles missing values).

| Input | Definition |
|---|---|
| `u_r34_km`, `u_r50_km`, `u_r64_km` | sqrt(`windK_pred_km2` / π): ring size as an equivalent radius (0 if no ring) |
| `u_rshield_km` | sqrt(`shield_pred_km2` / π) |
| `u_r34_chg12`, `u_r64_chg12` | radius at f minus radius at the frame 12 h earlier (NaN if that frame is missing) |
| `u_m34`, `u_m50`, `u_m64` | `u_rK_km − rc_dist_km`. Positive means the county falls inside the U-Net's K-kt ring as the storm passes along NHC's forecast track. Uses the forecast track in both training and testing, so it is consistent. |
| `u_dist_now_km` | great-circle distance from the county centroid to the U-Net's center (`track_lat`, `track_lon`) at f. NaN if no center. |
| `u_age_h` | age of frame f in hours |

**Groups:**
- **STATE** = `u_r34_km, u_r50_km, u_r64_km, u_rshield_km, u_r34_chg12, u_r64_chg12, u_age_h`
- **PLACE** = `u_m34, u_m50, u_m64, u_dist_now_km`
- **UNET** = STATE + PLACE

**NOAA-ring reference inputs** (`n_*`): the same formulas from `labels.parquet` at the same frame times, using
`lat`/`lon` (NOAA's position) for `n_dist_now_km`. NOT honest: this is NOAA's after-the-fact record. It is only a
yardstick for "how good are the U-Net's rings as model inputs".

## 6. Variants (all at B 12 h, leave-one-storm-out, against the headline)

**Add test**
- **ADD (primary):** headline inputs + UNET (11 inputs).
- ADD-STATE, for information only: headline + STATE.
- ADD-placebo: ADD with the U-Net inputs moved to a different storm, to check whether any gain is real.
  - Use one fixed permutation of storm ids (`numpy.random.default_rng(0)`).
  - Each storm gets another storm's STATE inputs, aligned by hours before landfall (`hours_to_landfall` in
    `metrics_v4`), nearest frame.
  - Recompute `u_m*` from those radii and this county's `rc_dist_km`.
  - Shuffle `u_dist_now_km` among counties within the same storm (seed 0); another storm's center would be
    geographically meaningless.

**Swap test.** NHC's "storm right now" inputs = `rc_vmax_now_kt`, `rc_pmin_now_mb` (current strength) and
`rc_p34`, `rc_p50`, `rc_p64` (wind-speed probabilities). Keep everything else, including the forecast track and
GEFS gusts. The U-Net can't forecast the future, so the forecast track stays NHC's.

| Variant | NHC "right now" inputs | Added |
|---|---|---|
| FULL | kept | nothing (= the headline, reference) |
| DROP | removed | nothing |
| **SWAP (primary)** | removed | UNET |
| SWAP-placebo | removed | UNET from another storm (same permutation as above) |
| NOAA-SWAP (not honest) | removed | the `n_*` inputs |

**Swap summary numbers:**
- **Recovery** = (SWAP − DROP) / (FULL − DROP), on error removed and on hit rate. Same for NOAA-SWAP.
- Report recovery only if FULL − DROP is clearly positive (its bootstrap 95% range above 0). Otherwise say plainly:
  "NHC's right-now inputs weren't needed either", and give SWAP vs FULL directly.
- Also report SWAP vs NOAA-SWAP: how close the U-Net's rings come to NOAA's own as model inputs.

**For information only, not used for decisions:** ADD and SWAP at B 6 h (`table_L6_pc`) and A 12 h (`table_L12`),
references `pred_best_B6` and `pred_best_A12`.

## 7. Decision rules (set before running; Cole agreed 2026-12-05)

- **Keep the U-Net inputs in the final model ("do no harm")** if ADD at B 12 h meets both:
  - the 95% range of the change in error removed is not entirely below 0 (`d_removed_w_hi ≥ 0`)
  - hit rate is not down by more than 1 point
- This is looser than the rule used for every other change (`passes()`). The course requires the deep-learning
  piece, and the write-up must say so.
- **Say "the U-Net helps"** only if ADD also passes the standard rule: `passes()` with the placebo.
- **The swap test has no keep decision.** It is a measurement; report it as one.
- **If ADD is kept, the new headline is ADD at B 12 h.** Also give its strict real-time number: rerun with
  `overfit_12h.py`'s `no_later_siblings()` splits.

## 8. Checks (do these first; stop and report if any fails)

1. **Harness:** FULL reproduces `model_fixes/results/pred_best_B12.parquet` exactly (max absolute difference
   < 1e-9; 66.5% / 68.1%).
2. **Feature table:**
   - exactly 10,567 rows, one per (storm_id, fips)
   - print coverage: share of pairs with frame age ≤ 6 h (expect about 88%)
   - print the share of NaN per input
3. **No look-ahead:** assert frame time ≤ `issued` − 1 h for every pair.
4. **Every storm is held out from its own frames:** each `storm_id` in the table appears in `folds.csv`. Say in the
   report that held-out frames come from a U-Net that never saw that storm.
5. **Ring sanity:** Spearman of `u_r34_km` with NOAA's radius at the same frames is about 0.6.
6. **Same seed:** run ADD twice and get identical predictions.

## 9. Known caveats (put them in the report)

- **The U-Net never sees outages,** so it cannot leak the answer. Training storms' U-Net inputs come from U-Nets
  that saw the held-out storm's satellite pictures and NOAA rings, but never its outages. That is acceptable;
  say it.
- **Small uses of NOAA information:**
  - The U-Net tracker is told the storm's NOAA position once, at the first frame.
  - The ring areas are measured inside a 1000 km circle around NOAA's position, leaving out pixels with no label.
  - In real time, NHC's advisory gives the current position, so this is minor.
- **Rings are asymmetric;** an equivalent radius ignores shape. The saved maps (`pred_v4/`) that would give shape
  are not on this laptop. Don't try to get them without asking Cole.
- **Frames end 36 h after landfall,** so some inland counties of 9 storms have no recent frame (NaN).

## 10. Outputs

- `unet_features/uf.py`: builds the U-Net and NOAA input tables, with the checks in section 8.
- `unet_features/run.py`: all variants, writing `results/summary.csv` (one row per variant: `evaluate()` fields
  plus recovery) and `results/pred_<variant>.parquet`.
- `unet_features/figure.py`: one bar chart of error removed and hit rate per variant, with 95% ranges, written to
  `figures/unet_tests.png`. Load the dataviz skill before writing it.
- `unet_features/REPORT.md`:
  - **Headline:** one sentence each for the add and swap tests.
  - Tables for both tests.
  - The keep decision under section 7.
  - Caveats.
  - How to rerun.
- Add `unet_features/.gitignore` containing `results/*.parquet`.
- **Update `WHAT_HELPED.md`** at the repo root: add the result under "Helped" or "Did not help", plus a line for the
  swap test under "Checks". If the U-Net inputs are kept, also update "The model to quote".
- **Runtime, measured 2026-12-05 on Cole's M3 (8 cores, 8 GB):**

  | Step | Time |
  |---|---|
  | One XGBoost fit | 0.52 s |
  | One LOSO run (46 fits, 8 jobs, 200 tracks) | 9.0 s |
  | `evaluate()` with its 1,000-draw bootstrap | 1.5 s |
  | **Per variant** | **about 10.5 s** |

  - About 14 runs: roughly **3 minutes of compute in total**, plus under 30 s to build the inputs. There are no
    downloads.
  - Nearly all the wall time is writing the code and the report. Don't run anything in the background or schedule
    watchers. Just run it.

## 11. Context, if needed

- Scoring and metrics: `short_lead/score.py`.
  - Hit rate = of the counties with more than 20% out, the density-weighted share caught in the model's top list.
  - Error removed = 1 − weighted mean absolute error / that of a naive guess.
- What helped so far: `WHAT_HELPED.md`. Only the gust fill helped; the model is 2–3 points below a
  perfect-information ceiling of about 70.4–70.9% error removed.
- The U-Net's own report: `boundary/IMPROVEMENTS_LOG.md` and `boundary/report/StormSight_boundary_tracker.pdf`.
