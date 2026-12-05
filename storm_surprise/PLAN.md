# Plan: redo the "storm surprise" update (Florida's outages -> South Carolina's forecast)

Hand-off plan for a NEW chat. Everything needed is here; do not re-explore the repo beyond the files named.
Written 2026-12-04 after Cole rejected version C at 3 h as the headline (see section 1).

## 0. Rules (Cole's standing preferences)

- **Claude writes all code.** Cole reads results. Replies short and plain (no ML jargon without a one-line explanation).
- **Lead every result with one % number**: density-weighted hit rate, random baseline right next to it.
- **Status update every ~5 min while jobs run** (big heading + time left). Give realistic ETAs: past plans ran 4-8x
  faster than estimated (one LOSO run of the best model = ~9 s; a nested set of 46 x 45 fits = ~4.5 min on 8 cores).
- Run straight through all steps; stop only if something is impossible or a result is wildly off.
- Machine: 8 cores / 8 GB, `.venv/bin/python`, repo root `/Users/cole/milestone_1_stat4243`.
  Never run Anthony's U-Net. Keep the 2024-2025 storms.
- **Folder rule:** all new code and outputs go in `storm_surprise/`. Every other folder (`short_lead/`,
  `model_fixes/`, `outage/`, `cnn/`, `M3/`, ...) and `outage_pipeline.py` are **import/read-only**. Do not call
  functions that write into them (e.g. `short_lead/observed.py:nested()` or `model_fixes/common.py:_signals()` for a
  lead that is not cached: both write files; see section 3 for the safe calls).
- **Git:** stay on the current branch `model-fixes` (`model_fixes/` is still uncommitted there; that is fine).
  Commit or push only if Cole asks. Never put Cole's name or email in requests to outside services.
- Don't re-suggest Anthony's failed ideas (transformers, adding non-hurricane storms).

## 1. Why this redo exists (context)

- Project: predict the share of each county's customers that lose power in a hurricane (`y`, 0-1), 46 Atlantic
  storms 2016-2025, 10,567 county-storm pairs (1,739 severe, y > 0.2). Best model = Anthony's XGBoost
  (`outage/best_xgboost.py`), scored leave-one-storm-out (LOSO).
- `short_lead/` (done) built forecasts closer to the storm. Version B = **per-county lead**: the forecast for county c is
  issued L hours before the storm's centre is nearest county c. Version C = B + observed outages as model inputs:
  storm surprise `obs_S`, number of passed counties `obs_n`, **the county's own outage so far `obs_own`**, nearby
  passed counties' outage `obs_near` (`short_lead/observed2.py`). C at 3 h scored 71.8% (random 8.7%).
- **Cole rejected C at 3 h as the headline** (2026-12-04): all of C's gain comes from counties whose own power is
  already going out at forecast time (outer bands arrive hours before the centre). Counties >= 1% out at forecast
  time: 13% / 21% / 29% / 31% of pairs at 24 / 12 / 6 / 3 h, and **18% / 35% / 51% / 56% of severe counties**. That is
  tracking, not forecasting, and too late for crews.
- **What Cole actually wants:** forecasts for a county with time for crews to act (about 12-24 h before the storm
  reaches it), updated with how the storm did vs. our prediction in counties it already hit ("we predicted 40% in
  Tampa, Tampa got 80%: raise South Carolina's forecast").
- That idea was tested in `short_lead/observed.py` (simple update) and got **beta = 0** in >= 45 of 46 folds. A
  diagnostic (2026-12-04) suggests the surprise was badly defined, not that the idea is dead:
  - Original surprise S0 = density-weighted mean, over ALL passed counties, of log10((obs + 0.001)/(pred + 0.001)).
    Dozens of barely-touched counties (0.1% vs 0.3%) drown out the few that matter.
  - Storm-level correlation (mean surprise of a storm vs. the mean log error of version B on its eligible counties
    that have >= 1 passed county), with two new definitions (defined exactly in section 4):

    | per-county lead | storms | S0 original | S1 big passed counties | S2 total customers out vs predicted |
    |---|---|---|---|---|
    | 24 h | 23 | -0.10 | +0.02 | +0.10 |
    | 12 h | 32 | +0.11 | +0.24 | +0.30 |
    | 6 h | 32 | +0.11 | +0.32 | +0.34 |
    | 3 h | 34 | +0.09 | +0.41 | +0.41 |

  - In principle (final outages, each storm split into its earlier and later half of counties by time of closest
    approach): r = +0.44 across 46 storms, same sign in 65-72% of storms.
- **Honest limits, state them in the report:** (1) only 7-11% of the model's log-error variance is storm-wide (the rest
  is county-level), so even a perfect storm-wide correction gains a few points, not 10; (2) at 24 h only ~27% of
  eligible forecasts have any passed county (many storms are over within a day); (3) S1 and S2 were found after
  looking at these 46 storms, so they must clear the pre-set rule in section 5 and the multiple-testing caveat goes in
  the report.
- Cole thinks "6 h" is the fairest single lead. Data: at 6 h, 51% of severe counties are already >= 1% out (vs 56% at
  3 h), so 6 h is not much cleaner. This redo fixes the problem properly by **scoring only counties with no outage yet**
  (section 4). Report 6 h too (information), but the decision lead is 12 h.

## 2. Scoring (reuse, don't rewrite)

`short_lead/score.py` (import with `sys.path[:0] = [ROOT/"short_lead", ROOT/"outage"]`):
- `attach(pred)`: pred has storm_id, fips, y, pred -> adds pop_density_per_km2, year, peak_time, landfall_time, time_near.
- `metrics(d, mask=None)` -> dict hit_w, rand_w, removed_w, hit_u, rand_u, removed_u, rho, auc, pairs, severe, storms.
  The naive guess (mean of the other storms) is computed on the full set before masking. `fmt(m)` prints one line.
- `compare(d, r, mask, n_boot=1000, seed=0)` -> (diffs dict incl. d_hit_w, d_removed_w, d_removed_w_lo/hi,
  storms_better_maew, ...; metrics of d; metrics of r). Paired bootstrap over storms.
- `model_fixes/common.py:evaluate(pred, reference, label, mask, n_boot, placebo)` -> one row with the numbers, the
  bootstrap difference, the 2016-19 / 2020-25 half signs, the placebo difference and `passes`. Reuse it (import
  `from common import ...` after putting `model_fixes/` on sys.path). Its `passes()` is model_fixes' rule; apply
  section 5's rule yourself from the row's fields.

Hit rate = of the k counties the model ranks highest (k = number of severe counties in the set), the density-weighted
share that really were severe. Error removed = 1 - weighted mean abs error / that of the naive guess.

## 3. Existing data and code (all cached; read-only)

- Tables: `short_lead/data/table_L{L}_pc.parquet` + `tracks_L{L}_pc.npz` for L in 72/48/36/24/18/12/9/6/3.
  Load with `model_fixes/common.py:load("L{L}_pc")` -> (d, tracks); adds pop_density_per_km2 and year.
  Features: `short_lead/run_model.py:features(True)` (per-county set).
- Version B LOSO predictions: `short_lead/results/pred_B_L{L}.parquet` (all leads; columns storm_id, fips, y, pred,
  issued, adv_k, ...). These are the **outer** predictions (each storm predicted by a model that never saw it).
- Nested B predictions (each training storm predicted by a model that saw neither it nor the outer storm):
  `short_lead/results/nested_B_L{L}.parquet` (columns outer, storm_id, fips, pred) for **L = 24, 12, 6, 3 only**.
  For L = 18 compute them in `storm_surprise/` with `model_fixes/common.py:_nested_one(d, Z, tracks, [h], others, {})`
  over all 46 outer storms with joblib (8 jobs; ~4.5 min) and save to `storm_surprise/data/nested_B_L18.parquet`.
- Replay signals (who has passed, observed outage so far at each issue time; no predictions involved):
  `model_fixes/data/cache/signals_L{L}.pkl` = pickle of (s, rep) for **L = 24, 12, 6, 3**. For L = 18 call
  `short_lead/observed.py:signals(18)` directly (reads the cached EAGLE-I replay; writes nothing) and pickle it to
  `storm_surprise/data/signals_L18.pkl`.
  - `s`: one row per pair: storm_id, fips, t_c, adv_k, n_passed, passed_c, notpassed_c, own_obs, near_obs, peaked_c,
    eligible (= not passed and not peaked at t_c).
  - `rep[(storm_id, adv_k)]`: dict of arrays over the storm's counties at that issue time: fips, passed (centre nearest
    >= 12 h before t_c), notpassed, obs (max cleaned customers_out / customers from EAGLE-I rows <= t_c - 1 h),
    near, w (pop density), t.
- `short_lead/observed.py`: `surprise(s, rep, pred)` (S0), `update(p, S, n, beta, k)`, `BETAS`, `KS`, and `run(L)`
  shows the nested beta/k fit (copy the logic, do not call `run`, it writes into short_lead/results).
- `model_fixes/common.py:xfold(d, Z, tracks, test, train)` fits the best XGBoost on `train` storms and predicts `test`
  storms averaged over the 200 simulated tracks (same as `outage/best_xgboost.py:fold`). `loso_splits(storms)`.
- Customers per pair: `data/processed/modeling_table.parquet` column `customers` (key storm_id, fips).
- Version C reference (for information only): `short_lead/results/pred_C2_L{L}.parquet` (L = 24/12/6/3).
- Gust-filled tables (model_fixes fix 3, Cole leaning to adopt): `model_fixes/data/table_L{L}_pc.parquet` (all leads).

## 4. What to build (all definitions fixed now, before scoring)

**Leads:** per-county 24, 18, 12 h (decision leads; 12 h is primary), 6 h (information, Cole's request).

**Evaluation set E_L (the fair set):** pairs that are `eligible` (storm centre not yet nearest the county and county not
yet peaked at t_c) **and** `own_obs < 0.01` (less than 1% of the county's customers out at t_c). Also report the subset
of E_L with n_passed > 0 (the only pairs an update can change). Reference = version B on the same pairs.

**Surprise definitions** (per storm and issue time, over the passed counties of `rep[(sid, adv_k)]`; `p` = B prediction
of those counties: outer B prediction for the held-out storm, nested B prediction (rows with outer == held-out storm)
for training storms; `cust` = customers):
- **S0** (original, for reproduction): `observed.surprise` (density-weighted mean log ratio over all passed counties).
- **S1** (big passed counties): customer-weighted mean of log10((obs + 0.001)/(p + 0.001)) over passed counties with
  max(obs, p) >= 0.05; 0 if there are none; n1 = number of such counties.
- **S2** (totals): log10((sum obs*cust + 1) / (sum p*cust + 1)) over all passed counties; n = n_passed.

**Variants:**
- **U0** simple update with S0 (should reproduce beta ~ 0: a check that the harness matches short_lead).
- **U1** simple update with S1 (shrink with n1). **U2** simple update with S2 (shrink with n_passed).
  Update: log10(pred_B + 0.001) += beta * S * n/(n + k). Grid: beta in -0.5..1.5 step 0.1, k in observed.KS.
  Fit per outer storm h by minimising the density-weighted MAE over the TRAINING storms' E_L pairs with n > 0, using
  their nested predictions and nested surprises (exactly the logic of `observed.run`, but on E_L). Apply to h with its
  outer surprise. Pairs with n = 0 keep pred_B.
- **M** model input: XGBoost with `features(True) + [S1, S2, n_passed]` (no own_obs, no near_obs), trained on ALL
  training pairs (training storms' surprises from nested predictions), held-out storm's surprises from its outer B
  predictions; fit with `xfold`. Scored on E_L.
- **Mn** (information only): M + near_obs (passed neighbours within 200 km).

**Placebo** (for each variant that passes): within each lead, permute the surprise values (S1/S2 and n together, per
(storm, adv_k) unit) among the units of OTHER storms (seed 0), refit, score on E_L.

**Helene check:** Helene = `AL092024`. Report North Carolina (fips starting "37") E_L pairs at 24 and 12 h: B vs the
best variant (mean abs error, number of pairs). Note from short_lead: FL's outages were not worse than predicted
(surprise ~ -0.1), so do not expect NC to improve.

**Gust-fill repeat (last step, information):** rerun B, nested B and the best variant at 12 h on the gust-filled table
`model_fixes/data/table_L12_pc.parquet` (~10 min) and report it as one extra row.

## 5. Pre-set adoption rule (decide before looking)

A variant is adopted if, at **12 h** (or at 24 h), on E_L, vs version B:
1. error-removed gain with 95% bootstrap interval lower bound > 0;
2. hit rate not down by more than 1 pt;
3. error-removed gain has the same sign in 2016-19 and 2020-25;
4. the placebo gain's interval includes 0 and is less than half the real gain.
If more than one passes, take the larger 12 h error-removed gain; simple update (U) beats model input (M) on ties
within 0.3 pts. Report everything, including failures, and say plainly that 5 variants x 3 leads were tried
(chance of one false pass is real). If nothing passes, say so in the first line of the report.

## 6. Steps and time (calibrated; total ~45-60 min)

1. `common.py` (5 min): paths, loaders (signals pickles, B outer, B nested, customers), E_L mask, S0/S1/S2 functions,
   the beta/k fit, run_U(L, which), run_M(L, extra).
2. **Check** (2 min): S0 from your code equals `obs_S`-style values from `observed.surprise` for L = 12, and the
   storm-level r table in section 1 reproduces (+-0.01). Stop if not.
3. L18 signals + nested B (~6 min, background).
4. U0/U1/U2 at 24/18/12/6 (~5 min total: no model refits).
5. M and Mn at 24/18/12/6 (~4 x 2 x 1.5 min, nested surprises reuse nested B, no new nested fits).
6. Placebos for passing variants, Helene check, gust-fill repeat (~15 min).
7. `results/summary.csv`, one figure (load the `dataviz` skill first): hit rate on E_L vs lead for B and the best
   variant; and `REPORT.md` (section 7).

## 7. REPORT.md (short, plain English)

- Line 1: the answer, e.g. "Using Florida's outages raises the 12 h forecast for counties with no outages yet from X% to
  Y% (random Z%)" or "does not help".
- Table: per-county lead 24/18/12/6 h x {B, U0, U1, U2, M, Mn}: hit_w, removed_w, d_removed_w [CI], storms better,
  n pairs in E_L and with n > 0, passes.
- **The fair headline numbers for the project** (Cole's request): version B on E_L at 24, 12 and 6 h (no outage data
  used, no county already losing power), plus the best passing variant; next to A at 36 h (56.7%; 59.9% with gusts
  filled) for crew staging. Recommend one number to quote, with its random baseline.
- Limits: storm-wide share of error 7-11%; few passed counties at 24 h; S1/S2 found after looking.
- How to rerun.

Then stop and summarise for Cole in a few lines (lead with one %), and update memory
(`stat4243-xgb-causal-plan.md`) with the outcome.
