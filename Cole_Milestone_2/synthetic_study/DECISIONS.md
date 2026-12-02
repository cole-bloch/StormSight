# Decisions, assumptions and shortcuts: synthetic-data study

This file lists every judgment call in the synthetic-data study, so a reader can see what we chose, why, and
what it costs. Each item was checked against the code (`generate.py`, `augment.py`, `models.py`,
`evaluate.py`, `montecarlo.py`) on 2026-11-17. Where the code and the original brief differ, the code
wins and the difference is noted. File and constant names are given so each claim can be checked.

Short version: we test synthetic-data methods in a **simulated world that we built and calibrated
to the real data**, not on the real data itself. That gives us a known truth and 100 independent
replications per experiment (the target was 200; see §9), but it means every conclusion holds *for this simulator*. See "Biggest caveats" at the end.

---

## 1. Data mode: real data exists, but the study runs on a calibrated simulator

### 1.1 The real data in the repo (used only for calibration)

| File (`data/processed/inputs/`) | Rows | Key columns | What it is |
|---|---|---|---|
| `inputs_pairs.parquet` | 10,567 | `storm_id`, `fips` (one row per county-storm pair) | 46 storms (2016–2025), 1,677 counties. Label `peak_frac_clipped` = peak customers out / customers, clipped to [0, 1] (unitless share). Best-track hazard (`dist_km_bt` km, `wind_peak_kt_bt` kt, `vmax_kt_near_bt` kt, …), exposure (population, canopy, SAIDI, …). 142 columns. |
| `forecast_leads.parquet` | 37,053 | `storm_id`, `fips`, `lead_bucket_h` ∈ {12, 24, 48, 72} | One NHC advisory per county-storm and lead bucket: forecast distance `fc_dist_km`, signed distance `fc_signed_dist_km`, forecast wind `fc_wind_peak_kt`, wind probabilities `wsp34/50/64_*_pct`, QPF `qpf72_*_mm`, P-Surge. |
| `inputs_forecast.parquet` | 194,556 | `storm_id`, `fips`, `advisory_time`, `lead_time_h` | Every advisory (not just one per bucket), with the same forecast features as above plus best-track reference columns. |
| `nhc_forecast_errors.parquet` | 6,016 | `storm_id`, `synoptic_time`, `tau` (h) | NHC official-forecast errors for our storms: `track_err_km` (km), `int_err_kt` (kt, forecast − truth). |

Real label marginals (checked today): mean 0.118, P(y > 0.2) = 0.165, P(y ≥ 0.5) = 0.072, 95th percentile 0.66.

### 1.2 Why a simulator

The question is whether synthetic data **adds information** or only **recycles assumptions**. To answer
it we need (a) a known truth, so we can tell "learned the real signal" apart from "learned our
assumption", and (b) many independent replications, so we can test whether a difference is real
rather than luck in which 46 storms we happened to get. Real data gives one draw of 46 storms
and no noise-free truth. So `generate.py` builds a **true world calibrated to the real data**, and
`montecarlo.py` regenerates it once per seed (100 seeds per experiment after the cut in §9).

### 1.3 How the simulator is calibrated to the real data

- **Exposure**: county exposure is resampled (with replacement) from the 1,677 real counties in
  `data/exposure_pool.parquet` (`pop_density_per_km2`, `tree_canopy_pct`, `saidi_noMED`). The three static
  features are z-scores of log(1 + pop density), tree canopy %, and a **hardening proxy = −log SAIDI**
  (a county with fewer outage-minutes on normal days is treated as better hardened).
- **Storm intensity**: landfall intensities are resampled from the 46 real storms
  (`data/storm_climatology.parquet`, `landfall_vmax_kt`, mean 71.7 kt) plus N(0, 5 kt) noise, clipped to 35–160 kt.
- **Label**: the constants of the hidden outage process were tuned so the simulated label marginals match
  the real ones. Re-checked today on 10 worlds (`python generate.py`):

  | | mean | share = 0 | share < 0.01 | P(y > 0.2) | P(y ≥ 0.5) | q95 |
  |---|---|---|---|---|---|---|
  | simulated | 0.117 | 0.047 | 0.306 | 0.170 | 0.067 | 0.62 |
  | real EAGLE-I | 0.118 | 0.029 | 0.307 | 0.165 | 0.072 | 0.66 |

  The simulator has a few more exact zeros and a slightly lighter extreme tail than the real data.
- **Size**: about 8,300 county-storm units per simulated world (each storm hits 50–300 counties), against
  10,567 real pairs. The simulated worlds are therefore about 20% smaller than the real data.

**No real-data arm was run** (no time). That is a limitation: we never check whether the method ranking
in the simulator holds on the real 46 storms.

## 2. The simulated world (`generate.py`)

- **Geometry**: a straight coastline (y = 0, land is y > 0) and a 75 × 38 grid of county centroids at
  40 km spacing with ±0.3-cell jitter (2,850 counties, about 1,600 km² each). The geometry is a **single
  idealised coastline**, with no Florida peninsula, no bays and no along-coast storm paths.
- **Storm coordinates**: for a county c and a track with landfall point P0 and heading h,
  a = (c − P0)·h is the along-track distance and d = (c − P0)·n the signed cross-track distance (d > 0 = right of motion).
- **Affected counties**: counties with |d| ≤ 300 km and a ≥ −150 km, ordered by a, keeping the first
  `n_cty` ~ U{50, …, 300}.
- **True hazard**: Kaplan–DeMaria inland decay V_near = V_b + (V_0 − V_b)·exp(−k·t) with V_b = 26.7 kt and
  k = 0.095 h⁻¹, where t = max(a, 0)/speed (the K–D landfall reduction factor of 0.9 is not used). Wind
  at the county: a modified Rankine vortex whose decay exponent is set so W(R34) = 34 kt (exponent floor 0.3),
  plus a forward-motion asymmetry of 0.4 × speed (kt) × clip(d / max(|d|, RMW), −1, 1).
- **Storm parameters (true world)**: heading ~ N(0, 30°) clipped to ±70°, speed ~ U(12, 35) km/h,
  R34 ~ LogNormal(log 180 km, 0.35) clipped to 60–450 km, RMW = R34 × U(0.12, 0.30) clipped to 10–100 km,
  landfall x ~ U(600, 2400) km.
- **True outage process** (never shown to the models):
  h = ((W − 20)₊ / 45)^2.5,
  M = exp(0.45 z_pop + 0.55 z_tree − 0.45 z_hard + 0.30 z_tree·1[W > 64]),
  λ = u_s · M · (1.2 h + 0.03),
  y = 1 − exp(−λ ε) with ε ~ Gamma(0.9, scale 1/0.9), and y = 0 with probability p₀ = 0.12 exp(−20(1 − e^{−λ})).
  The noise-free truth is E[y | hazard, exposure, u_s] = (1 − p₀)(1 − (1 + λ/0.9)^{−0.9}) (the Gamma Laplace transform).
- **Unobserved storm effect** u_s ~ LogNormal(0, 1.02), shared by all of a storm's counties. It stands for
  everything the forecast does not show (rain, surge, soil, utility response). It makes counties
  within a storm move together, which is why **the storm, not the county, is the independent unit**
  in every test.
- **Simulator schema** (per unit = one county-storm):
  - `X`: 5 advisories × 6 features. The features are d_fc/100, |d_fc|/100 and a_fc/100 (km/100), V_near_fc/50 and W_fc/50 (kt/50), and R34_fc/100 (km/100). Advisories are in time order 72, 60, 48, 36, 24 h.
  - `Z`: 3 exposure z-scores (z_pop, z_tree, z_hard).
  - `y`: observed share.
  - `ey`: noise-free truth.
  - `W_true`: true peak wind (kt).
  - `storm`, `county`: ids.

## 3. Forecast-error model

- **Track error** follows the brief: mean radial error **40 / 60 / 80 / 100 / 120 nmi at 24 / 36 / 48 / 60 / 72 h**
  (`TRACK_ERR_NM`). Along- and cross-track errors are each N(0, σ²) with σ = mean error / √(π/2), so the radial error is Rayleigh with that mean.
- **The real NHC errors in our storms are smaller.** From `nhc_forecast_errors.parquet` the means are
  34 / 48 / 63 / 80 / 99 nmi at 24 / 36 / 48 / 60 / 72 h, so **the simulated world is about 20% (17–26%) more pessimistic**
  than NHC was for our storms. Synthetic methods that "correct" for track error may therefore look somewhat better here than they would on real data.
- **Intensity error** σ = 14.0 / 13.5 / 13.0 / 12.0 / 10.5 kt at 72 / 60 / 48 / 36 / 24 h (`SIG_INT_KT`), rounded and smoothed from
  Mark's maximum-likelihood fit on `origin/mark-milestone2` (`m2/out/error_model_track.csv`: 14.2 / 12.1 / 13.3 / 12.4 / 11.0 kt). No intensity bias.
- **Heading error** σ = 7 / 6 / 5 / 4 / 3° and **log-R34 error** σ = 0.25 / 0.22 / 0.20 / 0.16 / 0.12 at 72 → 24 h. These two are our own choices, not fit to data.
- **AR(1) across advisories**, r = 0.7 (`AR_R`), so successive advisories of one storm are coherent
  (a storm forecast too far right at 72 h tends to still be too far right at 60 h).
- 5 advisories at 72, 60, 48, 36, 24 h. **Models are evaluated at 72, 48 and 24 h** (`EVAL_LEADS`).
  The intermediate 60 and 36 h advisories only feed the GRU's sequence.

## 4. Monte Carlo and cross-validation design (`montecarlo.py`)

- **One task = one seed.** Each seed (a) **regenerates the whole world** (new county map, storms,
  forecast errors and outages), and (b) **bootstraps the storms with replacement** (as the brief asked).
  Seeds 0..99 per experiment (the target was 0..199; cut, see §9).
- **World seeds.** `main` and `main_gru` use the same world seeds (offset 0), so seed s is the **same world, bootstrap
  and folds** in both and the GRU pairs with ridge/xgb by seed. `scarce15` and `scarce30` use offsets 50,000 and 60,000,
  so they are **independent worlds**. Comparisons across sample sizes are therefore unpaired (Welch t / Mann–Whitney).
- **Bootstrap duplicates.** On average only about 63% of the storms in a draw are distinct (1 − (1 − 1/n)ⁿ, about 29 of 46),
  so the effective sample is smaller than 46. Duplicates are separate "instances" for scoring (`instance`)
  but keep their **original storm id** for grouping.
- **Grouped 5-fold CV by original storm id** instead of leave-one-storm-out (LOSO), for compute. All bootstrap copies of a
  storm sit in the same fold (`make_folds`), so a storm is never in both train and test. `evaluate.check_folds`
  asserts this on every seed, and the per-fold `overlap` column in `_checks` must be 0.
  The 5-fold training sets hold about 80% of the storms, against about 98% under LOSO, so absolute skill is slightly pessimistic.
- **Pooled out-of-fold scoring.** Every real unit gets exactly one out-of-fold prediction. Metrics are computed on the pooled
  predictions per condition × model × lead.
- **Synthetic data is built per fold from that fold's training storms only.** For each fold, each method generates its largest
  set once (size = max ratio × n_train). The smaller ratios are **nested prefixes** of it, so 1× ⊂ 2× ⊂ 5× ⊂ 10×.
  `ratio` = synthetic units / real training units in the fold.
- **The test set is always real** (`check_test_is_real`). Synthetic units live in separate arrays and are never indexed into the real table.
- **The physics/recycled storm pool is shared across folds** (one pool per seed, drawn on the world's county map
  before the folds). It uses no outage labels, so it cannot leak test labels. It does use the exposure of all mapped
  counties, including test-storm counties, but exposure is known before any storm, so this matches the real setting.
- Recycled (M4) labels are refit per fold on that fold's real training rows only.

## 5. Synthetic methods (`augment.py`)

| | method | what it does | how it enters training |
|---|---|---|---|
| M1 | `baseline` | real training data only | — |
| M1′ | `baseline_long` | real only, **same compute as pretrain + fine-tune**: the control for M3/M4 | — |
| M2 | `perturb` | new forecast for each training storm: error = real error + fresh draw from the error model. **The training forecast-error variance doubles.** Real labels kept. | augment (pooled with real) |
| M2b | `redraw` | **added variant (not in the original brief)**: new forecast centred on the **true track**, error = fresh draw only, so the error variance stays realistic. Real labels kept. Real-world analogue: the HURDAT2 best track, which exists for every past storm. | augment |
| M3 | `physics` | synthetic storms on the known county map, labels from a HAZUS-style fragility curve | pretrain → fine-tune |
| M4 | `recycled` | the **same synthetic storms as M3**, labelled by XGBoost fit to the fold's real rows + resampled residuals | pretrain → fine-tune |
| M5 | `copula` | Gaussian copula on the real training rows | augment |
| M6 | `smote` | SMOTE among severe (y ≥ 0.5) training rows | augment |

"Adds information" group = perturb, redraw, physics. "Recycles" group = recycled, copula. SMOTE is a tail-targeting extra in neither group.

Method details:
- **M2/M2b**: duplicated training storms (from the bootstrap) get independent jitters. The jitter is a full AR(1) error draw
  (track, heading, intensity, R34) recomputed through the same feature code as the real forecasts.
- **M3 physics**:
  - **Fragility curve.** P(damage | W) = Φ((ln W − ln θ_c)/β), with θ = 65 kt and β = 0.45. The median capacity is lowered by exposure:
    θ_c = θ·exp(−(0.12 z_pop + 0.15 z_tree − 0.12 z_hard)). These exposure coefficients are about a quarter of the truth's
    (0.45 / 0.55 / 0.45), and they act on a different scale (log wind capacity, not log outage rate). The label is 0.95·P + 0.01.
  - **Labels from true wind, features from forecasts.** The label uses the synthetic storm's **true** wind; the features use simulated **forecasts** of it.
  - **Cruder storm climatology.** Synthetic storms come from a parametric climatology, not the true one. Intensity is lognormal with the real mean and sd of log intensity. Headings are wider (sd 35° vs 30°), speeds are 10–40 vs 12–35 km/h, and R34 is LogNormal(log 200, 0.40). There is **no storm effect** (u = 1).
  - **The fragility is an "engineering prior"** chosen by hand. It was deliberately **not fit to y**: if it were, it would recycle the real labels.
  - **Misspecification test**: slope × 0.7 ("flat", β/0.7 ≈ 0.64) and × 1.3 ("steep", β/1.3 ≈ 0.35), at ratios 1 and 5 in `main` only.
- **M4 recycled**: an XGBoost regressor (squared error, 150 trees, depth 4, learning rate 0.08, subsample 0.8) on the **24 h advisory + static features**
  of the fold's real training rows. Its predictions on the synthetic pool, plus residuals resampled from its own training fit, clipped to [0, 1],
  are the labels. Because the storms are identical to M3's, **M3 vs M4 differ only in the label source**: physics knowledge vs
  a model of the real data. That makes M3 vs M4 the cleanest test of the question.
- **M5 copula**: **self-implemented** Gaussian copula with empirical marginals (inverse empirical quantile function, so the
  zero-inflated label is reproduced) and normal-scores correlation over the 34-dimensional flattened unit (30 advisory features
  + 3 static + y). Synthetic rows have no storm structure (each gets its own fake storm id). **SDV/CTGAN were not used**: they are
  not installed in the shared venv, the study rule is no new packages, and there was no time.
- **M6 SMOTE**: severe = y ≥ 0.5, k = 5 nearest neighbours in the standardised 33 features. The label is interpolated together with the features.
  If fewer than 6 severe rows exist, the top 10% of y is used instead. **The ratio is relative to ALL real training units**, so
  SMOTE at ratio 5 adds about 5× the whole training set in severe-only rows. This oversamples the tail very heavily (severe rows are about 7% of the real data).
  (If a fold had more than 3,000 severe rows, the partner would be a random severe row instead of a nearest neighbour, to bound memory. With ~7% severe out of ~7,500 training units this never triggers.)

## 6. Models and loss (`models.py`)

All three models use Cole's asymmetric loss L = α^{1[ŷ < y]}(ŷ − y)² with **α = 2 everywhere** (under-prediction costs twice as much).
Its minimiser is the τ-expectile with τ = α/(1 + α) = 2/3.

- **Pooled across leads.** Ridge and XGBoost fit **one model across all three leads**, with lead/72 as a feature. Each row is a unit's latest advisory at that lead + static.
  The GRU is **causal**: its output at advisory k only sees advisories ≤ k.
- **ridge**:
  - **Fit.** Expectile ridge via IRLS (8 iterations, weight α where the current fit under-predicts), λ = 1, on a hand-built basis. The basis has W, W², W³, e^{−|d|}, |d|, V_near, d, a, R34, Z, Z·W and lead one-hots, all standardised.
  - **Pretraining.** Fit on synthetic data, then refit on real data with the ridge penalty pulling toward the pretrained coefficients, λ = 0.1·n, where n = real training rows (units × 3 leads).
  - **Caveat: ridge `baseline_long` is identical to `baseline`.** A closed-form fit has no "more training steps" (`'none'` and `'long'` take the same branch). Ridge M1′ − M1 differences are exactly 0, and tests on them are degenerate.
- **xgb**:
  - **Model.** XGBoost with the asymmetric loss as a custom objective (gradient 2w(ŷ − y), hessian 2w). Settings: 200 rounds, depth 4, learning rate 0.08, min_child_weight 5, subsample 0.8, colsample 0.9, hist with max_bin 64, base_score = mean(y).
  - **Pretraining.** 200 rounds on synthetic data, then 100 more on real (continued boosting).
  - **Compute-matched control.** `baseline_long` = 300 rounds on real.
- **gru**:
  - **Model.** 1-layer GRU, hidden size 24, then a head (Linear 24→16, ReLU, Linear 16→1) and a sigmoid. Inputs per step: 6 features + 3 static + lead.
  - **Training.** 400 Adam steps, batch 256, learning rate 3e-3. Standardisation always comes from the real training rows.
  - **Pretraining.** 400 steps on synthetic data, then a 250-step fine-tune on real at learning rate 1e-3. `baseline_long` = 400 + 250 steps on real.
- **Equal steps regardless of data size.** Augmented training uses the same number of rounds/steps as the baseline, so at high ratios each real unit is seen less often. This is deliberate: we measure the effect of the data, not of extra compute.
- **No hyperparameters were tuned** for any method or ratio. A method that needs different settings at large ratios is not given them.
- **macOS OpenMP**: xgboost must not run after torch is imported in the same process (segfault). `montecarlo.py` therefore runs all xgboost work first:
  the recycled labels for every fold, then the "tab" phase, and only then the GRU phase.

## 7. Metrics (`evaluate.py`)

All metrics are computed on real held-out units only, per lead.
- `mae`, `rmse` vs observed y. **`mae_truth`** is MAE vs the noise-free truth E[y | true hazard, exposure, u_s]. This truth includes the unobservable
  storm effect, so even a perfect forecast model cannot reach mae_truth = 0.
- `rho_pooled` = Spearman over all test units. **`rho_storm`** = the mean within-storm Spearman (how well counties are ranked inside a storm).
- **Severe** = y ≥ 0.5, flagged when ŷ ≥ 0.5 (`rec50`, `prec50`). **Top decile**: true top 10% of y vs predicted top 10% of ŷ (`rec_top10`, `prec_top10`).
- **ECE**: 10 equal-width bins of ŷ, Σ_b (n_b/N)·|mean ŷ_b − mean y_b|. **Caveat:** ECE measures distance from the *mean*, but α = 2 targets the
  2/3-expectile. Every model is therefore expected to over-predict at high ŷ (reliability points below the diagonal), and ECE is only meaningful *between* methods.
  Calibration bins with fewer than 50 pooled units are hidden in fig4 (Chat C).
- **Figure conventions (Chat C, `report.py`)**:
  - Bands and error bars = 95% CI of the Monte Carlo mean (t-interval over seeds), not the 2.5–97.5% spread over seeds.
  - Gains in fig1b/5/6/7 are paired relative gains 100·(M1 − cond)/M1.
  - SMOTE panels zoom to the other methods and print "M6 SMOTE off-scale: a to b" when SMOTE would stretch the axis more than 2.5×.
  - fig3 (CD diagram) uses the ratio-5 base variants + M1 + M1′ (k = 8).
- `asym`: the asymmetric loss above, the primary metric.

## 8. Fidelity of the synthetic data (`montecarlo.fidelity`)

- Fidelity is measured on **fold 0 only**, on a synthetic subset the size of the real training set (ratio-1 data). It is not measured for `main_gru`, which has no tabular phase.
- Measures:
  - KS statistic per flattened feature (mean, max, and for y).
  - Correlation-matrix distance ‖C_real − C_syn‖_F / ‖C_real‖_F.
  - **Propensity AUC** (`prop_auc`): logistic regression (C = 0.1) on standardised quadratic features, random 2-way cross-fit, up to 3,000 rows per side. AUC 0.5 means the synthetic data cannot be told apart from the real data.
- **Storm-grouped XGBoost discriminator** (`disc_auc_grouped_xgb`): the first version, an XGBoost discriminator on a random split, gave AUC = 1.0 for perturb and 0.998 for copula (the two we checked). Storm-constant features
  (forecast R34) act as **fingerprints**, and a random split lets the classifier memorise them. The kept version cross-fits by storm group (real storm id vs
  synthetic source storm). It **can fall below 0.5**, by overfitting the real-storm fingerprints of the training half (smoke values 0.24–0.59), so it is reported but not used to rank methods.
- **Finding: both discriminator AUCs are confounded by storm-cluster identity, so neither is a valid fidelity measure here.**
  In the smoke run, prop_auc was ≈ 0.99–1.0 for perturb, redraw, physics and recycled (0.85 for copula, 0.97 for SMOTE). Yet `redraw` is drawn
  from **exactly** the true forecast-error process, so a true fidelity measure would put it at ≈ 0.5. The cause: each storm gets
  one draw of forecast error, so a fold's ~20 real training storms and their synthetic copies form **displaced clusters**. A flexible
  classifier on a random split learns "this cluster is real, that one is synthetic" storm by storm. A single-feature check confirmed
  this: each feature alone gives AUC ≈ 0.50–0.58, and only the joint (storm-identifying) pattern separates them. With storm-grouped splitting the
  classifier instead overfits the training-half storms and inverts. **Decision:** use `ks_mean` and `corr_dist` as the fidelity
  measures. Report the AUCs as a finding (row-wise discriminators mislead when data come in a few large clusters), and flag the AUC rows of
  `fidelity_vs_gain.csv` with `caveat='storm-identity-confounded'`.

## 9. Compute cuts

- The GRU runs only at ratios 1 and 5 (`main_gru`).
- The scarcity experiments (15 and 30 storms) run only at ratios 1 and 5, with ridge and xgb.
- Physics misspecification runs only in `main`, at ratios 1 and 5.
- **Seeds cut 200 → 100 per experiment (16:36).** With all 8 cores busy (plus the other chats' test scripts), each `main` seed took
  ~265 s instead of the ~130 s the smoke test predicted. 200 seeds × 4 experiments would have taken ~2.5 h of compute alone, over the
  2.5 h total budget. So every experiment runs seeds 0–99, and the **full ratio sweep (0.5, 1, 2, 5, 10) is kept** in `main`.
  The 8 `main` seeds finished before the cut were kept (same code, same seeds). If time remains, `main` seeds 100–199 are added; actual
  counts are in the run log below.
- **Compute-matched control `baseline_long` (M1′), added after the smoke test.** Pretraining gives a model more optimisation than the
  baseline: the GRU gets 400 + 250 steps vs 400, and XGBoost gets 200 + 100 rounds vs 200. A pretraining "gain" could therefore just be extra training.
  `baseline_long` trains on real data only with the same total compute (GRU 400 + 250 steps, xgb 300 rounds), so M3/M4 are also compared
  against it (`reference = baseline_long` in `paired_vs_baseline.csv`). For ridge it is identical to the baseline (closed form).

## 10. Process

- **Location**: everything lives under `Cole_Milestone_2/synthetic_study/`. Cole's rule is that all Milestone 2 work stays inside `Cole_Milestone_2/`, and nothing outside it is modified.
- **Work split**: the work was split across four parallel Claude chats:
  - A (core code + Monte Carlo run)
  - B (statistical tests, `stats.py`)
  - C (figures and tables, `report.py`)
  - D (this file and `REPORT.md`)
- Teammates' branches were read with `git show origin/<branch>:<path>` and never checked out.

## Biggest caveats (read these before quoting any result)

1. **We built the truth.** Physics pretraining (M3) can only help as much as our fragility curve resembles our own outage process.
   Both are smooth increasing functions of wind, so the resemblance is partly by construction. Real-world gains could be smaller.
2. **No real-data arm.** Nothing here has been checked on the real 46 storms.
3. **Track error is about 20% more pessimistic than NHC was for our storms.** This may favour methods that help with forecast uncertainty.
4. **Fixed hyperparameters, equal training steps.** A method that only works after tuning is not credited here.
5. **5-fold, not LOSO; bootstrap duplicates.** The effective number of distinct storms per seed is about 29 of 46.

## Run log and cuts

All times are local (2026-11-17). Hardware: Cole's MacBook (8 cores, 8 GB RAM), CPU only. Every seed is checkpointed
(`results/raw/<exp>_s<seed>_*.parquet`, with `_metrics` written last and atomically), so a crash only loses seeds in flight.

**Smoke tests.**
- 16:18–16:22: 5 seeds of `main` (ridge + xgb), 3 of `main_gru` and 3 of `scarce15`, all with exp prefix `smoke_`, which the analysis excludes.
  No crashes, and train/test storm overlap was 0 in every fold. Baseline within-storm ρ ≈ 0.42–0.50, the same range as Cole's real-data M2 (ρ ≈ 0.48 at 48 h).
- Three fixes came out of the smoke run:
  1. The first discriminator (XGBoost, random split) gave AUC = 1.0 for `perturb`, because forecast R34 is storm-constant and acts as a fingerprint.
     It now uses storm-grouped cross-fitting (`disc_auc_grouped_xgb`).
  2. Grouped cross-fitting inverts below 0.5, so a propensity AUC was added as the primary measure (logistic regression on quadratic features, random split).
     That one is still ≈ 1.0 for `redraw`, which is drawn from exactly the true error process, so the AUC is reported as confounded by storm identity (see §8).
  3. The compute-matched control `baseline_long` was added, so the pretrain → fine-tune methods (M3, M4) are not credited for extra training steps.
- 16:27–16:30: 2-seed rerun of `smoke_main` (plus 1 `smoke_main_gru`) confirmed the fixes.

**Full run.**
- 16:31: started all four experiments at 200 seeds each, 8 workers (`montecarlo.py`, one spawn process per seed).
- 16:36: **cut 200 → 100 seeds per experiment.** With 8 seeds in parallel (and other chats' test scripts on the same machine), a `main` seed took
  ~250 s instead of ~110–130 s in the smoke test. 200 seeds × 4 experiments would have run ~2.5 h on their own, over the 2.5 h total budget.
  The full ratio sweep (0.5, 1, 2, 5, 10) and every method were kept, so only the number of seeds was cut. The 8 seeds already finished were kept;
  the 8 in flight were killed and rerun.
- 16:37–16:47: **attempted offload.** Eight "remote" agents were launched to run seeds 100–199 and the GRU/scarcity blocks on cloud machines
  (code pushed to branch `cole-synthetic-study`). Remote agents are not available on this account, so all eight fell back to local
  worktrees and started 8-worker Monte Carlo runs on the same Mac (load average ~43 on 8 cores). They were stopped at ~16:47 and their
  22 orphaned worker processes were killed. They produced **no results** (no seed finished, nothing pushed to any results branch), and their worktrees were removed.
  Cost: ~7–10 min of lost throughput on the main run. Seeds finishing in that window averaged ~316 s, against ~188 s afterwards.
- Per-seed wall time for `main` (each seed sharing the machine with 7 others): before 16:36 ≈ 251 s; 16:36–16:48 ≈ 229 s;
  16:48–16:55 (contention) ≈ 316 s; after 16:55 ≈ 188 s. `main_gru` ≈ 86–256 s per seed; `scarce30` 50–300 s (slow while sharing the 4 performance + 4 efficiency cores of the M3); `scarce15` ≈ 30–60 s.
- No seed failed or errored (`ERROR` count in `results/progress.log` = 0 as of 17:08).

**Final seed counts.**

| exp | seeds | models | ratios |
|---|---|---|---|
| main | 100 | ridge, xgb | 0.5, 1, 2, 5, 10 (+ physics flat/steep at 1, 5) |
| main_gru | 50 (cut from 100 at 17:21) | gru | 1, 5 |
| scarce30 | 48 (stopped at 48 of 50 at 18:00) | ridge, xgb | 1, 5 |
| scarce15 | 48 | ridge, xgb | 1, 5 |

Total Monte Carlo wall time: about 1 h 50 min (16:31 → 18:20). Later cuts: at 17:21 main_gru/scarce30/scarce15 were reduced from 100 to 50 seeds, and at 18:00 scarce30 was stopped at 48 and scarce15 run with 48, both for time. No seed errored. Stats + figures: ≈ 25 s (stats.py ~11 s, report.py ~13 s).
