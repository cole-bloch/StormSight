# Shared context for all chats (read this first)

Project: STAT 4243. Predict the share of each county that loses power in a hurricane from NHC forecast data only.
Question: does synthetic data that **adds real information** (forecast perturbation, physics pretraining) beat synthetic
data that **only recycles assumptions** (model-labelled fake storms, Gaussian copula), and is the difference statistically real?

Study folder (everything lives here): `/Users/cole/milestone_1_stat4243/Cole_Milestone_2/synthetic_study/`
Python: `/Users/cole/milestone_1_stat4243/.venv/bin/python` (has numpy, pandas, scipy, sklearn, xgboost, torch, matplotlib; NOT statsmodels/sdv/seaborn — do not pip install).

## Ground rules for every chat
- Only create/edit the files your chat OWNS (listed in your chat file). Read anything.
- Never modify anything outside `Cole_Milestone_2/`. No `git checkout`/`switch`/`commit`/`push`. Read teammates' branches with `git show origin/<branch>:<path>`.
- Chat A is running the Monte Carlo on all 8 cores. Do not start CPU-heavy jobs; quick tests on the files that already exist are fine.
- Never `import torch` in a process that also uses xgboost (macOS OpenMP segfault). Stats/figures don't need torch.
- Cole wants a status update roughly every 5 minutes as a big markdown heading, e.g. `# ⏱ ~25 min left — writing Nemenyi test`.
- Don't stop to ask questions. Choose the most reasonable option, note it in your handoff file and keep going.
- When finished, write `handoff/DONE_<your letter>.md` (what you built, how to run it, anything Chat A must know).

## Files and who owns them
| Chat | Owns |
|---|---|
| A (core + run) | generate.py, augment.py, models.py, evaluate.py, montecarlo.py, run_all.sh, results/raw/, final REPORT.md executive summary + numbers |
| B (stats) | stats.py, results/stats/ |
| C (figures) | report.py, figures/, results/tables/ |
| D (docs) | DECISIONS.md, REPORT.md (everything except the final numbers, which A fills in) |

## What the pipeline does (read the code docstrings for detail)
- `generate.py`: simulated "true world" calibrated to the real data (46 storms; county exposure resampled from the 1,677 real counties; label marginals match real EAGLE-I peak_frac_clipped). Track error 40/60/80/100/120 nmi at 24/36/48/60/72 h. Advisories at 72, 60, 48, 36, 24 h; evaluation at 72, 48, 24 h.
- `augment.py`: synthetic methods (see table below).
- `models.py`: ridge (expectile IRLS), xgb (custom asymmetric objective), gru (small causal GRU). All use Cole's loss  α^{1[ŷ<y]}(ŷ−y)², α=2.
- `evaluate.py`: metrics + leakage checks.
- `montecarlo.py`: one task = one seed. Regenerates the world, bootstraps storms with replacement, runs grouped 5-fold CV by original storm id, builds synthetic data from the training fold only, trains, scores pooled out-of-fold predictions.

## Experiments (`exp` column)
| exp | n_storms | models | ratios swept | extra |
|---|---|---|---|---|
| main | 46 | ridge, xgb | 0.5, 1, 2, 5, 10 | physics misspecification (variant flat/steep) at ratios 1, 5 |
| main_gru | 46 | gru | 1, 5 | |
| scarce30 | 30 | ridge, xgb | 1, 5 | |
| scarce15 | 15 | ridge, xgb | 1, 5 | |
Target 200 seeds each (seed 0..199). Files whose exp starts with `smoke_` are test-only: EXCLUDE them from final outputs.

## Conditions (`method`, `variant`, `ratio`)
| method | label | what it is | training mode |
|---|---|---|---|
| baseline | M1 | real data only (`variant='-'`, `ratio=0`) | — |
| baseline_long | M1-control | real only, same compute as pretrain+fine-tune (control for M3/M4) | — |
| perturb | M2 | jitter the real forecast tracks/intensities, keep real labels | augment |
| redraw | M2b | new forecast drawn around the true/best track, keep real labels | augment |
| physics | M3 | synthetic storms, HAZUS-style fragility labels (`variant` base / flat = slope −30% / steep = slope +30%) | pretrain → fine-tune |
| recycled | M4 | SAME synthetic storms as M3, labelled by XGBoost fit to the real training rows | pretrain → fine-tune |
| copula | M5 | Gaussian copula on real training rows | augment |
| smote | M6 | SMOTE on severe (y ≥ 0.5) training rows | augment |
"Adds information" group = perturb, redraw, physics. "Recycles" group = recycled, copula. (smote = tail-targeting extra.)
`ratio` = synthetic units / real training units in the fold.

## Result files (`results/raw/`, one set per seed: `<exp>_s<seed:04d>_<kind>.parquet`)
A seed is complete only when its `_metrics.parquet` exists (written last, atomically).

**`_metrics`**: one row per condition × model × lead. Keys: `exp, seed, n_storms, method, variant, ratio, model, lead`.
Metrics: `mae, rmse, mae_truth` (vs the noise-free truth E[y|hazard]), `rho_pooled, rho_storm` (mean within-storm Spearman),
`rec50, prec50` (severe = y ≥ 0.5), `rec_top10, prec_top10` (top decile), `ece`, `asym` (the asymmetric loss), `mean_pred, mean_y`.
Extra: `n_real_units, n_unique_storms, n_syn_per_fold, syn_to_real`.
Lower is better: mae, rmse, mae_truth, ece, asym. Higher is better: rho_*, rec_*, prec_*.

**`_storms`**: one row per condition × model × lead × storm instance. Keys as above plus `storm` (bootstrap instance index,
identical across conditions within a seed, so rows pair by seed+storm), `orig_storm`, and `asym, mae, n, rho`.

**`_reliability`**: keys + `b` (bin 0..9 of ŷ, width 0.1), `n, y_mean, p_mean`. Aggregate across seeds with n-weighted means.

**`_fidelity`** (only for exp main/scarce*, from fold 0, synthetic subset the size of the real training set, i.e. ratio-1 data):
`exp, seed, method` (incl. `physics_flat`, `physics_steep`), `ks_mean, ks_max, ks_y, corr_dist, prop_auc` (logistic propensity
discriminator, primary), `disc_auc_grouped_xgb` (secondary, storm-grouped XGBoost; can go < 0.5 by overfitting real-storm fingerprints), `disc_auc_n_splits`.

**`_checks`**: per fold `fold, n_train, n_test, train_storms, test_storms, overlap` (overlap must be 0), `exp, seed`.

Test data: the first `main_s*` seeds land in `results/raw/` a few minutes after Chat A starts the run. Code against whatever exists and make the code robust to missing seeds/experiments.

## UPDATE from Chat A (16:31): discriminator AUC is confounded by storm clustering
Smoke results: prop_auc ≈ 0.99–1.0 for perturb, redraw, physics and recycled, 0.85 for copula. The grouped XGBoost AUC is 0.24–0.59 (below 0.5 = overfit inversion).
`redraw` is drawn from EXACTLY the true forecast-error process, yet prop_auc ≈ 1.0. Reason: each storm has one error draw, so a fold's
~20 real storms and their synthetic copies form displaced clusters, and a random-split classifier learns cluster identity storm by storm.
=> Treat discriminator AUC as "detects storm identity", NOT fidelity. Use ks_mean / corr_dist as the main fidelity measures and report
the AUC result as a finding. (Chat B: still compute fidelity-vs-gain for all measures, but flag AUC. Chat D: add to DECISIONS + Limitations.)
