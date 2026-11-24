# Chat D: DECISIONS.md and the REPORT.md draft

Read `handoff/SHARED.md` first. You own `DECISIONS.md` and `REPORT.md` in the study folder only. Read the code
(`generate.py`, `augment.py`, `models.py`, `evaluate.py`, `montecarlo.py`) for exact formulas and constants. Don't edit the code.

## 1. `DECISIONS.md`: every assumption and shortcut. Include at least these (verify each against the code):
- **Data mode.** Real data was available in the repo (`data/processed/inputs/inputs_pairs.parquet`: 46 storms, 10,567 county-storm
  pairs, label `peak_frac_clipped`; `forecast_leads.parquet`, `inputs_forecast.parquet`, `nhc_forecast_errors.parquet`). Write
  their schema (key columns, units). The study uses a **simulated true world calibrated to the real data**, because the brief needs a
  known truth and 200 regenerated worlds. Calibration: exposure resampled from the 1,677 real counties (`data/exposure_pool.parquet`:
  pop density, tree canopy %, SAIDI; hardening proxy = −log SAIDI); landfall intensities resampled from the 46 real storms; label
  constants tuned so the simulated marginals match the real ones (mean 0.117 vs 0.118, P(y>0.2) 0.170 vs 0.165, P(y≥0.5) 0.067 vs 0.072, q95 0.61 vs 0.66).
  No real-data arm was run (time). That is a limitation.
- Track error follows the brief (40/80/120 nmi at 24/48/72 h; 60/100 at 36/60). The real NHC errors in our storms are smaller
  (34/48/63/99 nmi at 24/36/48/72 h, from `nhc_forecast_errors.parquet`), so the simulated world is about 20% more pessimistic. The intensity-error σ
  (10.5–14 kt) comes from Mark's maximum-likelihood fit on `origin/mark-milestone2` (`m2/out/error_model_track.csv`). AR(1) error correlation across advisories, r = 0.7.
- The simulator's own schema: unit = county-storm; X (5 advisories × 6 features: d_fc, |d_fc|, a_fc, V_near_fc, W_fc, R34_fc), Z (3 exposure z-scores), y, ey (noise-free truth), W_true.
- Unobserved storm effect u_s ~ LogNormal(0, 1.02), shared by a storm's counties. This is why storms, not counties, are the independent unit.
- Each seed regenerates the world AND bootstraps storms with replacement (as the brief asked). About 63% of storms are unique (~29 of 46), so the effective sample is smaller than 46.
- Grouped 5-fold CV by original storm id instead of LOSO (compute). All bootstrap copies of a storm stay in one fold.
- One model is pooled across leads (lead as a feature) for ridge/xgb; the GRU is causal, so the output at advisory k sees advisories ≤ k only.
- Synthetic data is built per fold from training storms only. Sizes are nested prefixes across ratios. ratio = synthetic units / real training units.
- M2 perturb jitters the real forecast (training forecast-error variance doubles). M2b redraw is an added variant: a new forecast centred on the true/best track. Real analogue: HURDAT2 best track, available for past storms.
- M3: fragility P = Φ((ln W − ln θ_c)/β), θ = 65 kt, β = 0.45, exposure adjustment about 1/3 of the truth's. Labels come from the synthetic storm's TRUE wind; features come from simulated forecasts. Synthetic storms use a cruder parametric climatology with no storm effect. The fragility was set as an "engineering prior", not fit to y. Misspecification: slope ×0.7 / ×1.3 (β/0.7, β/1.3) at ratios 1, 5.
- M4 uses the SAME synthetic storms as M3, labelled by XGBoost fit on the fold's real rows + resampled residuals. It is pretrain→fine-tune, like M3, so M3 vs M4 differ only in the label source.
- M5: self-implemented Gaussian copula (empirical marginals, normal-scores correlation) over the 34-dim flattened unit. SDV/CTGAN were not installed (no new packages in the shared venv, time).
- M6 SMOTE: severe y ≥ 0.5, k = 5, labels interpolated; ratio is relative to ALL real training units (so it oversamples the tail heavily).
- Models: ridge = expectile IRLS, λ = 1, wind/distance basis; its pretraining = shrink toward the pretrained coefficients with λ = 0.1·n. xgb: 200 rounds, depth 4, lr 0.08, max_bin 64; pretrain 200 on synthetic + 100 on real. gru: hidden 24, 400 steps, batch 256, lr 3e-3; fine-tune 250 steps, lr 1e-3. Equal steps regardless of data size. α = 2 everywhere. `baseline_long` is the compute-matched control.
- Metrics: severe = y ≥ 0.5 and top decile; ECE with 10 equal-width bins; mae_truth vs E[y | true hazard, exposure, storm effect].
- Fidelity: KS per feature, correlation-matrix distance, propensity AUC (logistic on quadratic features, random split) as primary. The first XGBoost discriminator with a random split gave AUC = 1.0 because storm-constant R34 acts as a fingerprint. The storm-grouped XGBoost AUC is kept as secondary; it can fall below 0.5.
- GRU runs only at ratios 1 and 5, and the scarcity tests only at ratios 1 and 5 with ridge+xgb (compute). Seeds: 200 target. If Chat A logs cuts, they go here.
- macOS: xgboost must run before torch is imported (OpenMP clash), hence the phase ordering in montecarlo.py.
- Location: everything under `Cole_Milestone_2/synthetic_study/` (Cole's rule: M2 work stays inside Cole_Milestone_2).
- Work was split across 4 chats (A core/run, B stats, C figures, D docs).
Leave a section `## Run log and cuts (Chat A fills in)` at the end.

## 2. `REPORT.md` draft
Structure:
1. `## Executive summary`: 5 bullets as placeholders: `<!-- A: fill from results -->`.
2. `## Question and setup`: the question in plain words, why it matters (46 storms, track error).
3. `## Methods`, with LaTeX formulas (`$...$` / `$$...$$`): simulator (wind decay, Rankine profile, true outage process,
   storm effect), forecast-error model, each synthetic method M1–M6 (+ M2b, M1′), fragility curve, Gaussian copula, SMOTE
   interpolation, the asymmetric loss and its expectile interpretation (τ = α/(1+α)), the three models, CV design, every metric
   (MAE, RMSE, Spearman, recall/precision, ECE), and every test: paired t, Wilcoxon, storm-level hierarchical bootstrap,
   Diebold–Mariano, Friedman + Nemenyi CD, Holm–Bonferroni, Cohen's d_z, Cliff's δ, KS, propensity AUC. Check Chat B's
   `stats.py` docstring once it exists so the formulas match.
4. `## Results`: subsections with placeholders for tables (`<!-- table: results/tables/table_main_xgb_48.md -->`) and
   figure links `![...](figures/fig1_metric_vs_ratio.png)` for fig1–fig7 (names in `handoff/CHAT_C_figures.md`).
   Subsections: ratio sweep; MC distributions; adds-info vs recycles (the key question); statistical tests and where they
   disagree (explain heavy tails → t vs Wilcoxon, clustering → DM/bootstrap wider); calibration; scarcity; physics misspecification; fidelity vs gain; leakage/sanity checks.
5. `## Limitations`: honest. The simulator is ours, so physics pretraining helps exactly as much as our physics resembles our truth, and
   real-world gains could be smaller. No real-data arm. 5-fold not LOSO. Fixed hyperparameters. GRU at 2 ratios. Bootstrap
   duplicates. Copula, not CTGAN. Track error is pessimistic vs real NHC. Single coastline geometry. Fidelity measured on fold 0 only.
6. `## What I'd tell the team`: 3–5 concrete recommendations for **Cole's GRU** (`Cole_Milestone_2/writeup.tex`, `results.csv`:
   last-advisory GRU ≈ XGBoost, α = 2, early best epochs), **Anthony's transformer + XGBoost blend** (read
   `git show origin/anthony_cnn:cnn/REPORT.md` and `cnn/*.py`: honest forecast-only setup, storm-map CNN didn't beat XGBoost)
   and **Mark's scenario simulation** (`git show origin/mark-milestone2:m2/simulate.py`, `m2/out/metrics.csv`, `paper/m2_mark.tex`:
   NHC error model, 50 scenarios, sim vs nosim). Draft them conditionally ("if M2b/M3 gains hold → …") and mark each with
   `<!-- A: confirm with numbers -->`. Note: Cole's prompt says "Anthony's transformer + XGBoost blend". If the branch shows a CNN, not a transformer, say so plainly.

Write for Cole and the STAT 4243 team: plain language, define terms, no hype. When done, write `handoff/DONE_D.md`.
