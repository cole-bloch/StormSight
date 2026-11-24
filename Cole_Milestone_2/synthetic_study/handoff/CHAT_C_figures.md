# Chat C: figures and tables (`report.py`)

Read `handoff/SHARED.md` first. You own `report.py`, `figures/` and `results/tables/` only.

Build `report.py` (run: `.venv/bin/python Cole_Milestone_2/synthetic_study/report.py`). It reads `results/raw/` (non-smoke)
and, where noted, Chat B's `results/stats/*.csv`. If a stats file doesn't exist yet, compute what you need directly from
raw or skip that figure with a printed warning; never crash. Matplotlib only. Save each figure as PNG (dpi 160) and PDF in
`figures/`. Use clean, consistent styling: one fixed colour per method in every figure, colour-blind-safe palette,
and baseline always drawn grey/black. Method display names: M1 baseline, M1′ baseline (compute-matched), M2 perturb, M2b redraw,
M3 physics, M4 recycled, M5 copula, M6 SMOTE. "Adds info" methods solid lines, "recycles" methods dashed.

## Figures (file names are fixed; Chat D's REPORT.md links them)
1. `fig1_metric_vs_ratio.png`: metric vs synthetic ratio (log x: 0.5,1,2,5,10) per method, exp=main. Grid: rows = metric
   (asym loss, rho_storm, mae_truth), columns = model (ridge, xgb) at lead 48, mean ± 95% MC interval band, baseline as
   horizontal line + band. Add the GRU (main_gru, ratios 1 and 5) as markers or an extra column. Also `fig1b_metric_vs_ratio_by_lead.png`: asym gain vs ratio, one panel per lead × model.
2. `fig2_mc_distributions.png`: violin (or box) plots of per-seed Δasym = cond − baseline at ratio 5 (and a second row at ratio 1),
   per method, panels per model (ridge, xgb, gru) at lead 48. Zero line.
3. `fig3_cd_diagram.png`: critical-difference diagram (Demšar style) from `results/stats/friedman_ranks.csv` /
   `friedman_nemenyi.csv`: axis of average ranks, a CD bar, and thick bars joining groups not significantly different.
   One panel per model at lead 48, ratio 5, metric asym. If the stats files are missing, compute ranks + CD yourself
   (CD = q_α·sqrt(k(k+1)/(6N)), q_α = studentized_range.ppf(0.95,k,inf)/√2).
4. `fig4_calibration.png`: reliability curves (n-weighted mean y per bin vs mean ŷ per bin, aggregated over seeds) for
   baseline vs each method at ratio 5, per model, lead 48. Diagonal reference. Annotate the mean ECE in the legend. Inset or
   second row: histogram of ŷ.
5. `fig5_gain_vs_storms.png`: gain (baseline − cond asym; and Δrho_storm) vs number of real storms (15, 30, 46) at ratios 1 and 5,
   per method, mean ± 95% interval, panels per model. 46 comes from exp=main.
6. `fig6_fidelity_vs_gain.png`: scatter of fidelity (prop_auc, ks_mean, corr_dist: three panels) vs ratio-1 gain in asym
   (xgb, lead 48), one point per method mean with seed-level clouds faint behind it, and Spearman ρ in each panel title.
7. `fig7_misspec.png`: physics base vs flat (−30% slope) vs steep (+30%) at ratios 1 and 5, gain vs baseline, per model.

## Tables (markdown, in `results/tables/`, ready to paste into REPORT.md)
- `table_main_<model>_<lead>.md`: for exp=main, each method × ratio: mean (sd) [95% interval] of asym, mae_truth, rho_storm,
  rec_top10, ece, plus syn_to_real and n_syn_per_fold. Bold the best per column.
- `table_gru.md` (main_gru), `table_scarcity.md`, `table_synthetic_sizes.md` (per method × ratio: mean synthetic units per fold and synthetic-to-real ratio).
- `table_tests.md`: compact version of Chat B's `paired_vs_baseline.csv` + `info_vs_recycle.csv` for xgb and ridge at lead 48 (if they exist).

Test on whatever seeds exist (the first main seeds appear a few minutes after the run starts). Make the script re-runnable in
< 2 min. When done, write `handoff/DONE_C.md` listing every figure/table, what it shows, and any caveats.
