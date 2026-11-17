# Chat B: statistical tests (`stats.py`)

Read `handoff/SHARED.md` first. You own `stats.py` and `results/stats/` only.

Build `stats.py` (run: `.venv/bin/python Cole_Milestone_2/synthetic_study/stats.py`). It reads every non-smoke file in
`results/raw/` and writes CSVs to `results/stats/`. Pure numpy/scipy/pandas, vectorised, < 3 min runtime on 200 seeds.
Test it on whatever seeds exist now. It must not crash when an experiment or seed is missing.

## Outputs
1. `summary.csv`: per exp × model × lead × method × variant × ratio, the mean, sd, 2.5% and 97.5% percentiles over seeds
   for every metric, plus n_seeds and mean `syn_to_real` / `n_syn_per_fold`.
2. `paired_vs_baseline.csv`: each condition vs `baseline` (same exp, seed, model, lead), for metrics
   `asym, mae, rmse, mae_truth, rho_storm, rec_top10, rec50, ece`. Diffs d_s = metric(cond) − metric(baseline). Columns:
   mean diff, sd, 95% percentile interval, % seeds improved (sign-aware), paired t (stat, p), Wilcoxon signed-rank (stat, p),
   Cohen's d_z = mean/sd, Cliff's delta (of cond vs baseline values, paired sign version is fine; state which), skewness and
   excess kurtosis of d, and Holm-adjusted p for t and for Wilcoxon. Holm family = all conditions × models × leads within
   one exp and one metric, per test. Also compare `physics`/`recycled` against `baseline_long` (compute-matched control) in the same file, with column `reference`.
3. `storm_bootstrap.csv`: storm-level hierarchical bootstrap CI for the asym-loss difference (cond − baseline) using `_storms`:
   resample seeds with replacement, then storm instances within each seed. 2,000 reps, vectorised. Rows pair on (seed, storm).
4. `diebold_mariano.csv`: DM test on per-storm asym-loss differences. (a) Per seed: DM stat = mean(d)/sqrt(var(d)/n) over the
   storm instances. Report the share of seeds rejecting at 5% in each direction. (b) Pooled across seeds, with seed-clustered SE.
   Storms are cross-sectional, so use lag 0 (say so in a comment).
5. `friedman_nemenyi.csv` + `friedman_ranks.csv`: Friedman test across all conditions at a fixed ratio (do ratio 1 and ratio 5,
   both including baseline and baseline_long), blocks = seeds, per exp × model × lead, metric asym (also rho_storm).
   Average ranks, Friedman χ² and p, Nemenyi critical difference CD = q_α·sqrt(k(k+1)/(6N)) with
   q_α = scipy.stats.studentized_range.ppf(0.95, k, inf)/sqrt(2), and pairwise Nemenyi p-values. Chat C draws the CD diagram from these files.
6. `test_disagreement.csv`: every comparison where t-test and Wilcoxon disagree on significance (Holm, 5%), with skew,
   kurtosis, the share of improved seeds, and a short `reason` string (e.g. "heavy right tail: mean driven by a few seeds").
   Also add the cases where the storm bootstrap or DM disagrees with the t-test.
7. `info_vs_recycle.csv`: THE KEY QUESTION. Per exp × model × lead × ratio: per seed, gain_g = baseline_asym − cond_asym.
   Contrast C_s = mean gain over {perturb, redraw, physics} − mean gain over {recycled, copula}. Also the best-of-each-group
   version and each pairwise pair (physics vs recycled is the cleanest, because they share the same synthetic storms).
   Report the mean, 95% interval, t, Wilcoxon, d_z, Holm p. Do the same for rho_storm and mae_truth.
8. `scarcity.csv`: gain vs n_storms (15 from scarce15, 30 from scarce30, 46 from main) at ratios 1 and 5, per method × model × lead,
   with mean gain, CI and p. Also a test of whether the gain is larger at 15 than at 46: Welch t and Mann-Whitney, since the seeds are independent across exps.
9. `misspec.csv`: physics flat/steep vs physics base vs baseline (main, ratios 1 and 5).
10. `fidelity_vs_gain.csv`: merge `_fidelity` (per seed × method) with that seed's ratio-1 gain (asym and rho_storm, xgb and ridge,
    lead 48 and all leads). Spearman + Pearson of each fidelity measure vs gain, (i) across all method×seed rows, (ii) across
    the 8 method means. Note in a comment that fidelity is measured on ratio-1-sized data from fold 0.
11. `leakage.csv`: from `_checks`, max overlap (must be 0), seeds checked, and a sanity table of baseline metrics per model × lead.

Write a `STATS_NOTES` docstring at the top of stats.py listing every test and its formula, for Chat D to cite.
When done, write `handoff/DONE_B.md` with the file list, column meanings, and the 3–5 most important numbers you saw on the
data available at the time (say how many seeds that was).
