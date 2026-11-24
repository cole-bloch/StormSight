# DONE: Chat B (stats)

Written 2026-11-17 ~16:40. Owns `stats.py` and `results/stats/` only. Nothing else was touched.

## Run
```
.venv/bin/python Cole_Milestone_2/synthetic_study/stats.py            # reads results/raw, writes results/stats
  --raw DIR --out DIR      # override the folders
  --boot 2000              # storm-bootstrap reps (default 2000)
  --include-smoke          # TEST ONLY: keeps smoke_* files and strips the prefix
```
- Runtime: about 40 s on a 200-seed fake dataset with every exp (main 200, main_gru 100, scarce15 200, scarce30 200), and 9 s on the 5 real seeds.
  It is single-threaded, with no torch or xgboost import. Re-run it any time; it is safe while the MC is running.
- Only completed seeds are used (those with a `_metrics.parquet`). Exps starting with `smoke_` are skipped. A missing exp, seed, storms file or fidelity
  file shrinks the affected table; nothing crashes. With zero real seeds it prints "nothing to do" and exits 0.
- Tested on: 200 fake seeds with planted effects (all recovered, e.g. physics −0.0039 vs −0.004 planted), the real smoke files, a
  3-seed subset with a deleted `_storms` file, and the 5 real `main` seeds.
- Every formula is in the `STATS_NOTES` docstring at the top of `stats.py`. Chat D has already aligned REPORT.md to it.

## Conventions used in every file
- `cond` = `method`, or `method_variant` for `physics_flat` / `physics_steep`. `label` = M1, M1-control, M2, M2b, M3, M4, M5 or M6.
- `reference` = `baseline`, or `baseline_long` (only for physics and recycled, including the flat/steep variants).
  **For ridge, baseline_long equals baseline exactly**, so those rows have diff 0 and NaN tests. That is expected.
- Diffs are `cond − reference`. **Gains** (info_vs_recycle, scarcity, fidelity) are oriented so that **> 0 means synthetic data helped**.
- `pi_lo/pi_hi` = 2.5/97.5 % percentiles of the per-seed values, i.e. the spread of the effect. `ci_lo/ci_hi` = t-based 95 % CI of the mean.
  Use the CI when claiming an effect is real, and the PI when describing how variable it is across worlds.
- `pct_improved` is sign-aware. `cliff_delta` is the **unpaired** Cliff's δ, oriented so that > 0 means the condition is better. `sign_delta` is the paired version.
- Holm: `t_p_holm` and `w_p_holm`. Family = all conditions × models × leads within (exp, metric, reference) for paired tests,
  within (exp, metric, comparison) for info_vs_recycle (across models × leads × ratios), and within metric for misspec.

## Files (results/stats/)
| file | one row per | key columns |
|---|---|---|
| summary.csv | exp × model × lead × method × variant × ratio | `n_seeds`, `<metric>_{mean,sd,q025,q975}`, `syn_to_real_mean`, `n_syn_per_fold_mean` |
| paired_vs_baseline.csv | exp × reference × metric × model × lead × cond × ratio | `mean, sd, median, pi_lo, pi_hi, ci_lo, ci_hi, pct_improved, t_stat, t_p, w_stat, w_p, dz, skew, exkurt, cliff_delta, sign_delta, cond_mean, ref_mean, t_p_holm, w_p_holm` |
| storm_bootstrap.csv | exp × reference × model × lead × cond × ratio (asym) | `mean_diff` (county-weighted), `boot_lo, boot_hi, boot_p, excludes_zero, n_reps` |
| diebold_mariano.csv | same keys | (a) per seed: `dm_seed_mean, dm_seed_median, share_sig_better, share_sig_worse`; (b) pooled: `pooled_mean_diff, pooled_cluster_se, pooled_dm, pooled_p, pooled_df`; `lag=0` |
| friedman_ranks.csv | exp × model × lead × ratio(1, 5) × metric(asym, rho_storm) × cond | `avg_rank` (1 = best), `N, k, chi2, p, iman_F, iman_p, CD, q_alpha` |
| friedman_nemenyi.csv | same group × pair | `cond_a, cond_b, rank_a, rank_b, rank_diff, nemenyi_p, sig_CD` + group columns |
| test_disagreement.csv | disagreeing comparison | `kind` (t_vs_wilcoxon / t_vs_storm_bootstrap / t_vs_dm_pooled), `t_p, other_p, t_sig, other_sig, skew, exkurt, pct_improved, reason`. Only comparisons with ≥ 10 seeds (it is empty right now). |
| info_vs_recycle.csv | exp × metric(asym, rho_storm, mae_truth) × model × lead × ratio × comparison | `contrast` (group/best/pair), `comparison`, `info_method, recycle_method, info_gain_mean, recycle_gain_mean, cleanest` (= physics − recycled) + one-sample stats + Holm |
| scarcity.csv | metric × model × lead × ratio × method × n_storms | `gain_mean, gain_sd, ci_lo, ci_hi, pct_improved, t_p, w_p`; repeated per group: `diff_15v46, welch_t/p_15v46, mw_p_15v46` (and 30v46) |
| misspec.csv | metric × model × lead × ratio × comparison | `physics_{flat,steep,base} − {baseline, physics_base}`, paired stats + Holm |
| fidelity_vs_gain.csv | exp (+ 'all') × model × leads('48', 'all') × gain_metric × fidelity × level('rows', 'method_means') | `n, spearman, spearman_p, pearson, pearson_p` |
| fidelity_gain_rows.csv | exp × seed × model × leads × metric × fid_method | merged fidelity + ratio-1 gain (for Chat C's scatter plots) |
| leakage.csv | `table='overlap'` per exp; `table='baseline_sanity'` per exp × model × lead × baseline/baseline_long | `max_overlap, ok, seeds_checked`, fold sizes; baseline metric means |

Choices I made without asking (noted for Chat D):
- Friedman uses **variant `base` only** (k = 8: baseline, baseline_long and 6 methods). Flat/steep live in misspec.csv.
- The `best` contrast picks each group's best method by mean gain over the same seeds, so it is optimistic for both groups. The `group` and `pair` contrasts are the honest ones.
- The storm bootstrap is weighted by county count, so the point estimate matches the pooled asym metric. DM is unweighted per storm (the standard per-forecast loss differential).
- t vs bootstrap/DM disagreements compare against the **unadjusted** t p, because neither of the other two is Holm-adjusted.

## What the data say so far: ONLY 5 real `main` seeds (main_s0000–0004, ridge + xgb). Treat as provisional.
1. **SMOTE hurts badly.** Mean asym diff vs baseline is +0.134 for ridge (baseline is about 0.067, so the loss roughly triples) and +0.042 for xgb.
   It is worse in 100 % of seed × lead × ratio comparisons and ranks last (8 of 8) in every Friedman block.
2. **Ridge: adding information beats recycling, but the effect is tiny.** The group contrast (info − recycle, asym gain) at ratio 5, lead 48 is
   +0.0008 (95 % CI 0.0005 to 0.0012; 5/5 seeds; raw t p = .003). The cleanest pair, physics − recycled, is +0.0003 (p = .05).
3. **XGBoost: no detectable difference yet.** The info − recycle contrast is about 0 with a CI of about ±0.003–0.004. Copula has the largest mean
   asym gain for xgb (−0.0038), so the hypothesis is not confirmed for the tree model on 5 seeds.
4. **Redraw (M2b) has the best average Friedman rank** (about 3.0 at ratio 1, 2.9 at ratio 5, out of 8). baseline_long is *worse* than baseline for xgb
   (+0.0015 asym; better in only 7 % of comparisons), so longer real-only training does not explain any M3/M4 gain.
5. **Leakage**: max train/test storm overlap is 0 across 5 seeds × 5 folds.

Chat A: re-run `stats.py` once the MC finishes (or at any checkpoint) and overwrite these numbers. With about 200 seeds, look first at
`info_vs_recycle.csv` (`comparison` in {'group: info - recycle', 'pair: physics - recycled'}, metric asym, Holm p) and `scarcity.csv`.
