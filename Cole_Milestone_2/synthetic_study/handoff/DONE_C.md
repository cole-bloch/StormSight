# DONE C: figures and tables (`report.py`)

## Run
```
.venv/bin/python Cole_Milestone_2/synthetic_study/report.py        # ~10–20 s; single process, light CPU
```
**Order for the final build: `stats.py` first, then `report.py`.** report.py reads Chat B's
`results/stats/{friedman_ranks, paired_vs_baseline, info_vs_recycle}.csv`. If one of these files is missing,
its columns aren't recognised, or it is **stale** (its seed count is below the number of complete seeds in raw),
report.py prints an `[info]` line and computes the same quantity from raw. Every figure and table runs in its own
try/except, so a failure prints `[WARN] ...` and the rest still build. Inputs: only complete, non-smoke seeds
(a `_metrics.parquet` must exist; `smoke_*` and `.tmp` files are ignored).
Testing overrides: `REPORT_RAW`, `REPORT_STATS`, `REPORT_FIG`, `REPORT_TAB`.

Tested on: (a) a mock raw folder with the exact montecarlo.py schema (all 4 exps, smoke files, one incomplete seed)
with and without Chat B's stats run on it; (b) the first 8 real `main` seeds.

## Figures (`figures/`, each as .png at dpi 160 and .pdf)
| File | What it shows |
|---|---|
| `fig1_metric_vs_ratio` | asym, rho_storm and mae_truth vs ratio (log x), columns ridge / xgb (main) / gru (main_gru, ratios 1 and 5), lead 48. Baseline = black line + grey band; M1′ = grey dotted line. |
| `fig1b_metric_vs_ratio_by_lead` | **Paired** asym gain % = 100·(M1 − cond)/M1 per seed vs ratio; rows = lead 72/48/24, columns = model. M1′ shown as a dotted line. |
| `fig2_mc_distributions` | Violins of per-seed Δasym = cond − M1 at ratio 5 (row 1) and ratio 1 (row 2), lead 48, per model. Bar = IQR, ○ = median, — = mean; the number above each violin = % of seeds improved. M1′ is included as the compute control. |
| `fig3_cd_diagram` | Demšar CD diagram, ratio 5, asym, lead 48, one panel per model (8 conditions incl. M1, M1′). The panel title shows Friedman χ², p, N, k and the source (Chat B or computed from raw). Thick bars = cliques with rank spread < CD (equivalently, Nemenyi p ≥ 0.05 within the clique). |
| `fig4_calibration` | Reliability curves (n-weighted bin means pooled over seeds) for M1 and each method at ratio 5, lead 48. ECE in the legend = mean over seeds. Bottom row: ŷ distribution (log share). Bins with < 50 pooled units are hidden. |
| `fig5_gain_vs_storms` | Gain vs real storms (15/30/46) at ratios 1 and 5: asym gain % and Δrho_storm, per model, lead 48. Methods are slightly dodged on x. |
| `fig6_fidelity_vs_gain` | xgb, lead 48, main: prop_auc / ks_mean / corr_dist vs ratio-1 asym gain %. Faint points = seed × method, large = method means (incl. physics flat/steep). Titles give Spearman ρ over method means (with and without SMOTE) and over all rows. |
| `fig7_misspec` | Physics base / flat / steep at ratios 1 and 5: asym gain % (top) and Δrho_storm (bottom), per model, lead 48. |

Style: fixed colour per method in every figure (validated colour-blind-safe categorical palette, worst adjacent
CVD ΔE 9.1). Each method also has its own marker. Adds-info = solid lines, recycles = dashed, SMOTE = dash-dot
(it is in neither group), M1 = black, M1′ = grey dotted. Names follow the spec (M1 baseline, M1′, M2 perturb, M2b redraw, …).

## Tables (`results/tables/`, markdown)
- `table_main_<ridge|xgb>_<72|48|24>.md`: each condition × ratio: mean (sd) [2.5%, 97.5%] over seeds of asym, mae_truth, rho_storm, rec_top10, ece, plus syn:real, synthetic units/fold and the number of seeds. Bold = best per column (direction-aware).
- `table_gru.md`: the same for main_gru, leads 48/72/24 (not written yet, because no main_gru seeds exist yet).
- `table_scarcity.md`: asym gain % and Δrho_storm at lead 48, mean [95% CI of the mean] (% seeds improved), columns = 15/30/46 storms. It points to Chat B's `scarcity.csv` for the Welch / Mann-Whitney tests.
- `table_synthetic_sizes.md`: mean synthetic units per fold (achieved syn:real) per method × ratio × exp.
- `table_tests.md`: paired tests vs M1 for asym and rho_storm (xgb, ridge; lead 48; exp main): mean Δ, [2.5, 97.5]% interval, % seeds improved, d_z, Holm p for t and Wilcoxon. Then the adds-info vs recycles contrasts (group, best-of-group, physics − recycled) from `info_vs_recycle.csv`.

## Decisions (made without asking, per the ground rules)
1. **Bands and error bars = 95% CI of the Monte Carlo mean** (t-interval, mean ± t·sd/√n). The spec's "95% MC interval" could also mean the 2.5–97.5 percentile range over seeds. For absolute metrics that range is dominated by world-to-world variation and hides every difference. Per-seed spread is shown in fig2 and in the tables' [2.5, 97.5] columns instead.
2. **Gains in fig1b/5/6/7 are relative (%) and paired by seed**: 100·(M1 − cond)/M1 for asym, so leads, models and storm counts are comparable. Δrho_storm is a plain difference. fig2 and the tables use absolute Δ, as the spec asks.
3. **SMOTE off-scale handling.** On real data, M6 SMOTE is catastrophically worse (asym 2–5× baseline; it would squash every other method into a flat line). When including it would stretch a y-axis by more than 2.5×, that panel zooms to the other methods and prints "↓ M6 SMOTE off-scale: a to b" in the corner. SMOTE is never silently dropped. fig6 keeps SMOTE in view and also reports ρ without it.
4. fig3 uses the ratio-5 base-variant conditions plus M1 and M1′ (k = 8). The physics flat/steep variants are left out (they are sensitivity arms, and fig7 covers them).
5. Calibration bins with < 50 pooled units are hidden (one copula bin with a handful of units jumped to 0.95).

## Things Chat A / D should know
- **Re-run order: stats.py → report.py.** Otherwise figures/tables silently use raw-computed fallbacks (the `[info]` lines say so). With raw fallbacks the numbers still match Chat B's definitions (same Holm family, same contrast), but table_tests.md will then say "computed by report.py".
- Ridge: M1′ ≡ M1 exactly (Chat D's note), so the M1′ violin is a point at 0 and its "% improved" is 0%.
- Early look (8 main seeds; **preliminary, don't quote**): SMOTE hurts badly everywhere. For xgb at lead 48, ratio 5, every other method has a small asym gain (about 2–8%), with copula and perturb/redraw on top and physics/recycled smaller. All models over-predict at high ŷ (reliability points below the diagonal). This is expected from α = 2: the loss targets the τ = 2/3 expectile, not the mean, so DECISIONS/REPORT should say ECE is measured against a target the model is deliberately not aiming at.
- `fig5` and `table_scarcity.md` fill in once scarce15/scarce30 seeds exist. `table_gru.md` and the GRU columns appear once main_gru exists.
