# Milestone 3: joint method (Cole's XGBoost + Mark's simulation)

## How to rerun

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python M3/regen_sim.py    # about 2 min, CPU; writes M3/cache/ (git-ignored)
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python M3/run_m3.py       # seconds; writes M3/results/ and M3/figures/
```

Nothing outside `M3/` is written. `regen_sim.py` runs Mark's `m2/simulate.py` (50 scenarios) and `m2/run.py` unchanged
and only redirects their output. Cole's predictions come from `Cole_Milestone_2/test_predictions.parquet`
(**not on any Git branch**, so a teammate needs that file to rerun `run_m3.py`). Quantile and team XGBoost come from
`m2/out/baselines.parquet`.

## Files

| File | What it is |
|---|---|
| `results/m3_metrics.csv` | method x lead x metric, with 95% CIs |
| `results/m3_table.tex` | booktabs table for Overleaf |
| `results/m3_paired_diffs.csv` | joint minus each other method, paired storm bootstrap |
| `results/m3_state_totals.csv` | every storm-state total with its 80% interval |
| `results/joint_shift_diagnostics.csv` | size of the logit shifts, near-zero medians, mean forecasts |
| `results/check_sim_vs_m2.csv` | regenerated simulation against `m2/out/metrics.csv` |
| `figures/coverage_vs_auc.png`, `figures/hurricane_ian_example.png` | the two figures (also as PDF) |
| `m3_report.tex` | report draft |

## Seeds

Scenarios: 0. Fragility ensemble: 0-4. Outcome sampling: 0. Storm bootstrap: 0 + lead, 1,000 resamples, the same resamples
for every method. Cole's XGBoost: `random_state=0` (existing predictions, not retrained).

## Join

One-to-one on storm, county FIPS and lead: 1,819 / 2,076 / 2,276 / 2,295 pairs at 72 / 48 / 24 / 12 h for every model, no
unmatched rows, identical labels. The script stops if any of this fails.

## Choices and deviations from the plan

1. **200 samples per county, not 50.** Mark's model makes 50 scenarios x 4 draws; all 200 are used, as in his M2.
2. **Added method (d'), expectile-matched joint.** Added *after* seeing that the planned method (d) fails on state totals
   (coverage 0.34-0.39, medians about 2.4x too high). Cole's alpha = 2 loss estimates the 2/3-expectile, so (d') matches
   that instead of the median. Nothing is tuned on test storms, but it is post hoc. (d) is reported exactly as planned.
3. **Added reference row:** the team's plain XGBoost from Mark's M2. It has a higher AUC than Cole's at every lead.
4. **AUC, ranking and tiers of (d) and (d') equal Cole's XGBoost by construction.** They are inherited, not new results.
5. **MAE is pooled over pairs**, as in Cole's M2, so it equals CRPS for (a). Mark's per-storm version is in
   `mae_per_storm`.
6. **CRPS uses the M2 estimators:** draws for (c), (d), (d'); 19 quantiles for (b); absolute error for (a) and the reference
   point forecast; the empirical training distribution for (e). Column `crps_q19` scores (b), (c), (d), (d') with the *same*
   19 quantiles. On that scale quantile XGBoost beats the simulation at every lead.
7. **Warning level** is median >= 0.50 for (b), (c); Cole's forecast >= 0.50 for (a), (d), (d'). `watch_catch` uses >= 0.20.
8. **(e)** uses all 8,121 training pairs from the 34 storms through 2021.
9. **State totals** are per storm and state (41 / 46 / 51 / 52 cells). Mark's M2 figure of 79% is per storm, so the numbers
   are not comparable.
10. **The regenerated simulation is close to, not identical to, the M2 files:** up to 0.006 in coverage, 0.003 in AUC and
    0.0004 in CRPS. The cause was not traced; different library versions are the likely reason.
11. **Training data differ:** Cole's XGBoost trains through 2020 (2021 is for early stopping); the others train through 2021.
12. **Near-zero medians:** only 2-4 counties per lead have a simulated median <= 0.001, so this did not drive the results.
    The larger issue is that (d) shifts 90-100% of counties upward.
