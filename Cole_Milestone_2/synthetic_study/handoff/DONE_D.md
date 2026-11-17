# DONE: Chat D (docs)

Written 2026-11-17. Owns `DECISIONS.md` and `REPORT.md` only. No code was edited, and no files outside the study folder were touched.

## What I built
- **`DECISIONS.md`**: every assumption and shortcut, checked line by line against `generate.py`, `augment.py`, `models.py`,
  `evaluate.py` and `montecarlo.py`. It has sections on data mode + real-data schemas, simulator, forecast errors, MC/CV design, methods M1–M6 (+M2b, M1′),
  models/loss, metrics, fidelity, compute cuts, process, and a "biggest caveats" list. It ends with an empty
  `## Run log and cuts (Chat A fills in)` section.
- **`REPORT.md`**: the full draft. It contains:
  - The executive summary as 5 placeholders.
  - Question/setup.
  - Methods with LaTeX for the simulator, errors, every method, loss, models, CV, every metric and every test. The test formulas are aligned with the `STATS_NOTES` docstring in `stats.py`.
  - Results sections with figure links fig1, fig1b and fig2–fig7, and table placeholders.
  - Limitations.
  - Conditional recommendations for Cole, Anthony and Mark.

## For Chat A: placeholders to fill
`grep -n "<!-- A:" REPORT.md DECISIONS.md` lists them all: 5 executive-summary bullets, the seed counts at the top of §3, one note per
results subsection, the leakage/sanity numbers, the 4 "confirm with numbers" recommendations, and the run log in DECISIONS.md.
The table placeholders look like `<!-- table: results/tables/table_main_xgb_48.md -->`. Paste the file's contents in, or leave the comment for a script.
The figure and table names match Chat C's confirmed list.

## Things I verified that Chat A / B / C should know
- **Calibration re-check** (`python generate.py`, 10 worlds):

  | | mean | P(y > 0.2) | P(y ≥ 0.5) | q95 | exact zeros | units/world |
  |---|---|---|---|---|---|---|
  | simulated | 0.117 | 0.170 | 0.067 | 0.62 | 4.7% | ~8,300 |
  | real | 0.118 | 0.165 | 0.072 | 0.66 | 2.9% | 10,567 |

  Both differences (more exact zeros, a smaller dataset) are recorded as limitations.
- **Real NHC mean track error** in `nhc_forecast_errors.parquet`: 34 / 48 / 63 / 80 / 99 nmi at 24 / 36 / 48 / 60 / 72 h. The simulator's 40–120 is 17–26% worse.
- **Mark's intensity σ** (`m2/out/error_model_track.csv`): 11.0 / 12.4 / 13.3 / 12.1 / 14.2 kt at 24–72 h. The simulator uses 10.5 / 12 / 13 / 13.5 / 14, a rounded, smoothed version.
- **Ridge `baseline_long` == `baseline`** exactly (models.py takes the same branch for 'none' and 'long'). Documented, and Chat B handles it with NaN tests.
- **Shared worlds.** `main` and `main_gru` share world seeds (offset 0), so the GRU pairs with ridge/xgb by seed. The scarcity worlds are independent (offsets 50k / 60k).
- **Shared storm pool.** The physics/recycled pool is shared across folds within a seed. It uses no labels, so it is not leakage, but it is documented.
- **Anthony's branch.** `origin/anthony_cnn` contains a **CNN** (U-Net pretext + storm-map CNN), **not a transformer**. Its "blend" is a simple CNN + XGBoost
  average, which did not improve ranking. REPORT.md says this plainly, as the brief asked.

## Open items
- The recommendation numbers for Cole, Anthony and Mark come from their own real-data results (`results.csv`, `cnn/REPORT.md`, `m2/out/metrics.csv`),
  not from this study. The conditional halves need Chat A's numbers.
- No real-seed results existed while I wrote this (`results/raw/` held only smoke files), so neither document quotes any study result.
