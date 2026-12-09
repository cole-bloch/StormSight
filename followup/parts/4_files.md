
---

## 4. Limits that apply throughout

- **46 storms.** Every range is a bootstrap over storms and is wide. Orderings supported by a range that excludes
  zero are stated as findings; the others are reported as measured.
- **Correlation and regression results are associations.** Tree cover is not assigned at random: forested counties
  differ from open ones in line construction, utility type and location. The storm fixed effects, wind controls and
  spatial models remove the main alternative explanations but not every one.
- **Ablation measures necessity given the other inputs,** and attribution measures reliance of one fitted model. An
  input with a small ablation effect can still be closely related to outages, as terrain is.
- **The terrain analyses use county averages** of 8 map tiles per county, not the land along each power line.
- **Synthetic counties** (extreme or invented counties passed through the model) are not part of this document.

## 5. Files and how to rerun

Everything is in `followup/`. Scripts are run from the repository root with `.venv/bin/python followup/<script>`.
XGBoost scripts and PyTorch scripts are separate processes.

| Script | Produces |
|---|---|
| `export_table.py` | `data/table.parquet`, `data/headline_pred.parquet` (final-model inputs and forecasts for the other scripts) |
| `sat_features.py` (PyTorch) | `data/sat_features.parquet` (satellite network readings and features per storm) |
| `unified_xgb.py` | `results/unified_xgb.csv`, `pred_unified_xgb.parquet` |
| `unified_nn.py`, `nnlib.py` (PyTorch) | `results/pred_unified_nn.parquet`, `unified_nn_scores.csv`, `unified_nn_pairs.csv`, `SECTION_unified_nn.md` |
| `ablation.py` | `results/ablation_groups.csv` (remove, alone, build-up) |
| `attribution.py` | `results/attribution_inputs.csv`, `attribution_groups.csv`, `data/shap.parquet` |
| `correlations.py`, `correlations.py terrain` | `results/correlations_inputs.csv`, `correlations_terrain.csv`, `terrain_by_wind.csv`, `terrain_interaction.csv` |
| `terrain_tiles.py` (PyTorch) | `data/terrain_tiles.parquet` (terrain shares per tile from the county U-Net) |
| `spatial.py` | `results/spatial_regression.csv`, `spatial_summary.csv` |
| `terrain_ablation.py` | `results/ablation_terrain.csv` |
| `simple_models.py` | `results/simple_models.csv`, `simple_rules.txt`, `simple_linear_coefs.csv` |
| `storms.py` | `figures/storm_grid_*.png`, `comparable_storms.png`, `results/storm_summary.*`, `comparable_storms.*`, `storm_level.csv` |
| `figures.py` | the other figures in `figures/` |
| `scoring.py`, `fu.py` | shared scoring and model-running helpers |
