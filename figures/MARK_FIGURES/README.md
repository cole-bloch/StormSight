# StormSight poster figures

All PNGs are 300 dpi. Every new figure also comes as a PDF (vector, best for a large poster print).

## 1_NEW_poster_figures (made for the poster from the saved results; same colours throughout)
Colour key: blue = Mark's simulation, orange = quantile XGBoost, aqua = same model without scenarios,
violet = M3 joint method, red = Leonida/GTA.

**01_mark_M2**: scenario-based probabilistic forecast
- m2_coverage_bars: headline. 80% interval coverage is 0.75 to 0.82 vs 0.67 to 0.74 for quantile XGBoost
- m2_bootstrap_sim_vs_qxgb: the coverage gain is significant at every lead; CRPS is a tie
- m2_skill_vs_lead_4panel: coverage, CRPS, AUC and rank correlation vs lead time
- m2_track_scenarios_ian: 60 sampled track scenarios around Ian's 72 h official forecast (good "method" picture)
- m2_error_generator: track-error spread fit by MLE (16 km at 0 h to 329 km at 120 h)
- m2_reliability: reliability diagram
- m2_regional_totals_48h: storm totals with 80% bands vs actual
- m2_peak_timing_negative: the timing head loses to "arrival + 6 h" (honest negative result)
- m2_target_distribution: the label is zero-inflated and skewed

**02_M3_joint**: Cole's XGBoost centre + Mark's simulation spread
- m3_metrics_vs_lead, m3_coverage_vs_width, m3_paired_bootstrap, m3_per_storm_48h, m3_state_totals_48h

**03_GTA6_Leonida**: the side quest
- raw_game_data/: the Leonida map images (downsized)
- leonida_weather_vs_miami / leonida_weather_timeline / leonida_clip_confusion: game weather from playthrough footage vs real Miami
- leonida_storm_league: real hurricanes replayed over Leonida
- leonida_offset_response: slide Leonida across every storm track
- leonida_return_period / leonida_region_annual_risk: 20,000 synthetic seasons
- leonida_LPL_ian_forecast / leonida_wind_ensemble: "Leonida Power & Light" forecast under Ian's advisories
- leonida_causal_sandbox: naive estimate is off by 38%; adjusted estimators are within 5%
- leonida_landcover_by_region / leonida_map_vs_borrowed: land cover read off the game map
- leonida_hurricane_rate_bound, gta6_launch_maryland_outages, gta6_launch_grid_demand: launch-day grid checks

## 2_existing_figures_from_branches
Copied unchanged from origin/milestone1, which merges mark-milestone2, leonida-synthetic, anthony_cnn and cole-synthetic-study.
Teammates' folders are named after them; credit them if you use their figures.

## 3_reports_pdf
Mark's M2 write-up, the M3 reports, the Leonida handoff, and the main paper with the GTA appendix.

## 4_GTA6_raw_data
The GTA/Leonida data behind the figures: the hand-labelled weather log, 8,456 CLIP frame labels,
the storm league, map features and the synthetic-season library.

make_figs.py regenerates folder 1: python make_figs.py <repo tree> <out dir> <data/raw/leonida/map>
