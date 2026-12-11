# Idea 5: what the recent literature adds (searched 2026-12-07)

**Bottom line:** no paper found has a big input or method we are missing. The closest new paper (Golkar et al. 2026)
uses less careful testing than ours. Four concrete things came out of the search, in order of value.

## 5a. Add P-Surge storm-surge forecasts to the headline model (cheap, untested in this model)

- **What it is:** NHC's P-Surge gives the chance of more than 3 ft or 6 ft of surge, plus a count of substations with
  at least a 10% chance of 3 ft. These are already built per advisory, for every county and all 46 storms, in
  `data/processed/inputs/inputs_forecast.parquet` (`psurge3_mean_pct`, `psurge3_max_pct`, `psurge6_mean_pct`,
  `psurge6_max_pct`, `n_subst_psurge3_ge10pct`, `psurge_inland`, `psurge_no_product`; `lead_time_h` every 6 h).
- **Not tried here before:** Cole's Milestone 2 model used them, and `xgb_selection` kept the surge group at 72 h.
  Anthony's best XGBoost (the headline) has no surge inputs (`outage/features.txt`).
- **Why it might help:** the CATE result says the model flattens the wind-zone step most in *dense, coastal* counties,
  which is where surge floods substations.
- **Why it might not:** a Florida XGBoost study found flooding and substations per county added nothing notable.
- **Test:**
  - Attach P-Surge from the advisory each county used (match on storm, county and issue time) to B 12 h and A 36 h.
  - Score with `evaluate()`, the pre-set rule, and a placebo (another storm's surge). Several seeds.
- **Cost:** under an hour; minutes of compute.
- **P-Surge is an NHC product,** so it breaks Anthony's no-NOAA-hurricane-model rule for his variant, but not for the
  headline.

## 5b. Report "captured burden", a crew-decision number (cheap, write-up)

- **Source:** Golkar, Alves de Oliveira & Alipour (UIUC), arXiv 2610.20918, Oct 2026. County-level, EAGLE-I,
  AI weather forecasts, 24–120 h leads.
- **The metric:** if crews are staged in the top 10% of counties by forecast, what share of all customers-out do
  they cover? Their numbers, for all weather types across the US, 2024 test year:

  | Lead | Captured burden |
  |---|---|
  | 24 h | 0.356 |
  | 48 h | 0.327 |
  | 72 h | 0.316 |
  | 120 h | 0.238 |
  | Perfect foresight | 0.893 |

- **Ours, computed 2026-12-07** (B 12 h headline, `model_fixes/results/pred_best_B12.parquet`; top 10% of each
  storm's counties by forecast customers out = share × `customers` from `inputs_pairs`):

  | Measure | Model | Perfect hindsight | Random |
  |---|---|---|---|
  | Mean over the 46 storms | 0.497 | 0.619 | 0.101 |
  | Pooled over all storms | 0.706 | 0.781 | — |
  | Ian 2022 (20 of 201 counties; 3.9 M customers out) | 0.63 | 0.76 | — |

- **Use:** compute it for our model at each lead from saved predictions. It gives a decision-relevant headline and a
  published number to compare against (not like for like: theirs is all weather; ours is hurricanes only).

## 5c. Archived AI weather forecasts (NOAA/CIRA AIWP archive), for 36–72 h

- **What the same paper used:** FourCastNet v2-small and GraphCast forecasts from the NOAA/CIRA AI Weather Prediction
  archive (Radford et al. 2025). Aurora is only available from 2025. Their test years were 2022–2024.
- **Fits Anthony's rule:** these aren't NOAA hurricane models.
- **Limits:**
  - No gust output; they built a proxy from 10 m and 100 m wind.
  - AI models smooth extremes and weaken with lead time.
  - The archive likely doesn't reach back to 2016.
- **Expectation:** low for local gusts; possibly useful for 36–72 h track and wind-field shape. Check the archive's
  years first.

## 5d. Checks and confirmations

- **Leakage check.** The paper found that land-surface inputs computed at forecast *valid* time instead of *issue*
  time inflated skill by 42–53%.
  - Ours: soil moisture is taken from HRRR at issue time (`cnn/REPORT.md`), and outage-history inputs come from
    before the storm.
  - Worth a one-time audit that every antecedent input uses only data up to the issue time.
- **Same range problem elsewhere.** Their conformal 90% intervals covered only 47.6% for tropical cyclones (86%
  overall). That matches our 49–64% coverage on severe counties, and supports idea 2 (latent storm factor).
  Calibrating per predicted level was already tried in `utility_profile` part B and failed.
- **Already tried here, skip:**
  - hurdle / yes-no gate (tried as a yes/no classifier)
  - neighbor and graph summaries (E1_neighbours)
  - vegetation and canopy (|ρ| ≤ 0.05 with errors)
  - socioeconomic inputs (already in)

## Sources

- Golkar et al. 2026, arXiv 2610.20918 (Zenodo data: doi 10.5281/zenodo.23326163)
- Florida XGBoost socioeconomic study, *Sustainable Cities and Society* (ScienceDirect S2210670725002380)
- UConn–Eversource outage model pages (vegetation; 90% of storm outages in Connecticut are tree-related)
- Stanishevska & Guikema, arXiv 2510.03959 (thunderstorms, Michigan; two-stage gate + LSTM; METAR only)
