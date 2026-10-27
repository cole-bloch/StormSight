# Data sufficiency: is there enough data to train the outage CNN?

Source: `data_sufficiency.ipynb` (figures in `figures/data_sufficiency/`, numbers in `data/processed/data_sufficiency_summary.json`).
Evaluation is leave-one-storm-out, so **the effective sample size is the number of storms**.

## Verdict

| Model | Enough data? | Why |
|---|---|---|
| (a) XGBoost baselines on tabular features | **Yes** | **46 storms and 10,567 county–storm pairs.** XGBoost beats a predict-the-median baseline at every training size (MAE 0.075 vs 0.098). Rank skill still improves with more storms while MAE is levelling off, so the baselines are stable enough to train and compare. |
| (b) Pretrained Sentinel-2 CNN with patch tiling | **Yes, if the backbone stays frozen** | There are about **1.3M** candidate 256×256 patches, but they share only 10,567 labels from **1,677 distinct counties**, and pre-storm imagery barely changes for a county from one storm to the next. NDVI summaries added **no measurable skill** (Spearman 0.465 vs 0.460, MAE unchanged). Use frozen SSL4EO embeddings pooled per county and fused late, and fine-tune only the last block, if at all. Don't expect big gains over (a). |
| (c) CNN trained from scratch | **No** | There are 1,677 distinct county images, 46 storms, and 1,739 severe examples, and 5 storms hold about half of those. A from-scratch network would memorize county identity rather than learn vulnerability. |

## Evidence

**What we have after cleaning and expanding, 2014–2025** (see `p2_eaglei_coverage_by_year.png` and `p2_s2_availability.png`):

- **Track trimming:** keeping only fixes at ≥ 34 kt cuts the 2017–2022 pairs from 16,446 to 7,742 (−53%). Weak remnant tracks no longer pull in far-inland counties. Before/after counts per storm are in `p1_trim_before_after.png`.
- **Connecticut:** mapping CT back to the legacy county FIPS that EAGLE-I uses fixes the join. 0 of 82 CT pairs had labels before; 49 of 49 do now.
- **Storms dropped:**
  - 49 storms made a qualifying US landfall.
  - 1 has no outage labels: Arthur 2014, because the EAGLE-I file starts in November 2014.
  - 2 more are excluded because they landed before Sentinel-2 was taking images: Ana and Bill (2015).
  - **That leaves 46 storms for modeling.**
  - 2025 adds only one storm (Chantal).
- **Sentinel-2:** in the 60 days before landfall, 45 of 46 storms with imagery have a mostly clear pass (< 20% cloud) for at least 90% of their counties.
  - Emily 2017 is flagged at 87%.
  - The 2016 storms (Colin, Hermine, Matthew) only have the L1C product, from one satellite.
- **EAGLE-I coverage**, measured as the share of US customers in counties that report at all:
  - 91% in 2015 and 88% in 2016;
  - 98.5–99.8% from 2017 on;
  - 2014 is November–December only.
- **Labels for the 46 modeling storms:** 10,567 pairs.
  - Share of customers out at peak (`peak_frac`): 7,325 pairs above 1%, 3,919 above 5%, and **1,739 above 20%** (counted as severe).
  - 2024 alone adds 387 severe pairs. Helene has 255, the most of any storm.

**Learning curve** (`p3_learning_curve.png`; XGBoost, LOSO, 5 random draws per size):

| Training storms | MAE, storm features (A) | Spearman ρ, A | Spearman ρ, A + NDVI (B) |
|---|---|---|---|
| 10 | 0.083 | 0.38 | 0.39 |
| 45 (all) | 0.075 | 0.46 | 0.46 |
| *Baseline: predict the training median* | *0.098* | – | – |

- From 35 to 45 storms, Spearman rises by 0.018 (+4.1%, 95% CI 0.010–0.026), which is significant.
- Over the same range, MAE falls by only 1.4% (CI −0.0021 to 0.0000).
- **The ranking curve is still rising, but the error curve is close to flat.** More storms mainly help at telling counties apart, not at reducing the size of errors.

**Error for each held-out storm** (`p3_per_storm_error.png`):

- **Results vary a lot by storm.** Per-storm MAE has a median of 0.062 (IQR 0.034–0.098), and Spearman has a median of 0.49 (IQR 0.28–0.65).
- **Major hurricanes are the hardest.** Irma (MAE 0.25), Matthew, Milton, Helene and Beryl have the largest errors. Per-storm MAE correlates 0.79 with landfall intensity.
- **Weak tropical storms are easy on MAE** but have little rank signal: Fay ρ ≈ 0.
- Report results per storm, or with storm-level bootstrap CIs, not as one pooled number.

**Label balance** (`p3_label_balance.png`):

- The median `peak_frac` is about 0.02.
- **Severe pairs are concentrated in a few storms.** The top 3 storms (Helene, Michael, Irma) hold 34% of them, and the top 5 hold about half.
- 28 of 46 storms have at least 10 severe pairs, and 4 have none.

**Patches** (`patch_counts.parquet`): tiles are 2.56 km and must touch a Census urban area or a primary/secondary road.

- **Per pair:** median 110 (10th–90th percentile 54–216).
- **Total:** about 1.32M; 644k if capped at 64 per pair.
- These patches share their pair's label, so they are not independent examples.

## Data gaps and the next step for each

1. **2016 storms are L1C-only** (145 severe pairs) and **2014–2015 storms are unusable** for the CNN. *Next step:* use L1C-pretrained SSL4EO weights (13-band, `SENTINEL2_ALL_MOCO`) for every year so 2016 can stay in, or drop 2016 from the CNN only and keep it in the baselines.
2. **Severe examples are concentrated in a few storms.** *Next step:* evaluate per storm and stratified by intensity, and consider weighting samples by storm so Helene, Michael and Irma don't dominate training.
3. **Cloud gaps in summer composites** (Emily flagged; holes in the Lee and Calcasieu previews). *Next step:* mask with Cloud Score+ (`GOOGLE/CLOUD_SCORE_PLUS`) and widen the window to 90 days where a county has no clear pass.
4. **Imagery hardly changes for a county between storms**, and NDVI added nothing. *Next step:* before fine-tuning, linear-probe frozen SSL4EO embeddings in the XGBoost baseline to check whether imagery carries any signal. Also add tabular exposure features likely to matter more: NLCD tree canopy, building density, utility type.
5. **The customer-total denominator is noisy.** 640 pairs use the population fallback, and 250 have `peak_frac` > 1 (clipped to 1 for modeling). *Next step:* cross-check against EIA-861 utility customer counts.
6. **The label window is anchored at the first US landfall**, so storms that brushed the coast first (Matthew and Dorian in Florida) can have their peak before the window starts. *Next step:* start the window when the trimmed track first comes within 300 km of the county.
7. **EAGLE-I coverage is lower before 2017** (88–91%). *Next step:* add a coverage flag or weight for 2015–2016 pairs and check whether results change.
8. **There are no more storms to add.** 2014–2025 is everything EAGLE-I and Sentinel-2 jointly support. *Next step:* treat about 46 storms as fixed, and spend effort on features and evaluation rather than more data.
