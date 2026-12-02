# Draft: "What I'd tell the team" + Limitations (fork T)

Written from the INTERIM stats: 64 `main` seeds, ridge + XGBoost, lead 48 h unless stated. Re-check every
`<!-- src -->` number after the final `stats.py` run. Anything that needs main_gru or scarce* is marked `TBD(...)`.
Paste the two sections below over REPORT.md §4 and §5.

---

## 4. Limitations

- **We built the truth.** Physics pretraining (M3) can only help as much as our fragility curve resembles our own outage process. Both rise
  smoothly with wind, so some resemblance is built in. Real outages also depend on rain, surge, vegetation management and utility practice,
  so the real gain could be smaller. The ±30% slope test changes only the slope of the curve, not its shape or its median. The gain survived it
  (XGBoost Δasym −0.0031 flat / −0.0030 steep / −0.0030 base at 5×) <!-- src: paired_vs_baseline.csv, exp=main, reference=baseline, metric=asym, model=xgb, lead=48, ratio=5, cond in {physics, physics_flat, physics_steep}, col=mean -->,
  but a wrong *shape* (for example, damage driven by rain rather than wind) was never tested.
- **"Statistically real" means real in the simulator.** With 64 independent simulated worlds, gains of 0.1% are significant. A single
  46-storm dataset, which is all the team actually has, has much less power. Per seed, a Diebold–Mariano test detects the best method (M3 physics, XGBoost, 5×)
  in only 50% of worlds, and the M2 perturb gain in only 22% <!-- src: diebold_mariano.csv, reference=baseline, lead=48, ratio=5, model=xgb, col=share_sig_better -->.
  So on the real data, a non-significant test would not mean the method fails.
- **The gains are small.** The best XGBoost condition cuts the asymmetric loss by 8% (copula 5×) and the best "adds information" one by 4–5%
  (M3 physics, M2b redraw). Ridge gains are at most 1.4% <!-- src: paired_vs_baseline.csv, metric=asym, lead=48; ref_mean xgb 0.0692, ridge 0.0643 -->.
- **Average-loss gains can hide worse severe-county detection.** M5 copula and M2 perturb lower the loss but *reduce* recall of severe
  counties (y ≥ 0.5) by 5 and 3 points for XGBoost. They smooth predictions toward the middle. Only M3 physics raises it (+1.1 points at 48 h, +2.9 at 24 h)
  <!-- src: paired_vs_baseline.csv, metric=rec50, model=xgb, ratio=5, col=mean -->. The baseline XGBoost flags only 12% of severe counties at ŷ ≥ 0.5
  <!-- src: ref_mean, metric=rec50, xgb, lead=48 -->, so this recall is noisy.
- **The severe-county predicted/actual ratio was not stored per seed.** We report recall, precision and ECE instead. On Cole's real test storms, that ratio is
  0.43 (XGBoost) and 0.51 (last-advisory GRU) at 48 h, against an overall ratio of 1.02–1.20 (from `Cole_Milestone_2/test_predictions.parquet`, α = 2).
- **Fidelity measures don't predict gain once SMOTE is removed.** The strong Pearson correlations (r ≈ −0.9 between KS and gain) come from SMOTE alone, which is
  both the least faithful and the most harmful method. Rank correlations over the 8 method means are weak and not significant (Spearman −0.24 to −0.62, p ≥ 0.10)
  <!-- src: fidelity_vs_gain.csv, exp=main, model=xgb, leads=48, level=method_means -->. The discriminator AUC is confounded by storm identity (§3.8).
- **The compute-matched control is conservative for XGBoost.** 300 boosting rounds on real data alone is *worse* than 200 (Δasym +0.0016) <!-- src: paired_vs_baseline.csv, cond=baseline_long, xgb, lead=48 -->,
  so the pretraining gains are measured against a slightly overfit control. Against the plain baseline, the physics gain is −0.0030.
- **No real-data arm.** We never checked the ranking of methods on the real 46 storms.
- **5-fold, not leave-one-storm-out.** Training sets hold about 80% of the storms, so absolute skill is somewhat pessimistic. The comparisons between methods are still fair.
- **Fixed hyperparameters and equal training steps.** A method that would work after tuning (for example, more boosting rounds at ratio 10) is not credited.
- **The GRU only runs at ratios 1 and 5**, and the scarcity experiments only use ridge and XGBoost. TBD(main_gru): if the GRU's ranking of methods differs from XGBoost's, say so here.
- **Bootstrap duplicates.** Each world has about 29 distinct storms out of 46. Duplicated storms count twice in scoring.
- **Copula, not CTGAN.** A deep generative model might reproduce the data better. It would still only recycle the training rows.
- **Track error is about 20% more pessimistic than NHC's real errors for our storms.** M2/M2b gains grow with lead time (XGBoost Δasym
  −0.0022 at 24 h → −0.0043 at 72 h for perturb) <!-- src: paired_vs_baseline.csv, cond=perturb, xgb, ratio=5, leads 24/72 -->, so with real, smaller errors they would likely be smaller.
- **Single idealised coastline.** No peninsulas, bays or storms tracking along the coast.
- **Fidelity is measured on fold 0 only**, at ratio 1.
- **Simulated worlds are about 20% smaller** than the real data (about 8,300 vs 10,567 county-storms) and have slightly more exact zeros.

## 5. What I'd tell the team

Interim (64 simulated worlds). The direction of every result below is stable across seeds. The real-world size of the gains is not known (§4).

1. **Everyone: drop SMOTE, and use physics pretraining as the one synthetic method worth building.**
   - SMOTE on severe counties triples ridge's loss and nearly doubles XGBoost's (Δasym +0.18 / +0.06 at 5×, worse in 100% of worlds)
     <!-- src: paired_vs_baseline.csv, cond=smote, ratio=5, lead=48 -->. Oversampling the tail teaches the model that severe outages are common.
     Use the asymmetric loss (α) to target the tail instead.
   - M3 physics pretraining is the only method that, for XGBoost, lowers the loss (−0.0030, −4.3%, 88% of worlds; storm bootstrap CI −0.0039 to −0.0022)
     <!-- src: paired_vs_baseline.csv + storm_bootstrap.csv, cond=physics, xgb, ratio=5, lead=48 -->, raises within-storm ρ (+0.021),
     raises severe recall (+1.1 points), beats the compute-matched control (−0.0046), and is insensitive to a ±30% wrong fragility slope (§3.7).
   - **The clean test of "real information vs recycling" favours information.** M3 and M4 use the *same* synthetic storms, and only the label source differs.
     Physics labels lower the asymmetric loss more than labels from a model fit to the real data, at every ratio for both models (XGBoost +0.0017 at 5×, Holm p = 0.003;
     ridge +0.0002, Holm p = 0.017). For XGBoost they also rank counties better (ρ +0.008). For ridge, ranking goes the other way (ρ −0.003). The reason isn't tested; a likely one is that ridge's fixed basis gets little out of the physics prior's shape
     <!-- src: info_vs_recycle.csv, comparison='pair: physics - recycled', lead=48, ratio=5, metrics asym and rho_storm -->.
   - **The group-level answer is mixed, and we should say so.** For ridge, "adds information" beats "recycles" (+0.0004 asym at 5×, Holm p = 0.018).
     For XGBoost it does not: the Gaussian copula gives XGBoost the largest loss and ρ gains (−0.0056, ρ +0.032). It does this by smoothing, at the cost of severe recall (−5 points)
     <!-- src: info_vs_recycle.csv, comparison='group: info - recycle'; paired_vs_baseline.csv, cond=copula -->. A copula is a regulariser, not a source of
     new knowledge. Don't use it if the goal is catching severe counties.

2. **Cole's GRU and XGBoost tier model** (`Cole_Milestone_2/run_models.py`, `gru.py`). On real data your models are forecast-only and honest (ρ 0.474 XGBoost α = 2,
   0.480 last-advisory GRU at 48 h). Their main failure is severe counties: they predict about 35–42% where 82% went out (predicted/actual 0.43–0.51).
   - **Add a pretraining stage**, which is the change that targets exactly this failure. Generate synthetic storms on the *real* county table (exposure from `inputs_pairs`),
     with forecast features drawn from Mark's NHC error model (σ 53/94/148 km at 24/48/72 h, `m2/out/error_model_track.csv`) and labels from the lognormal fragility
     curve (θ = 65 kt, β = 0.45, `synthetic_study/generate.py:physics_label`). Use about 5× the real training rows.
     - For XGBoost: train 200 rounds on the synthetic rows, then continue 100 rounds on the real rows (`xgb.train(..., xgb_model=booster)`), keeping α = 2.
     - For the GRU: pretrain, then fine-tune at a third of the learning rate. Your early best epochs (4–7) suggest the real data runs out of signal quickly, and pretraining gives it a prior to start from.
     TBD(main_gru: physics vs baseline Δasym / Δrho_storm for the GRU at ratio 5) decides whether this is worth it for the GRU or only for XGBoost.
   - **Keep α = 2. Do not add SMOTE or a copula** to fix the severe under-prediction: both lower severe recall here (§1).

3. **Anthony's model** (`origin/anthony_cnn`). One line for the record: the branch contains a U-Net/CNN + XGBoost blend. **There is no transformer anywhere in the repo.**
   - The honest XGBoost (ρ 0.456 at 36 h) is the model to improve. The ~0.56 figure is after-the-fact (best track + real HRRR weather) and is an upper bound only.
   - Apply the same physics pretrain → fine-tune step to its XGBoost first. In this study, XGBoost is the model that gains most from it (−4.3% asym vs −1.2% for ridge).
   - For the storm-map CNN (honest ρ 0.396), physics pretraining is the only route here that adds data the CNN can use. Render synthetic storm maps
     (wind-probability, distance and peak-wind layers) from synthetic tracks with `cnn/forecast_features.py`, label them with the fragility curve, pretrain, then fine-tune on the 46 real
     storms. Table-based generators (copula, SMOTE) cannot produce storm maps at all.
   - Anthony's biggest real gain came from county data (+0.079 ρ). That is far larger than any synthetic gain here (≤ +0.03 ρ), so better real inputs should stay the first priority.

4. **Mark's scenario simulation** (`origin/mark-milestone2`, `m2/simulate.py`). Mark already has the right error model. It is just used only at *prediction* time.
   - Reuse `simulate()` on the **training** storms: 50 scenarios per advisory with the real labels kept is exactly our M2 perturb.
     Add them to quantile-XGBoost training at about 5× the real rows. In our simulator, training-time perturbation helps XGBoost most at long leads
     (Δasym −0.0022 at 24 h → −0.0043 at 72 h) <!-- src: paired_vs_baseline.csv, cond=perturb, xgb, ratio=5 -->. That matches Mark's finding that scenarios help ranking only at 72 h
     (ρ 0.35 vs 0.31; 48 h 0.41 vs 0.43, `m2/out/metrics.csv`).
   - He can perturb around the forecast, as `simulate.py` does now. Centring on the best track (M2b) made no practical difference here (XGBoost −0.0037 vs
     −0.0035; ridge −0.0008 vs −0.0008), so best-track access isn't needed.
   - Real NHC errors are about 20% smaller than our simulator's, so expect a smaller gain on real storms.

5. **How to evaluate any of this on the real 46 storms.** Judge it with the storm-level bootstrap pooled over leads, not with one paired test per lead. Even in our simulator a
   single-dataset test finds the best method's gain in only half the worlds (§4). Don't pick synthetic data by how realistic it looks: fidelity scores did not
   predict downstream gain, and the discriminator AUC mostly detects which storm a row came from (§3.8).
