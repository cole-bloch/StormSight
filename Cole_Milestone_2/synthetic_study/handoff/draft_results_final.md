# Draft replacement text for REPORT.md placeholders (lines 1–325)

Drafted by fork R of Chat A from the **interim** stats (main only, seeds as cited below; no main_gru / scarce30 / scarce15 yet).
Every number carries an HTML-comment `src:` tag (see refresh_numbers.py). After the final `stats.py` run, refresh with
`.venv/bin/python Cole_Milestone_2/synthetic_study/handoff/refresh_numbers.py` and update any value that changed.
`TBD(...)` marks numbers that need experiments still running; their src tags print `NO MATCH` until the data exist.
Conventions used below: "asym gain %" = 100·(M1 − cond)/M1 at the same seed, so positive = synthetic data helped.
Unless stated otherwise: lead 48 h, ratio 5×, Holm-adjusted p.

**Wording to re-check on final data** (qualitative claims that could flip):
(a) the xgb group contrast "≈ 0"; (b) copula = best single method for xgb; (c) ridge copula falls to ≈ 0 at 10×;
(d) physics is the only method that improves mae_truth for both models; (e) misspecification changes nothing material.

---

### - <!-- A: fill from results — headline: do "adds information" methods beat "recycles" methods (info_vs_recycle.csv, xgb + ridge, lead 48)? -->
- **Partly. The label source matters, but recycled data can still help XGBoost.** The cleanest test compares physics (M3) with recycled (M4): both use the *same*
  synthetic storms and the *same* inputs, and differ only in where the labels come from. Physics labels win for both models at every ratio after Holm correction.
  For XGBoost at 5× the gap is 0.0017 lower loss <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.4f -->
  (95% CI 0.0008–0.0008 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_hi fmt=.4f -->,
  Holm p = 0.003 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->).
  At the group level, "adds information" (M2, M2b, M3) beats "recycles" (M4, M5) only for **ridge**: 0.0004 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=.4f -->,
  Holm p = 0.02 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.1g -->.
  For **XGBoost** the group contrast is about zero (−0.0001 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=.4f -->,
  Holm p = 1 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g -->), because the recycling Gaussian copula (M5) turns out to be its best method.

### - <!-- A: fill from results — best single method and ratio, gain in asym loss vs baseline with 95% interval and Holm p -->
- **XGBoost gains the most, ridge a little, and SMOTE hurts everyone.** For XGBoost, copula 5× cuts the asymmetric loss by
  8.1% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*mean/ref_mean' fmt=.1f -->
  (95% CI 5.9–5.9% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*ci_hi/ref_mean' fmt=.1f --><!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*ci_lo/ref_mean' fmt=.1f -->,
  Holm p = 5e-08 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col=t_p_holm fmt=.1g -->).
  The best information-adding method, M2b redraw at 10×, cuts it by 5.8% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=10 col='-100*mean/ref_mean' fmt=.1f -->
  (Holm p = 7e-05 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=10 col=t_p_holm fmt=.1g -->).
  Ridge's best is redraw 10× at 1.5% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=redraw ratio=10 col='-100*mean/ref_mean' fmt=.1f -->.
  **The lead time matters.** Forecast-perturbation methods help most at 72 h, where forecast error is largest: XGBoost redraw gains 6.1% at 72 h <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=72 cond=redraw ratio=5 col='-100*mean/ref_mean' fmt=.1f -->
  vs 4.9% at 24 h <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=24 cond=redraw ratio=5 col='-100*mean/ref_mean' fmt=.1f -->.
  Physics helps most at 24 h: 5.1% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=24 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f -->
  vs 3.5% at 72 h <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=72 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f -->.
  SMOTE (M6) raises XGBoost's loss by 84% at 5× <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=smote ratio=5 col='100*mean/ref_mean' fmt=.0f -->
  and ridge's by 278% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=smote ratio=5 col='100*mean/ref_mean' fmt=.0f -->.

### - <!-- A: fill from results — physics (M3) vs recycled (M4): same storms, different labels; the cleanest test -->
- **Physics vs recycled: same storms, different labels.** Because the inputs are identical, any difference can only come from the information in the labels.
  For XGBoost, physics labels give lower loss (above) and better within-storm ranking: +0.008 ρ <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.3f -->,
  Holm p = 6e-07 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->.
  Their predictions are also closer to the *true* expected outage: 0.0021 lower mae_truth <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.4f -->,
  Holm p = 0.002 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->.
  For ridge the loss gap is small but real: 0.00016 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.5f -->,
  Holm p = 0.02 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->.
  But for ridge, recycled labels rank counties slightly *better*: −0.003 ρ <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.3f -->.
  The main physics effects pass every test: t, Wilcoxon, the storm bootstrap and Diebold–Mariano.

### - <!-- A: fill from results — does the gain grow when real storms are scarce (15 vs 46)? -->
- **Scarcity.** With 15 real storms, XGBoost's physics gain is TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=15 col=gain_mean fmt=.4f -->
  vs 0.0030 with 0.0030 <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=46 col=gain_mean fmt=.4f -->
  (15 vs 46: Welch p TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=15 col=welch_p_15v46 fmt=.2g -->,
  Mann–Whitney p TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=15 col=mw_p_15v46 fmt=.2g -->).
  The copula's gain with 15 storms is TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=copula n_storms=15 col=gain_mean fmt=.4f -->
  vs 0.0056 with 0.0056 <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=copula n_storms=46 col=gain_mean fmt=.4f -->.
  TBD(one sentence: does information-adding data help *more* when real storms are scarce, and does recycling help less?)

### - <!-- A: fill from results — one honest caveat: what the result does NOT show (simulator, no real-data arm) -->
- **What this does not show.** These worlds are our own simulator, calibrated to the real 46 storms, so physics pretraining helps exactly as much as our fragility
  curve resembles the outage process we wrote. We did not run a real-data arm. The copula's XGBoost gain does **not** bring predictions closer to the truth
  (mae_truth +0.0005 vs baseline <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=copula ratio=5 col=mean fmt=.4f -->,
  Holm p = 1 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=copula ratio=5 col=t_p_holm fmt=.2g -->),
  so it most likely acts as a regulariser for a model that overfits 46 storms, not as new information.
  Physics is the only method that improves mae_truth significantly for both models (XGBoost −0.0019 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=physics ratio=5 col=mean fmt=.4f -->,
  Holm p = 0.009 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->;
  ridge −0.0012 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=ridge lead=48 cond=physics ratio=5 col=mean fmt=.4f -->,
  Holm p = 0.0003 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=ridge lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->).
  All gains are a few percent of the loss: real but modest.

---

### <!-- A: state the number of completed seeds per experiment here (from results/stats/summary.csv n_seeds). -->
Completed seeds (worlds): main (ridge + XGBoost) 64 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=n_seeds -->;
main_gru TBD <!-- src: summary.csv exp=main_gru model=gru lead=48 cond=baseline col=n_seeds -->;
scarce30 TBD <!-- src: summary.csv exp=scarce30 model=xgb lead=48 cond=baseline col=n_seeds -->;
scarce15 TBD <!-- src: summary.csv exp=scarce15 model=xgb lead=48 cond=baseline col=n_seeds -->.
The plan was 200 per experiment. It was cut to 100 for time (DECISIONS.md §9).

### <!-- A: 2–3 sentences: which methods improve with ratio, which peak and then degrade, and whether the GRU (table_gru.md) behaves like xgb. -->
**Information-adding methods keep improving as the ratio grows.** For XGBoost, redraw goes from
1.0% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=0.5 col='-100*mean/ref_mean' fmt=.1f --> at 0.5×
to 5.8% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=10 col='-100*mean/ref_mean' fmt=.1f --> at 10×,
and physics from 2.4% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=physics ratio=0.5 col='-100*mean/ref_mean' fmt=.1f -->
to 4.6% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=physics ratio=10 col='-100*mean/ref_mean' fmt=.1f -->.
**The copula peaks and then fades.** For XGBoost it tops out at 5× (8.1% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*mean/ref_mean' fmt=.1f -->,
then 7.9% at 10× <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=10 col='-100*mean/ref_mean' fmt=.1f -->).
For ridge it is best at 0.5–1× (0.7–0.8% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=copula ratio=1 col='-100*mean/ref_mean' fmt=.1f -->)
and falls to about zero by 10× (0.0% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=copula ratio=10 col='-100*mean/ref_mean' fmt=.1f -->):
the more copula rows there are, the more ridge fits the copula's smoothed version of the data instead of the real data.
**Physics pretraining with ridge is flat across ratios** (about 1.3% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f --> at every ratio),
because the fine-tuning prior has a fixed weight, so a bigger pretraining set barely changes the result. SMOTE gets worse with every step up in ratio.
**GRU:** TBD(main_gru at 1× and 5×: compare its gain pattern with XGBoost's. Physics 5× gain TBD <!-- src: paired_vs_baseline.csv exp=main_gru reference=baseline metric=asym model=gru lead=48 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f -->,
copula 5× TBD <!-- src: paired_vs_baseline.csv exp=main_gru reference=baseline metric=asym model=gru lead=48 cond=copula ratio=5 col='-100*mean/ref_mean' fmt=.1f -->,
redraw 5× TBD <!-- src: paired_vs_baseline.csv exp=main_gru reference=baseline metric=asym model=gru lead=48 cond=redraw ratio=5 col='-100*mean/ref_mean' fmt=.1f -->.)

### <!-- A: share of seeds improved for the best and worst methods (paired_vs_baseline.csv). -->
**Physics is the most consistent winner.** With ridge it beats the baseline in 92% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=physics ratio=5 col=pct_improved fmt=.0f -->
of worlds at 5×, and with XGBoost in 88% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=physics ratio=5 col=pct_improved fmt=.0f -->.
The copula with XGBoost is nearly as consistent (86% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col=pct_improved fmt=.0f -->).
Recycled with ridge improves in 83% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=pct_improved fmt=.0f -->
of worlds, but it has the heaviest tail of any method (skew −6.3 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=skew fmt=.1f -->,
excess kurtosis 45 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=exkurt fmt=.0f -->):
it helps a little almost everywhere and hurts a lot in a few worlds.
SMOTE improves in 0% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=smote ratio=5 col=pct_improved fmt=.0f --> of worlds.
The compute-matched control M1′ (XGBoost trained longer on real data only) is *worse* than the baseline in 98% of worlds
(improved in 2% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=baseline_long ratio=0 col=pct_improved fmt=.0f -->).
So the pretraining gains are not just extra training. Against M1′, XGBoost physics gains even more:
−0.0046 <!-- src: paired_vs_baseline.csv exp=main reference=baseline_long metric=asym model=xgb lead=48 cond=physics ratio=5 col=mean fmt=.4f -->,
Holm p = 2e-16 <!-- src: paired_vs_baseline.csv exp=main reference=baseline_long metric=asym model=xgb lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->.

### <!-- A: contrast C_s mean, 95% interval, Holm p (info_vs_recycle.csv), for asym, rho_storm, mae_truth, xgb and ridge, lead 48. Lead with physics vs recycled. -->
**Physics vs recycled (same storms, different labels)** and **adds-info vs recycles (group means)**. Lead 48 h, ratio 5×. Contrast > 0 means the
information side helped more. Each cell: mean [95% CI], Holm p.

| Metric | Model | Physics − recycled | Adds info − recycles (group) |
|---|---|---|---|
| asym | XGBoost | +0.0017 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0008, 0.0025] <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_hi fmt=.4f -->, p = 0.003 | −0.0001 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [−0.0006, 0.0005] <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_hi fmt=.4f -->, p = 1 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |
| asym | ridge | +0.0002 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0001, 0.0003], p = 0.02 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0004 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [0.0002, 0.0006] <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=ci_hi fmt=.4f -->, p = 0.02 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.1g --> |
| rho_storm | XGBoost | +0.008 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.3f --> [0.005, 0.011] <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_lo fmt=.3f --><!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_hi fmt=.3f -->, p = 6e-07 | −0.009 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.3f --> [−0.011, −0.007] <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_lo fmt=.3f --><!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_hi fmt=.3f -->, p = 1e-12 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.1g --> |
| rho_storm | ridge | −0.003 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.3f --> [−0.003, −0.002], p = 9e-12 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0005 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [−0.0005, 0.0014], p = 1 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |
| mae_truth | XGBoost | +0.0021 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0011, 0.0031], p = 0.002 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0015 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [0.0003, 0.0027], p = 0.29 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |
| mae_truth | ridge | +0.0004 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0002, 0.0005], p = 6e-05 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0007 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [0.0001, 0.0012], p = 0.29 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |

**How to read it.**
- **Holding the synthetic storms fixed, physics labels beat model-fitted labels on loss and on distance to the truth, for both models.** That is the clean answer
  to the study's question, and it holds at every ratio from 0.5× to 10× (all Holm p < 0.05 for asym).
- **The group contrast is weaker, and for XGBoost it reverses on ranking**, because the copula is unusually good for XGBoost. It improves XGBoost's loss and ranking
  (ρ +0.032 vs baseline <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=rho_storm model=xgb lead=48 cond=copula ratio=5 col=mean fmt=+.3f -->)
  without moving its predictions closer to the truth. Our reading is that 46 storms make XGBoost overfit, and copula rows smooth it, which is a regularisation effect.
  A tuned XGBoost (shallower trees, stronger regularisation) might get the same gain with no synthetic data; we did not test this.
- On mae_truth the group contrast points the same way as the pair (information helps), but it does not survive Holm.

### <!-- A: name the 2–3 most important disagreements and what they mean. -->
1. **Wilcoxon rejects but the t-test does not.** This is the common pattern here and the reverse of the textbook example:
   82 <!-- src: test_disagreement.csv kind=t_vs_wilcoxon t_sig=False col=mean agg=count fmt=.0f --> of the
   98 <!-- src: test_disagreement.csv kind=t_vs_wilcoxon col=mean agg=count fmt=.0f --> t-vs-Wilcoxon disagreements go this way, most of them for recycled (M4) and perturb (M2) with ridge.
   Example: ridge + recycled at 5× improves the loss in 83% of worlds, but its per-seed differences have skew −6.3 and excess kurtosis 45. Holm p is 0.09 for the t-test
   <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=t_p_holm fmt=.2g -->
   and 1e-06 for the Wilcoxon <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=w_p_holm fmt=.1g -->.
   A few worlds where the method hurts badly inflate the standard deviation, so the t-test loses power, while the rank test sees that most worlds improved.
   **Meaning:** "helps a little in most worlds, occasionally hurts a lot." For a utility that is a real risk, not a statistical nuisance.
2. **The t-test rejects but Wilcoxon does not** in 16 <!-- src: test_disagreement.csv kind=t_vs_wilcoxon t_sig=True col=mean agg=count fmt=.0f --> cases.
   These are mostly small shifts in secondary metrics (ECE, recall, RMSE), where the mean moves but the sign is inconsistent (55–70% of worlds improved).
   None of them affects a headline claim.
3. **The storm bootstrap or Diebold–Mariano disagrees with the t-test** in only
   3 <!-- src: test_disagreement.csv kind=t_vs_storm_bootstrap col=mean agg=count fmt=.0f --><!-- src: test_disagreement.csv kind=t_vs_dm_pooled col=mean agg=count fmt=.0f --> cases (3 + 3), all of them small effects, mostly at 0.5×.
   Example: XGBoost + perturb at 0.5× has t p = 0.04 but storm bootstrap p = 0.08. Resampling storms adds the storm-to-storm variation that the seed-level t-test
   ignores, so the interval widens and the weakest effects stop being significant. **At 5× every headline effect passes all five tests.** Examples: XGBoost physics,
   storm bootstrap CI [−0.0039, −0.0022] <!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=physics ratio=5 col=boot_lo fmt=.4f --><!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=physics ratio=5 col=boot_hi fmt=.4f -->,
   pooled DM p < 2e-13 <!-- src: diebold_mariano.csv exp=main reference=baseline model=xgb lead=48 cond=physics ratio=5 col=pooled_p fmt=.1g -->;
   XGBoost copula, storm bootstrap CI [−0.0073, −0.0038] <!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=copula ratio=5 col=boot_lo fmt=.4f --><!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=copula ratio=5 col=boot_hi fmt=.4f -->.
   The Friedman test rejects "all conditions equal" for every model (χ² = 271, p ≈ 1e-55 for XGBoost at 5× <!-- src: friedman_ranks.csv exp=main model=xgb lead=48 ratio=5 metric=asym cond=baseline col=chi2 fmt=.0f -->).
   Nemenyi (CD = 1.31 <!-- src: friedman_ranks.csv exp=main model=xgb lead=48 ratio=5 metric=asym cond=baseline col=CD fmt=.2f -->)
   separates baseline, SMOTE and M1′ from the synthetic methods, but **not** the information-adding methods from each other, and not copula from them for XGBoost.
   Pairwise *rank* tests are coarser than the paired mean tests above. That is why the CD diagram cannot separate physics from recycled even though the paired contrast can.

### <!-- A: ECE per method at ratio 5 vs baseline. -->
ECE at 5×, lead 48 h. Lower is closer to the mean outcome; read with the caution above.
- **XGBoost:** baseline 0.052 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=physics ratio=5 col=ref_mean fmt=.3f -->.
  Physics 0.049 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=physics ratio=5 col=cond_mean fmt=.3f -->
  (Holm p = 0.04 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->).
  Redraw 0.046 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=redraw ratio=5 col=cond_mean fmt=.3f -->,
  perturb 0.047 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=perturb ratio=5 col=cond_mean fmt=.3f -->,
  copula 0.048 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=copula ratio=5 col=cond_mean fmt=.3f -->
  and recycled 0.051 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=recycled ratio=5 col=cond_mean fmt=.3f -->
  are not significantly different after Holm.
  SMOTE: 0.22 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=smote ratio=5 col=cond_mean fmt=.2f -->, more than 4× worse.
- **Ridge:** baseline 0.053 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=physics ratio=5 col=ref_mean fmt=.3f -->.
  Physics 0.052 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=physics ratio=5 col=cond_mean fmt=.3f -->
  (Holm p = 0.002 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->).
  The others are within ±0.001 and not significant.
  SMOTE: 0.43 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=smote ratio=5 col=cond_mean fmt=.2f -->.
- **In short:** apart from SMOTE, no method damages calibration, and physics improves it slightly for both models. SMOTE's predictions sit far below the diagonal
  (it predicts much more outage than happens), which matches its mean prediction of 0.33 vs a mean outcome of 0.12 for XGBoost.

### <!-- A: gain at 15 vs 46 storms, Welch / Mann–Whitney p (scarcity.csv). -->
TBD(scarcity.csv). Fill in this template at lead 48, 5× (asym gain = baseline − cond, > 0 helps):

| Method | 15 storms | 30 storms | 46 storms | 15 vs 46: Welch p / MW p |
|---|---|---|---|---|
| M3 physics | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=15 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=30 col=gain_mean fmt=.4f --> | 0.0030 <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=46 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=15 col=welch_p_15v46 fmt=.2g --> / TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=physics n_storms=15 col=mw_p_15v46 fmt=.2g --> |
| M2b redraw | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=redraw n_storms=15 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=redraw n_storms=30 col=gain_mean fmt=.4f --> | 0.0037 <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=redraw n_storms=46 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=redraw n_storms=15 col=welch_p_15v46 fmt=.2g --> |
| M4 recycled | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=recycled n_storms=15 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=recycled n_storms=30 col=gain_mean fmt=.4f --> | 0.0013 <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=recycled n_storms=46 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=recycled n_storms=15 col=welch_p_15v46 fmt=.2g --> |
| M5 copula | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=copula n_storms=15 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=copula n_storms=30 col=gain_mean fmt=.4f --> | 0.0056 <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=copula n_storms=46 col=gain_mean fmt=.4f --> | TBD <!-- src: scarcity.csv metric=asym model=xgb lead=48 ratio=5 method=copula n_storms=15 col=welch_p_15v46 fmt=.2g --> |

TBD(2 sentences, XGBoost and ridge. Expectation, not yet measured: if information is what helps, physics and redraw should gain *more* at 15 storms. A regulariser
like the copula should also gain more there, so a bigger gain at 15 storms alone does not separate the two explanations; the physics − recycled pair at 15 storms does.
Note that the 15-storm baseline itself is worse, so also compare relative gains using summary.csv exp=scarce15 cond=baseline asym_mean.)

### <!-- A: does physics still beat baseline when misspecified (misspec.csv)? If the gain survives ±30%, the physics prior is robust; if only the base curve helps, the gain depends on having guessed the physics right. -->
**Yes: a 30% error in the fragility slope barely matters.** For XGBoost at 5×, the gain over the baseline is −0.0030 for the base curve
<!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_base - baseline' col=mean fmt=.4f -->, −0.0031 when it is 30% flatter
<!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_flat - baseline' col=mean fmt=.4f -->, and −0.0030 when it is 30% steeper
<!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_steep - baseline' col=mean fmt=.4f -->.
Flat vs base: −0.0001 <!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_flat - physics_base' col=mean fmt=.4f -->,
Holm p = 1 <!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_flat - physics_base' col=t_p_holm fmt=.2g -->.
For ridge the steeper curve is slightly worse than the base curve (0.00005 <!-- src: misspec.csv metric=asym model=ridge lead=48 ratio=5 comparison='physics_steep - physics_base' col=mean fmt=.5f -->,
Holm p = 0.002 <!-- src: misspec.csv metric=asym model=ridge lead=48 ratio=5 comparison='physics_steep - physics_base' col=t_p_holm fmt=.1g -->),
but it still beats the baseline in 92% of worlds <!-- src: misspec.csv metric=asym model=ridge lead=48 ratio=5 comparison='physics_steep - baseline' col=pct_improved fmt=.0f -->.
**Why so robust:** fine-tuning on the real storms corrects much of the slope error, and the slope change keeps the median wind capacity fixed, so the curve still
puts damage at about the right wind speeds. This test does **not** cover a wrong *median*, such as assuming poles fail at 85 kt when the truth is 65 kt,
or missing drivers such as rain and surge. Those are the more likely real-world mistakes.

### <!-- A: Spearman of prop_auc / ks_mean / corr_dist vs ratio-1 gain, across the 8 method means (fidelity_vs_gain.csv). -->
**Fidelity does not predict gain once SMOTE is set aside.** Across the 8 method means (XGBoost, 48 h, ratio-1 asym gain), the Spearman ρ with gain is
−0.62 for ks_mean <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=spearman fmt=.2f -->
(p = 0.10 <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=spearman_p fmt=.2f -->),
−0.57 for corr_dist <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=corr_dist level=method_means col=spearman fmt=.2f -->
(p = 0.14 <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=corr_dist level=method_means col=spearman_p fmt=.2f -->),
and −0.24 for prop_auc <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=prop_auc level=method_means col=spearman fmt=.2f -->
(storm-identity-confounded). For ridge it is +0.24 for ks_mean <!-- src: fidelity_vs_gain.csv exp=main model=ridge leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=spearman fmt=.2f -->,
pointing the "wrong" way. The Pearson correlations look strong (−0.92 for XGBoost ks_mean <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=pearson fmt=.2f -->),
but they come almost entirely from SMOTE, which is both the least realistic method (ks_mean 0.27 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=smote col=ks_mean agg=mean fmt=.2f -->)
and the most harmful. **The decisive case is physics vs recycled.** They share the same synthetic storms, so their fidelity is nearly identical:
- KS 0.110 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=physics col=ks_mean agg=mean fmt=.3f --> vs 0.108 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=recycled col=ks_mean agg=mean fmt=.3f -->
- correlation distance 0.34 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=physics col=corr_dist agg=mean fmt=.2f --> vs 0.33 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=recycled col=corr_dist agg=mean fmt=.2f -->

Yet at ratio 1 physics gains 0.0018 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=physics col=gain agg=mean fmt=.4f -->
and recycled 0.0001 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=recycled col=gain agg=mean fmt=.4f -->.
The copula has by far the best fidelity (ks_mean 0.011 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=copula col=ks_mean agg=mean fmt=.3f -->)
and the largest XGBoost gain, but as §3.3 shows, that gain does not bring predictions closer to the truth.
**Looking realistic is neither necessary (physics) nor sufficient (copula on the truth) for helping.**

### - **Train/test storm overlap.** It is 0 in every fold of every seed (`_checks`, `results/stats/leakage.csv`). <!-- A: confirm max overlap = 0 and seeds checked -->
(Replace only the trailing comment.) Confirmed: maximum overlap 0 <!-- src: leakage.csv table=overlap exp=main col=max_overlap fmt=.0f -->
across 64 seeds <!-- src: leakage.csv table=overlap exp=main col=seeds_checked fmt=.0f --> × 5 folds = 320 folds <!-- src: leakage.csv table=overlap exp=main col=fold_rows fmt=.0f -->.
The smallest training fold had 19 distinct storms <!-- src: leakage.csv table=overlap exp=main col=min_train_storms fmt=.0f -->
and the smallest test fold had 4 <!-- src: leakage.csv table=overlap exp=main col=min_test_storms fmt=.0f -->.
TBD(add the main_gru / scarce rows of leakage.csv once they exist.)

### - **Baseline sanity.** <!-- A: baseline metrics per model × lead from leakage.csv; check they are in a sensible range compared with the real-data results (XGBoost ρ ≈ 0.47 at 48 h on real data). -->
(Replace only the trailing comment.) **The baselines are plausible, and the simulated world is somewhat harder than the real one.**
- **Ranking skill.** Real-only XGBoost at 48 h has a pooled Spearman ρ of 0.33 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=rho_pooled_mean fmt=.2f -->
  (within-storm 0.44 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=rho_storm_mean fmt=.2f -->), vs 0.47 pooled on the real 2022–25 test storms (Cole's M2).
- **Skill falls with lead, as it should.** XGBoost within-storm ρ is 0.47 / 0.44 / 0.42 at 24 / 48 / 72 h
  (<!-- src: summary.csv exp=main model=xgb lead=24 cond=baseline col=rho_storm_mean fmt=.2f --><!-- src: summary.csv exp=main model=xgb lead=72 cond=baseline col=rho_storm_mean fmt=.2f -->),
  and its asymmetric loss is 0.065 / 0.069 / 0.073 (<!-- src: summary.csv exp=main model=xgb lead=24 cond=baseline col=asym_mean fmt=.3f --><!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=asym_mean fmt=.3f --><!-- src: summary.csv exp=main model=xgb lead=72 cond=baseline col=asym_mean fmt=.3f -->).
- **Why it is harder than real:** the track errors follow the brief (40/80/120 nmi, about 20% larger than real NHC errors), and the unobserved storm effect is large.
- **Ridge beats XGBoost in this world.** Asym at 48 h is 0.064 <!-- src: summary.csv exp=main model=ridge lead=48 cond=baseline col=asym_mean fmt=.3f -->
  vs 0.069, and within-storm ρ 0.47 <!-- src: summary.csv exp=main model=ridge lead=48 cond=baseline col=rho_storm_mean fmt=.2f --> vs 0.44.
  The simulated truth is smooth in wind and distance, which ridge's polynomial basis captures with little data, while XGBoost has to learn the curve from ~30 storms.
  We have no real-data ridge to compare with, so treat this as a property of the simulator.
- **The upward lean is as intended.** Mean predicted share is 0.15 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=mean_pred_mean fmt=.2f --> vs a mean
  outcome of 0.12 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=mean_y_mean fmt=.2f -->, which is what the α = 2 loss is designed to do.
