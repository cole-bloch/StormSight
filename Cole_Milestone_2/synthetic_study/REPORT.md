# Does synthetic data help predict hurricane power outages? A Monte Carlo study

*STAT 4243, Milestone 2 side study. Cole Bloch, with the team. All code and results are in
`Cole_Milestone_2/synthetic_study/`. Every assumption is listed in [`DECISIONS.md`](DECISIONS.md).*

## Executive summary

- **Partly. The label source matters, but recycled data can still help XGBoost.** The cleanest test compares physics (M3) with recycled (M4): both use the *same*
  synthetic storms and the *same* inputs, and differ only in where the labels come from. Physics labels win for both models at every ratio after Holm correction.
  For XGBoost at 5× the gap is 0.0016 lower loss <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.4f -->
  (95% CI 0.0010–0.0021 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_hi fmt=.4f -->,
  Holm p = 7e-06 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->).
  At the group level, "adds information" (M2, M2b, M3) beats "recycles" (M4, M5) only for **ridge**: 0.0005 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=.4f -->,
  Holm p = 1e-05 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.1g -->.
  For **XGBoost** the group contrast is about zero (0.0000 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=.4f -->,
  Holm p = 1 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g -->), because the recycling Gaussian copula (M5) turns out to be its best method.
- **XGBoost gains the most, ridge a little, and SMOTE hurts everyone.** For XGBoost, copula 5× cuts the asymmetric loss by
  7.8% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*mean/ref_mean' fmt=.1f -->
  (95% CI 6.0–9.6% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*ci_hi/ref_mean' fmt=.1f --><!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*ci_lo/ref_mean' fmt=.1f -->,
  Holm p = 1e-11 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col=t_p_holm fmt=.1g -->).
  The best information-adding method, M2b redraw at 10×, cuts it by 6.1% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=10 col='-100*mean/ref_mean' fmt=.1f -->
  (Holm p = 9e-09 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=10 col=t_p_holm fmt=.1g -->).
  Ridge's best is redraw 10× at 1.2% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=redraw ratio=10 col='-100*mean/ref_mean' fmt=.1f -->.
  **The lead time matters.** Forecast-perturbation methods help most at 72 h, where forecast error is largest: XGBoost redraw gains 6.0% at 72 h <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=72 cond=redraw ratio=5 col='-100*mean/ref_mean' fmt=.1f -->
  vs 5.5% at 24 h <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=24 cond=redraw ratio=5 col='-100*mean/ref_mean' fmt=.1f -->.
  Physics helps most at 24 h: 5.2% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=24 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f -->
  vs 3.5% at 72 h <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=72 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f -->.
  SMOTE (M6) raises XGBoost's loss by 89% at 5× <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=smote ratio=5 col='100*mean/ref_mean' fmt=.0f -->
  and ridge's by 285% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=smote ratio=5 col='100*mean/ref_mean' fmt=.0f -->.
- **Physics vs recycled: same storms, different labels.** Because the inputs are identical, any difference can only come from the information in the labels.
  For XGBoost, physics labels give lower loss (above) and better within-storm ranking: +0.007 ρ <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.3f -->,
  Holm p = 2e-10 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->.
  Their predictions are also closer to the *true* expected outage: 0.0019 lower mae_truth <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.4f -->,
  Holm p = 4e-05 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->.
  For ridge the loss gap is small but real: 0.00019 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.5f -->,
  Holm p = 2e-05 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g -->.
  But for ridge, recycled labels rank counties slightly *better*: −0.003 ρ <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=.3f -->.
  The main physics effects pass every test: t, Wilcoxon, the storm bootstrap and Diebold–Mariano.
- **Scarcity.** The gain does not simply grow when real storms are scarce. For XGBoost at 5×, physics gains 0.0031 / 0.0032 / 0.0030 with 15 / 30 / 46 storms
  (15 vs 46: Welch p = 0.83, Mann–Whitney p = 0.35), while the forecast-perturbation methods *shrink* with few storms (redraw 0.0012 vs 0.0036, Welch p = 0.008):
  with only ~10 distinct storms there is little forecast variety to jitter. For ridge, the information-adding methods gain about twice as much at 15 storms
  (physics 0.0015 vs 0.0007, Welch p = 0.03; redraw 0.0023 vs 0.0007, p = 0.04), and physics beats recycled at every storm count (ridge 15 storms: +0.0005, Holm p = 0.002).
  The GRU (50 worlds) gains more than either tree or linear model: −11.6% loss for redraw, −10.6% physics, −11.2% copula at 5×.
- **What this does not show.** These worlds are our own simulator, calibrated to the real 46 storms, so physics pretraining helps exactly as much as our fragility
  curve resembles the outage process we wrote. We did not run a real-data arm. The copula's XGBoost gain does **not** bring predictions closer to the truth
  (mae_truth +0.0003 vs baseline <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=copula ratio=5 col=mean fmt=.4f -->,
  Holm p = 1 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=copula ratio=5 col=t_p_holm fmt=.2g -->),
  so it most likely acts as a regulariser for a model that overfits 46 storms, not as new information.
  Physics is the only method that improves mae_truth significantly for both models (XGBoost −0.0020 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=physics ratio=5 col=mean fmt=.4f -->,
  Holm p = 1e-05 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=xgb lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->;
  ridge −0.0012 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=ridge lead=48 cond=physics ratio=5 col=mean fmt=.4f -->,
  Holm p = 1e-08 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=mae_truth model=ridge lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->).
  All gains are a few percent of the loss: real but modest.

## 1. Question and setup

**The problem.** We want to predict, for every county near a landfalling hurricane, the share of customers who
will lose power at the worst point of the storm. We use only what the National Hurricane Center (NHC) has published
1–3 days before landfall. The real dataset has **46 storms** (2016–2025) and 10,567 county-storm pairs.
That sounds like a lot of rows, but counties hit by the same storm succeed or fail together, so the real sample size is
closer to 46 than to 10,567. On top of that, the forecast track that drives every input is wrong by roughly 35–100 nautical
miles, depending on how far ahead the forecast is.

**The idea.** With so little real data, it is tempting to make more. "Synthetic data" means artificial training examples. But not
all synthetic data is equal:

- Some methods **add real information** the model would not otherwise have:
  - knowledge of how forecasts go wrong (perturbing or redrawing forecast tracks);
  - physical knowledge of how wind damages power lines (a fragility curve).
- Other methods **only recycle assumptions**: they learn the real training data and then sample more of the same.
  A Gaussian copula does this, and so does labelling fake storms with a model trained on the real data. They can make the training set bigger, but in principle they cannot tell the model
  anything it could not already learn from the real rows.

**The question.** Does synthetic data that adds information beat synthetic data that only recycles assumptions, and is the
difference statistically real rather than luck?

**Why a simulation.** To tell "the model learned the real signal" apart from "the model learned our assumption", we need to know
the truth, and to tell a real difference apart from luck we need many independent replications. The real data gives us neither. So
we built a **simulated world calibrated to the real data** (same label distribution, real county exposure, real landfall intensities,
NHC-sized forecast errors) and ran the whole experiment **100 times per experiment** (the plan was 200; it was cut to fit the compute budget, see `DECISIONS.md` §9), each time on a freshly generated world.

## 2. Methods

### 2.1 The simulated world

Each world has a straight coastline, about 2,850 counties on a 40 km grid with exposure resampled from the 1,677 real counties,
and 46 storms (15 or 30 in the scarcity experiments). For a county at along-track distance $a$ and signed cross-track distance $d$
(positive = right of the storm's motion):

**Inland wind decay** (Kaplan–DeMaria), with $V_b = 26.7$ kt, $k = 0.095\ \text{h}^{-1}$ and travel time $t = \max(a,0)/\text{speed}$:
$$V_{\text{near}} = V_b + (V_0 - V_b)\,e^{-k t}.$$

**Wind at the county** (modified Rankine vortex). $r = |d|$, RMW is the radius of maximum wind, and the exponent $x$ is chosen so that the wind equals 34 kt at the
34-kt radius $R_{34}$:
$$W(r) = \begin{cases} V_{\text{near}}\, r/\text{RMW}, & r < \text{RMW} \\ V_{\text{near}}\,(\text{RMW}/r)^{x}, & r \ge \text{RMW} \end{cases}
\quad + \; 0.4\cdot\text{speed}_{\text{kt}}\cdot \text{clip}\!\left(\tfrac{d}{\max(|d|,\text{RMW})},-1,1\right).$$

**True outage process.** The models never see this. Exposure enters through z-scores of population density, tree canopy and
hardening ($-\log$ SAIDI):
$$h = \left(\tfrac{(W-20)_+}{45}\right)^{2.5},\qquad
M = \exp(0.45 z_{\text{pop}} + 0.55 z_{\text{tree}} - 0.45 z_{\text{hard}} + 0.30 z_{\text{tree}}\mathbf 1[W>64]),$$
$$\lambda = u_s\, M\,(1.2h + 0.03),\qquad y = 1 - e^{-\lambda\varepsilon},\ \ \varepsilon\sim\text{Gamma}(0.9,\ 1/0.9),$$
with $y = 0$ with probability $p_0 = 0.12\,e^{-20(1-e^{-\lambda})}$. The **storm effect** $u_s \sim \text{LogNormal}(0, 1.02)$ is shared by all of a
storm's counties. It stands for everything the wind forecast misses (rain, surge, soaked soil, utility response), and it is why the
storm is the independent unit. The noise-free truth used by `mae_truth` is
$$\mathbb E[y \mid \text{hazard}, \text{exposure}, u_s] = (1-p_0)\left(1 - (1+\lambda/0.9)^{-0.9}\right).$$
The simulated labels match the real ones closely: mean 0.117 vs 0.118, $P(y>0.2)$ 0.170 vs 0.165, $P(y\ge 0.5)$ 0.067 vs 0.072.

### 2.2 Forecast errors

Each storm gets 5 advisories, at 72, 60, 48, 36 and 24 h before landfall. Each advisory's track is the true track shifted along and across
the motion, rotated by a heading error, and given intensity and size errors. Errors are AR(1) across advisories on the standardised scale,
then scaled by each lead's σ:
$$\tilde e_k = 0.7\,\tilde e_{k-1} + \sqrt{1-0.7^2}\;z_k,\qquad z_k\sim N(0,1),\qquad e_k = \sigma_k\,\tilde e_k .$$
The along- and cross-track errors each have $\sigma_k = \bar e_k/\sqrt{\pi/2}$, so the mean radial error $\bar e_k$ is
**120 / 100 / 80 / 60 / 40 nmi** at 72 / 60 / 48 / 36 / 24 h. That is about 20% worse than NHC's actual errors for our storms (99 / 80 / 63 / 48 / 34 nmi).
The intensity error σ is 14 → 10.5 kt, from Mark's fit to NHC errors. The models see 6 forecast features per advisory: signed and absolute
distance to the forecast track, along-track distance, forecast near-county intensity, forecast county wind, and forecast $R_{34}$. They also see 3 exposure z-scores.

### 2.3 The synthetic-data methods

All synthetic data is built **inside each cross-validation fold from that fold's training storms only**. The `ratio` is the number of synthetic units
divided by the number of real training units.

| | method | group | in one sentence |
|---|---|---|---|
| M1 | baseline | — | real data only |
| M1′ | baseline (compute-matched) | — | real data only, trained as long as pretrain + fine-tune (control for M3/M4) |
| M2 | perturb | adds info | jitter each real forecast with a fresh error draw, keep the real label |
| M2b | redraw | adds info | draw a brand-new forecast around the true (best) track, keep the real label |
| M3 | physics | adds info | fake storms on the real county map, labelled by a wind-fragility curve; pretrain, then fine-tune on real |
| M4 | recycled | recycles | **the same fake storms as M3**, labelled by XGBoost trained on the real rows; pretrain, then fine-tune |
| M5 | copula | recycles | Gaussian copula fitted to the real training rows |
| M6 | SMOTE | tail extra | interpolate between severe (y ≥ 0.5) training rows |

**M2 perturb vs M2b redraw.** Both make a new plausible forecast of a real storm whose outcome we know. Perturb adds new error on top of the
real error, so the training forecasts become noisier than real ones: their error variance doubles. Redraw starts from the true track, so its forecasts are
exactly as noisy as real ones. In practice, the "true track" is the HURDAT2 best track, which exists for every past storm.

**M3 fragility curve** (HAZUS-style lognormal; an engineering prior, deliberately not fit to the outage labels):
$$P(\text{damage}\mid W) = \Phi\!\left(\frac{\ln W - \ln\theta_c}{\beta}\right),\quad \theta = 65\text{ kt},\ \beta = 0.45,\quad
\theta_c = \theta\,e^{-(0.12 z_{\text{pop}} + 0.15 z_{\text{tree}} - 0.12 z_{\text{hard}})}.$$
The label is $0.95P + 0.01$. To test what happens when the physics is wrong, we also make the curve 30% flatter ($\beta/0.7$) or 30% steeper ($\beta/1.3$).

**M4 recycled.** Same synthetic storms as M3. The label is $\hat f(x) + r^*$, where $\hat f$ is an XGBoost model fit to the fold's real rows and $r^*$ is a residual
resampled from its own training fit. M3 and M4 therefore differ **only** in where the labels come from, which makes M3 vs M4 the cleanest test of the question.

**M5 Gaussian copula.** Map each of the 34 columns (30 advisory features, 3 exposure, $y$) to normal scores
$g_j = \Phi^{-1}\!\big((\text{rank}_j - 0.5)/n\big)$ and estimate their correlation $C$. Then sample $g^* \sim N(0, C)$ and map each column back through
its empirical quantile function, $x_j^* = \hat F_j^{-1}(\Phi(g_j^*))$. This keeps every marginal distribution, including the pile-up of zeros, and every pairwise
rank correlation, but nothing else. We wrote our own copula because SDV/CTGAN were not installed.

**M6 SMOTE.** For a random severe row $x_i$ and one of its 5 nearest severe neighbours $x_j$: $x^* = x_i + \lambda(x_j - x_i)$ with $\lambda\sim U(0,1)$.
The label is interpolated the same way.

### 2.4 Loss and models

Every model minimises Cole's asymmetric loss, which charges under-prediction twice as much as over-prediction:
$$L(y,\hat y) = \alpha^{\mathbf 1[\hat y < y]}\,(\hat y - y)^2,\qquad \alpha = 2.$$
Minimising its expected value gives the **τ-expectile** of $y$ with $\tau = \alpha/(1+\alpha) = 2/3$. In plain terms, the model aims a bit above the average outcome,
because missing a bad county is worse than over-preparing for a mild one.

- **Ridge (expectile ridge).** A linear model on a hand-built basis of wind, distance and exposure terms. It is fit by iteratively reweighted least squares,
  $\hat\beta = \arg\min_\beta \sum_i w_i (y_i - b_i^\top\beta)^2 + \lambda\|\beta\|^2$, with $w_i = 2$ where the fit under-predicts and 1 otherwise, and $\lambda = 1$.
  For pretraining we shrink toward the pretrained coefficients, $\lambda\|\beta - \beta_{\text{pre}}\|^2$ with $\lambda = 0.1n$.
- **XGBoost.** Gradient-boosted trees (200 rounds, depth 4) with the asymmetric loss as a custom objective (gradient $2w(\hat y - y)$, Hessian $2w$).
  Pretraining means 200 rounds on synthetic data, then 100 more on real data.
- **GRU.** A small recurrent network (hidden size 24) that reads the advisories in order. It is causal: its prediction at 48 h only uses the 72, 60 and 48 h advisories.

Ridge and XGBoost use one model for all leads, with lead as a feature. Every model trains for the same number of steps whatever the amount of data,
and no hyperparameters are tuned.

### 2.5 Experimental design

Each Monte Carlo seed:
1. Generates a new world.
2. Bootstraps its storms with replacement, so on average about 29 of 46 storms are distinct.
3. Runs **grouped 5-fold cross-validation by storm**: all copies of a storm sit in the same fold, so the model is always tested on storms it has never seen.
4. Builds every synthetic set from the training folds only.
5. Scores the pooled out-of-fold predictions at leads 72, 48 and 24 h.

Experiments:

| experiment | storms | models | ratios |
|---|---|---|---|
| main | 46 | ridge, xgb | 0.5, 1, 2, 5, 10 (+ physics flat/steep at 1, 5) |
| main_gru | 46 | gru | 1, 5 |
| scarce30 | 30 | ridge, xgb | 1, 5 |
| scarce15 | 15 | ridge, xgb | 1, 5 |

`main` and `main_gru` share their worlds seed by seed, so the GRU can be compared to ridge and XGBoost on the same draws. The scarcity worlds are independent.

### 2.6 Metrics

All metrics are computed on real held-out counties only. $\hat y$ is the prediction and $y$ the observed share.

- **Asymmetric loss** (primary): $\overline{L} = \frac1N\sum_i L(y_i,\hat y_i)$. Lower is better.
- **MAE** $= \frac1N\sum|\hat y_i - y_i|$ and **RMSE** $= \sqrt{\frac1N\sum(\hat y_i - y_i)^2}$.
  **MAE vs truth** $= \frac1N\sum|\hat y_i - \mathbb E[y_i\mid\cdot]|$ measures error against the noise-free truth, which strips out the luck of the outage draw.
- **Spearman ρ**: the correlation of ranks. `rho_storm` is the average over storms of the within-storm Spearman, i.e. how well the model orders
  counties *inside* a storm, which is what a utility needs to decide where to send crews first.
- **Recall / precision**. "Severe" means $y \ge 0.5$, flagged when $\hat y \ge 0.5$. A second version uses the true top decile of $y$ vs the predicted top decile of $\hat y$.
  Recall = share of truly severe counties that were flagged; precision = share of flagged counties that were truly severe.
- **ECE** (expected calibration error): split $\hat y$ into 10 equal-width bins, $\text{ECE} = \sum_b \frac{n_b}{N}\,|\bar{\hat y}_b - \bar y_b|$.
  0 means "when the model says 30%, 30% happens on average".

### 2.7 Statistical tests

The formulas below match the `STATS_NOTES` docstring at the top of [`stats.py`](stats.py), which is the authoritative version.

For a condition and a metric, let $d_s = m_s(\text{cond}) - m_s(\text{baseline})$ be the paired difference on seed $s = 1,\dots,S$. Both conditions are scored
on the same world and the same folds. Let $\bar d$ and $s_d$ be the mean and standard deviation of the $d_s$. Two intervals are reported:
- the **percentile interval** (2.5% and 97.5% of the $d_s$), which shows how much the effect varies from world to world;
- the **confidence interval of the mean**, $\bar d \pm t_{0.975,S-1}\,s_d/\sqrt S$, which shows how precisely we know the average effect.

- **Paired t-test**: $t = \bar d/(s_d/\sqrt S)$ on $S-1$ degrees of freedom. It assumes the mean is a good summary, which can fail when the $d_s$ have heavy tails.
- **Wilcoxon signed-rank test**: rank $|d_s|$, then sum the ranks of the positive $d_s$. It tests whether improvements are systematically larger than losses, without assuming normality,
  and is robust to a few extreme seeds.
- **Cohen's $d_z$** $= \bar d/s_d$: the effect size in units of seed-to-seed spread.
- **Cliff's δ** (unpaired): $\delta = P(X_{\text{cond}} > X_{\text{base}}) - P(X_{\text{cond}} < X_{\text{base}})$ over all $S^2$ pairs of seeds, sign-flipped for
  lower-is-better metrics so that $\delta > 0$ always means "the condition is better". It runs from −1 to +1. The paired analogue,
  $\frac1S\sum_s \text{sign}(\text{improvement}_s)$, is reported as `sign_delta`.
- **Holm–Bonferroni**: within one experiment, one metric and one test, sort the $m$ p-values $p_{(1)}\le\dots\le p_{(m)}$ and set
  $p^{\text{Holm}}_{(i)} = \max_{j\le i}\min\{1,(m-j+1)\,p_{(j)}\}$. This controls the chance of *any* false positive across the family.
- **Storm-level hierarchical bootstrap**: take the per-storm asymmetric-loss difference $d_{sj}$ for storm instance $j$ of seed $s$, weighted by its county
  count $w_{sj}$. Each replicate resamples seeds with replacement, then storm instances within each drawn seed, and computes
  $\theta^* = \sum C\,w\,d / \sum C\,w$, where $C$ counts how often each storm was drawn.
  - 2,000 replicates give a 95% percentile interval, and $p = \min\{1,\ 2\min(P^*(\theta^*\le 0), P^*(\theta^*\ge 0))\}$.
  - The same resamples are reused for every condition (common random numbers).
  - It reflects both sources of noise: which world we drew and which storms were in it.
- **Diebold–Mariano test**, on per-storm loss differences $d_{sj} = L_{sj}(\text{cond}) - L_{sj}(\text{baseline})$. Storms are cross-sectional, not a time series,
  so the variance uses lag 0 (no autocorrelation terms).
  - Per seed, with $J$ storm instances: $\text{DM}_s = \sqrt{(J-1)/J}\;\bar d_s/\sqrt{\widehat{\text{Var}}(d_s)/J}$ (Harvey–Leybourne–Newbold correction) against $t_{J-1}$.
    We report the share of seeds that reject at 5% in each direction.
  - Pooled across $G$ seeds with a seed-clustered variance: $V = \frac{G}{G-1}\sum_s\big(\sum_j (d_{sj}-\bar d)\big)^2/n_{\text{tot}}^2$ and $\text{DM} = \bar d/\sqrt V$, against $t_{G-1}$.
- **Friedman test + Nemenyi post-hoc**: at a fixed ratio, rank the $k$ conditions within each seed (seeds are the "blocks") and let $R_j$ be the average rank of condition $j$ over $N$ seeds.
  $$\chi^2_F = \frac{12N}{k(k+1)}\left[\sum_j R_j^2 - \frac{k(k+1)^2}{4}\right].$$
  The statistic is tie-corrected. We also report the Iman–Davenport version $F = (N-1)\chi^2_F/(N(k-1)-\chi^2_F)$. Two conditions differ significantly if their average ranks
  differ by more than the **critical difference** $\text{CD} = q_\alpha\sqrt{k(k+1)/(6N)}$, with $q_\alpha$ the 95% studentized-range quantile (k, ∞) divided by $\sqrt 2$.
  The conditions are baseline, baseline_long and every method at ratio 1 or 5. The physics flat/steep variants are covered in §3.7 instead.
- **The key contrast** (adds information vs recycles), per seed, with gain $g_{m,s} = \text{asym}_s(\text{baseline}) - \text{asym}_s(m)$:
  $$C_s = \tfrac13\big(g_{\text{perturb}} + g_{\text{redraw}} + g_{\text{physics}}\big) - \tfrac12\big(g_{\text{recycled}} + g_{\text{copula}}\big).$$
  We report its mean, 95% interval, t-test, Wilcoxon, $d_z$ and Holm p. We also report the best-of-each-group version and each pair, with physics vs recycled first.
- **Scarcity**: the gain at 15 storms vs 46 storms comes from independent worlds, so it is compared with Welch's t-test and the Mann–Whitney U test.
- **Fidelity** (how realistic the synthetic data looks):
  - The two-sample Kolmogorov–Smirnov statistic $\sup_x|\hat F_{\text{real}}(x) - \hat F_{\text{syn}}(x)|$ per feature.
  - The correlation-matrix distance $\|C_{\text{real}} - C_{\text{syn}}\|_F/\|C_{\text{real}}\|_F$.
  - The **propensity AUC**: train a logistic classifier to tell real rows from synthetic rows. An AUC of 0.5 means it cannot.
    **In this study it does not measure fidelity** (see §3.8). It mostly detects *which storm* a row came from, so KS and the correlation distance are the fidelity measures we use.
  - Fidelity is measured on fold 0, on synthetic data the size of the real training set.

## 3. Results

Completed seeds (worlds): main (ridge + XGBoost) 100 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=n_seeds -->;
main_gru (GRU) 50;
scarce30 48;
scarce15 48.
The plan was 200 per experiment. It was cut to 100 for main and about 50 for the GRU and scarcity runs, for time (DECISIONS.md §9 and Run log).

**How to read the figures.**
- **Bands and error bars** are 95% confidence intervals of the Monte Carlo *mean* ($\bar x \pm t\,s/\sqrt n$ over seeds). They do not show the spread across
  worlds, which is much wider and would hide every difference. The per-seed spread is shown in Figure 2 and in the tables' [2.5%, 97.5%] columns.
- **"Gain %"** in Figures 1b, 5, 6 and 7 is the paired relative gain $100\cdot(\text{M1} - \text{cond})/\text{M1}$ in asymmetric loss, computed per seed.
  Positive means the synthetic data helped. Δrho_storm is a plain difference. Figure 2 and the tables use absolute differences.
- **SMOTE (M6) is often off the chart.** Its asymmetric loss is 2–5× the baseline's, so where it would flatten every other method, the panel zooms in on the
  others and prints "M6 SMOTE off-scale: a to b" in the corner. It is never silently dropped.

### 3.1 Ratio sweep: does more synthetic data help?

![Metric vs synthetic ratio](figures/fig1_metric_vs_ratio.png)

![Asymmetric-loss gain vs ratio, by lead](figures/fig1b_metric_vs_ratio_by_lead.png)

<!-- table: results/tables/table_main_xgb_48.md -->

<!-- table: results/tables/table_main_ridge_48.md -->

<!-- table: results/tables/table_synthetic_sizes.md -->

**Information-adding methods keep improving as the ratio grows.** For XGBoost, redraw goes from
1.5% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=0.5 col='-100*mean/ref_mean' fmt=.1f --> at 0.5×
to 6.1% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=redraw ratio=10 col='-100*mean/ref_mean' fmt=.1f --> at 10×,
and physics from 2.7% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=physics ratio=0.5 col='-100*mean/ref_mean' fmt=.1f -->
to 4.7% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=physics ratio=10 col='-100*mean/ref_mean' fmt=.1f -->.
**The copula peaks and then fades.** For XGBoost it tops out at 5× (7.8% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col='-100*mean/ref_mean' fmt=.1f -->,
then 7.6% at 10× <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=10 col='-100*mean/ref_mean' fmt=.1f -->).
For ridge it is best at 0.5–1× (0.7–0.5% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=copula ratio=1 col='-100*mean/ref_mean' fmt=.1f -->)
and falls to about zero by 10× (-0.5% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=copula ratio=10 col='-100*mean/ref_mean' fmt=.1f -->):
the more copula rows there are, the more ridge fits the copula's smoothed version of the data instead of the real data.
**Physics pretraining with ridge is flat across ratios** (about 1.2% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=physics ratio=5 col='-100*mean/ref_mean' fmt=.1f --> at every ratio),
because the fine-tuning prior has a fixed weight, so a bigger pretraining set barely changes the result. SMOTE gets worse with every step up in ratio.
**GRU (50 worlds, ratios 1× and 5×):** the GRU gains the most from synthetic data, because the real-only GRU is the weakest baseline
(asym 0.075 vs 0.067 for XGBoost). At 5×, redraw cuts its loss by 11.6% (94% of worlds), copula by 11.2%, physics by 10.6% (94%), perturb by 9.0% and recycled by 8.4%;
all Holm p < 1e-6. Physics still beats recycled on the same storms (+0.0017, Holm p = 0.048). As for XGBoost, the copula and perturbation lower severe recall
(copula −8.1 points, perturb −3.3, redraw −3.0), while physics leaves it unchanged (−0.3, n.s.). The compute-matched GRU control is again worse than baseline (+0.0015).

<!-- table: results/tables/table_gru.md -->

### 3.2 Monte Carlo distributions

How the per-seed difference from the baseline is spread across the 100 worlds. A method can win on average and still lose in many worlds.

![Per-seed difference vs baseline](figures/fig2_mc_distributions.png)

**Physics is the most consistent winner.** With ridge it beats the baseline in 90% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=physics ratio=5 col=pct_improved fmt=.0f -->
of worlds at 5×, and with XGBoost in 91% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=physics ratio=5 col=pct_improved fmt=.0f -->.
The copula with XGBoost is nearly as consistent (83% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=copula ratio=5 col=pct_improved fmt=.0f -->).
Recycled with ridge improves in 80% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=pct_improved fmt=.0f -->
of worlds, but it has the heaviest tail of any method (skew −7.0 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=skew fmt=.1f -->,
excess kurtosis 60 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=ridge lead=48 cond=recycled ratio=5 col=exkurt fmt=.0f -->):
it helps a little almost everywhere and hurts a lot in a few worlds.
SMOTE improves in 0% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=smote ratio=5 col=pct_improved fmt=.0f --> of worlds.
The compute-matched control M1′ (XGBoost trained longer on real data only) is *worse* than the baseline in 98% of worlds
(improved in 3% <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=asym model=xgb lead=48 cond=baseline_long ratio=0 col=pct_improved fmt=.0f -->).
So the pretraining gains are not just extra training. Against M1′, XGBoost physics gains even more:
−0.0044 <!-- src: paired_vs_baseline.csv exp=main reference=baseline_long metric=asym model=xgb lead=48 cond=physics ratio=5 col=mean fmt=.4f -->,
Holm p = 1e-27 <!-- src: paired_vs_baseline.csv exp=main reference=baseline_long metric=asym model=xgb lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->.

### 3.3 The key question: adds information vs recycles

<!-- table: results/tables/table_tests.md -->

**Physics vs recycled (same storms, different labels)** and **adds-info vs recycles (group means)**. Lead 48 h, ratio 5×. Contrast > 0 means the
information side helped more. Each cell: mean [95% CI], Holm p.

| Metric | Model | Physics − recycled | Adds info − recycles (group) |
|---|---|---|---|
| asym | XGBoost | +0.0016 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0010, 0.0021] <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_hi fmt=.4f -->, p = 0.003 | +0.0000 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [−0.0004, 0.0005] <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_hi fmt=.4f -->, p = 1 <!-- src: info_vs_recycle.csv exp=main metric=asym model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |
| asym | ridge | +0.0002 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0001, 0.0003], p = 2e-05 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0005 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [0.0003, 0.0006] <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=ci_lo fmt=.4f --><!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=ci_hi fmt=.4f -->, p = 1e-05 <!-- src: info_vs_recycle.csv exp=main metric=asym model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.1g --> |
| rho_storm | XGBoost | +0.007 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.3f --> [0.005, 0.009] <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_lo fmt=.3f --><!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=ci_hi fmt=.3f -->, p = 6e-07 | −0.009 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.3f --> [−0.011, −0.008] <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_lo fmt=.3f --><!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=ci_hi fmt=.3f -->, p = 4e-20 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.1g --> |
| rho_storm | ridge | −0.003 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.3f --> [−0.003, −0.002], p = 2e-19 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | -0.0000 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [−0.0005, 0.0014], p = 1 <!-- src: info_vs_recycle.csv exp=main metric=rho_storm model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |
| mae_truth | XGBoost | +0.0019 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0011, 0.0031], p = 4e-05 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0013 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [0.0003, 0.0027], p = 0.06 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=xgb lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |
| mae_truth | ridge | +0.0004 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=mean fmt=+.4f --> [0.0002, 0.0005], p = 3e-09 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='pair: physics - recycled' col=t_p_holm fmt=.1g --> | +0.0008 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=mean fmt=+.4f --> [0.0001, 0.0012], p = 0.0025 <!-- src: info_vs_recycle.csv exp=main metric=mae_truth model=ridge lead=48 ratio=5 comparison='group: info - recycle' col=t_p_holm fmt=.2g --> |

**How to read it.**
- **Holding the synthetic storms fixed, physics labels beat model-fitted labels on loss and on distance to the truth, for both models.** That is the clean answer
  to the study's question, and it holds at every ratio from 0.5× to 10× (all Holm p < 0.05 for asym).
- **The group contrast is weaker, and for XGBoost it reverses on ranking**, because the copula is unusually good for XGBoost. It improves XGBoost's loss and ranking
  (ρ +0.032 vs baseline <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=rho_storm model=xgb lead=48 cond=copula ratio=5 col=mean fmt=+.3f -->)
  without moving its predictions closer to the truth. Our reading is that 46 storms make XGBoost overfit, and copula rows smooth it, which is a regularisation effect.
  A tuned XGBoost (shallower trees, stronger regularisation) might get the same gain with no synthetic data; we did not test this.
- On mae_truth the group contrast points the same way as the pair (information helps). It survives Holm for ridge (p = 0.0025) but not for XGBoost (p = 0.06).

### 3.4 Statistical tests and where they disagree

![Critical-difference diagram](figures/fig3_cd_diagram.png)

**How to read the CD diagram.** Conditions further left have better average ranks across seeds. Conditions joined by a thick bar are not significantly
different (their ranks are within one critical difference).

**Why the tests can disagree** (see `results/stats/test_disagreement.csv`):
- **t-test vs Wilcoxon.** The t-test looks at the *mean* difference; the Wilcoxon looks at whether wins outnumber and outweigh losses. When a method causes a large
  improvement in a few worlds and a small loss in most, the per-seed differences have a heavy tail. The mean can then be significantly positive (t-test rejects)
  while most seeds got worse (Wilcoxon does not reject, or rejects the other way). The skewness, kurtosis and "% of seeds improved" columns show when this is happening.
- **Seed-level tests vs the storm bootstrap and Diebold–Mariano.** The paired t-test treats each world's pooled score as one number. The storm bootstrap and the pooled
  DM test also account for which storms happened to be drawn. Counties within a storm are correlated through the storm effect, so these intervals are usually
  **wider**, and a difference that clears the t-test can fail them. When they disagree, we trust the wider interval.

1. **Wilcoxon rejects but the t-test does not.** This is the common pattern here and the reverse of the textbook example:
   50 <!-- src: test_disagreement.csv kind=t_vs_wilcoxon t_sig=False col=mean agg=count fmt=.0f --> of the
   62 <!-- src: test_disagreement.csv kind=t_vs_wilcoxon col=mean agg=count fmt=.0f --> t-vs-Wilcoxon disagreements go this way, most of them for recycled (M4) and perturb (M2) with ridge.
   Example: ridge + recycled at 0.5× improves the loss in 76% of worlds, but its per-seed differences have skew −6.8 and excess kurtosis 57. The t-test gives p = 0.09, the Wilcoxon p = 2e-05.
   A few worlds where the method hurts badly inflate the standard deviation, so the t-test loses power, while the rank test sees that most worlds improved.
   **Meaning:** "helps a little in most worlds, occasionally hurts a lot." For a utility that is a real risk, not a statistical nuisance.
2. **The t-test rejects but Wilcoxon does not** in 12 <!-- src: test_disagreement.csv kind=t_vs_wilcoxon t_sig=True col=mean agg=count fmt=.0f --> cases.
   These are mostly small shifts in secondary metrics (ECE, recall, RMSE), where the mean moves but the sign is inconsistent (55–70% of worlds improved).
   None of them affects a headline claim.
3. **The storm bootstrap or Diebold–Mariano disagrees with the t-test** in only
   14 cases (6 with the storm bootstrap, 8 with the pooled DM test), all of them small effects, mostly at 0.5×.
   Example: XGBoost + perturb at 0.5× has t p = 0.04 but storm bootstrap p = 0.08. Resampling storms adds the storm-to-storm variation that the seed-level t-test
   ignores, so the interval widens and the weakest effects stop being significant. **At 5× every headline effect passes all five tests.** Examples: XGBoost physics,
   storm bootstrap CI [−0.0036, −0.0024] <!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=physics ratio=5 col=boot_lo fmt=.4f --><!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=physics ratio=5 col=boot_hi fmt=.4f -->,
   pooled DM p < 5e-23 <!-- src: diebold_mariano.csv exp=main reference=baseline model=xgb lead=48 cond=physics ratio=5 col=pooled_p fmt=.1g -->;
   XGBoost copula, storm bootstrap CI [−0.0065, −0.0038] <!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=copula ratio=5 col=boot_lo fmt=.4f --><!-- src: storm_bootstrap.csv exp=main reference=baseline model=xgb lead=48 cond=copula ratio=5 col=boot_hi fmt=.4f -->.
   The Friedman test rejects "all conditions equal" for every model (χ² = 414, p ≈ 1e-55 for XGBoost at 5× <!-- src: friedman_ranks.csv exp=main model=xgb lead=48 ratio=5 metric=asym cond=baseline col=chi2 fmt=.0f -->).
   Nemenyi (CD = 1.05 <!-- src: friedman_ranks.csv exp=main model=xgb lead=48 ratio=5 metric=asym cond=baseline col=CD fmt=.2f -->)
   separates baseline, SMOTE and M1′ from the synthetic methods, but **not** the information-adding methods from each other, and not copula from them for XGBoost.
   Pairwise *rank* tests are coarser than the paired mean tests above. That is why the CD diagram cannot separate physics from recycled even though the paired contrast can.

### 3.5 Calibration

![Reliability curves](figures/fig4_calibration.png)

Under the α = 2 loss we *expect* every model's curve to sit slightly **below** the diagonal (observed share below predicted: it predicts a bit more than happens),
because it is aiming at the 2/3-expectile, not the mean. What matters is whether a synthetic method makes this worse or better than the baseline. SMOTE, which floods
training with severe rows, is the method most likely to push predictions up.

**Read ECE with care.** ECE measures distance from the *mean* outcome, but these models deliberately aim at the 2/3-expectile. A model
that hit its own target perfectly would still have ECE > 0 and still sit below the diagonal at high $\hat y$. So ECE is only useful for
**comparing methods with each other**, not as an absolute grade. A lower ECE than the baseline can even mean a method has drifted toward the mean,
which, under this loss, is a step away from what we asked for.

ECE at 5×, lead 48 h. Lower is closer to the mean outcome; read with the caution above.
- **XGBoost:** baseline 0.050 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=physics ratio=5 col=ref_mean fmt=.3f -->.
  Physics 0.047 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=physics ratio=5 col=cond_mean fmt=.3f -->
  (Holm p = 0.0001 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->).
  Redraw 0.045 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=redraw ratio=5 col=cond_mean fmt=.3f -->,
  perturb 0.046 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=perturb ratio=5 col=cond_mean fmt=.3f -->,
  copula 0.046 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=copula ratio=5 col=cond_mean fmt=.3f -->
  and recycled 0.049 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=recycled ratio=5 col=cond_mean fmt=.3f -->
  are not significantly different after Holm.
  SMOTE: 0.22 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=xgb lead=48 cond=smote ratio=5 col=cond_mean fmt=.2f -->, more than 4× worse.
- **Ridge:** baseline 0.052 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=physics ratio=5 col=ref_mean fmt=.3f -->.
  Physics 0.050 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=physics ratio=5 col=cond_mean fmt=.3f -->
  (Holm p = 2e-07 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=physics ratio=5 col=t_p_holm fmt=.1g -->).
  The others are within ±0.001 and not significant.
  SMOTE: 0.42 <!-- src: paired_vs_baseline.csv exp=main reference=baseline metric=ece model=ridge lead=48 cond=smote ratio=5 col=cond_mean fmt=.2f -->.
- **In short:** apart from SMOTE, no method damages calibration, and physics improves it slightly for both models. SMOTE's predictions sit far below the diagonal
  (it predicts much more outage than happens), which matches its mean prediction of 0.33 vs a mean outcome of 0.12 for XGBoost.

### 3.6 Scarcity: does synthetic data help more when real storms are few?

![Gain vs number of real storms](figures/fig5_gain_vs_storms.png)

<!-- table: results/tables/table_scarcity.md -->

XGBoost, lead 48 h, 5× (asym gain = baseline − cond, > 0 helps; 48 worlds at 15 and 30 storms, 100 at 46):

| Method | 15 storms | 30 storms | 46 storms | 15 vs 46: Welch p / MW p |
|---|---|---|---|---|
| M3 physics | 0.0031 | 0.0032 | 0.0030 | 0.83 / 0.35 |
| M2b redraw | 0.0012 | 0.0036 | 0.0036 | 0.008 / 0.006 |
| M2 perturb | 0.0004 | 0.0026 | 0.0035 | 0.001 / 0.001 |
| M4 recycled | 0.0015 | 0.0019 | 0.0014 | 0.92 / 0.89 |
| M5 copula | 0.0042 | 0.0067 | 0.0052 | 0.46 / 0.27 |
| M6 SMOTE | −0.0313 | −0.0461 | −0.0592 | < 0.001 |

Ridge, same setting: physics 0.0015 / 0.0009 / 0.0007 (15 vs 46 Welch p = 0.03), redraw 0.0023 / 0.0013 / 0.0007 (p = 0.04), perturb 0.0016 / 0.0010 / 0.0007 (p = 0.11),
recycled 0.0010 / 0.0006 / 0.0006 (p = 0.23), copula 0.0004 / 0.0004 / −0.0001 (p = 0.32).

**Reading.** Physics pretraining delivers about the same absolute gain at any storm count for XGBoost, and a larger one for ridge, which is what we expect from data
that carries its own information. Forecast perturbation needs real storms to perturb, so with ~10 distinct storms its XGBoost gain nearly vanishes. The physics − recycled
pair stays positive at 15 storms (XGBoost +0.0016, Holm p = 0.16; ridge +0.0005, Holm p = 0.002), so the label-source effect is not an artefact of having many storms.
Baselines also differ by storm count (XGBoost asym 0.062 / 0.069 / 0.067), so absolute gains are compared, not percentages.

### 3.7 Physics misspecification

What if our fragility curve is wrong? We make it 30% flatter or steeper and repeat.

![Misspecified physics](figures/fig7_misspec.png)

**Yes: a 30% error in the fragility slope barely matters.** For XGBoost at 5×, the gain over the baseline is −0.0030 for the base curve
<!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_base - baseline' col=mean fmt=.4f -->, −0.0031 when it is 30% flatter
<!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_flat - baseline' col=mean fmt=.4f -->, and −0.0030 when it is 30% steeper
<!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_steep - baseline' col=mean fmt=.4f -->.
Flat vs base: −0.0001 <!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_flat - physics_base' col=mean fmt=.4f -->,
Holm p = 1 <!-- src: misspec.csv metric=asym model=xgb lead=48 ratio=5 comparison='physics_flat - physics_base' col=t_p_holm fmt=.2g -->.
For ridge the steeper curve is slightly worse than the base curve (0.00005 <!-- src: misspec.csv metric=asym model=ridge lead=48 ratio=5 comparison='physics_steep - physics_base' col=mean fmt=.5f -->,
Holm p = 3e-05 <!-- src: misspec.csv metric=asym model=ridge lead=48 ratio=5 comparison='physics_steep - physics_base' col=t_p_holm fmt=.1g -->),
but it still beats the baseline in 88% of worlds <!-- src: misspec.csv metric=asym model=ridge lead=48 ratio=5 comparison='physics_steep - baseline' col=pct_improved fmt=.0f -->.
**Why so robust:** fine-tuning on the real storms corrects much of the slope error, and the slope change keeps the median wind capacity fixed, so the curve still
puts damage at about the right wind speeds. This test does **not** cover a wrong *median*, such as assuming poles fail at 85 kt when the truth is 65 kt,
or missing drivers such as rain and surge. Those are the more likely real-world mistakes.

### 3.8 Fidelity vs gain: does realistic-looking synthetic data help more?

![Fidelity vs gain](figures/fig6_fidelity_vs_gain.png)

A common assumption is that the more realistic synthetic data looks, the more it helps. The copula is designed to reproduce the marginals and
correlations of the real rows, so it should score well on fidelity, yet it adds no new information. If the gain does not line up with fidelity,
that supports the study's main point: **what matters is information, not resemblance.**

**The discriminator test failed as a fidelity measure, and that is itself a finding.** "Can a classifier tell real from synthetic?" gave an AUC of about
0.99–1.0 even for **redraw**, which is generated from *exactly* the true forecast-error process and so should be indistinguishable (AUC ≈ 0.5). The reason
is that each storm gets one draw of forecast error, so a fold's ~20 real storms and their synthetic copies form separate, slightly shifted clusters. A flexible
classifier learns "this cluster is real, that one is synthetic" storm by storm. Each feature on its own gives an AUC of only 0.50–0.58. Splitting the
classifier's train/test by storm instead makes it overfit the training storms, and the AUC drops *below* 0.5. With data that come in a few large clusters,
row-level discriminators measure cluster identity, not realism. We therefore judge fidelity by KS and the correlation distance, and report the AUCs only with this caveat
(the AUC rows in `fidelity_vs_gain.csv` carry `caveat = storm-identity-confounded`).

**Fidelity predicts gain only weakly, and not consistently across models.** Across the 8 method means (XGBoost, 48 h, ratio-1 asym gain, SMOTE included), the Spearman ρ with gain is
−0.83 for ks_mean <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=spearman fmt=.2f -->
(p = 0.01 <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=spearman_p fmt=.2f -->),
−0.76 for corr_dist <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=corr_dist level=method_means col=spearman fmt=.2f -->
(p = 0.03 <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=corr_dist level=method_means col=spearman_p fmt=.2f -->),
and −0.40 for prop_auc <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=prop_auc level=method_means col=spearman fmt=.2f -->
(storm-identity-confounded). For ridge it is +0.24 for ks_mean <!-- src: fidelity_vs_gain.csv exp=main model=ridge leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=spearman fmt=.2f -->,
pointing the "wrong" way. Without SMOTE (7 methods), XGBoost's ρ is −0.75 for ks_mean (p = 0.05) and −0.64 for corr_dist (p = 0.12), while ridge's turns strongly *positive* (+0.86, p = 0.01): less realistic data helped ridge more. The Pearson correlations look strong (−0.93 for XGBoost ks_mean <!-- src: fidelity_vs_gain.csv exp=main model=xgb leads=48 gain_metric=asym fidelity=ks_mean level=method_means col=pearson fmt=.2f -->),
but they come almost entirely from SMOTE, which is both the least realistic method (ks_mean 0.27 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=smote col=ks_mean agg=mean fmt=.2f -->)
and the most harmful. **The decisive case is physics vs recycled.** They share the same synthetic storms, so their fidelity is nearly identical:
- KS 0.109 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=physics col=ks_mean agg=mean fmt=.3f --> vs 0.106 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=recycled col=ks_mean agg=mean fmt=.3f -->
- correlation distance 0.34 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=physics col=corr_dist agg=mean fmt=.2f --> vs 0.33 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=recycled col=corr_dist agg=mean fmt=.2f -->

Yet at ratio 1 physics gains 0.0020 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=physics col=gain agg=mean fmt=.4f -->
and recycled 0.0002 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=recycled col=gain agg=mean fmt=.4f -->.
The copula has by far the best fidelity (ks_mean 0.011 <!-- src: fidelity_gain_rows.csv exp=main model=xgb metric=asym leads=48 fid_method=copula col=ks_mean agg=mean fmt=.3f -->)
and the largest XGBoost gain, but as §3.3 shows, that gain does not bring predictions closer to the truth.
**Looking realistic is neither necessary (physics) nor sufficient (copula on the truth) for helping.**

### 3.9 Leakage and sanity checks

(Replace only the trailing comment.) Confirmed: maximum overlap 0 <!-- src: leakage.csv table=overlap exp=main col=max_overlap fmt=.0f -->
across 100 seeds <!-- src: leakage.csv table=overlap exp=main col=seeds_checked fmt=.0f --> × 5 folds = 500 folds <!-- src: leakage.csv table=overlap exp=main col=fold_rows fmt=.0f -->.
The smallest training fold had 19 distinct storms <!-- src: leakage.csv table=overlap exp=main col=min_train_storms fmt=.0f -->
and the smallest test fold had 4 <!-- src: leakage.csv table=overlap exp=main col=min_test_storms fmt=.0f -->.
All four experiments pass: max overlap 0 in main (100 seeds × 5 folds), main_gru (50 × 5), scarce30 (48 × 5) and scarce15 (48 × 5). The smallest training fold had 19 / 19 / 12 / 5 distinct storms respectively.
- **Test data is always real.** Test indices only ever point into the real table (`evaluate.check_test_is_real`).
- **Synthetic data comes from training storms only.** It is built per fold from training storms. The physics and recycled storm pool uses no outage labels.
- **Ridge compute control.** For ridge, M1′ equals M1 exactly, because closed-form ridge has no "longer training". Its tests are degenerate by design.
(Replace only the trailing comment.) **The baselines are plausible, and the simulated world is somewhat harder than the real one.**
- **Ranking skill.** Real-only XGBoost at 48 h has a pooled Spearman ρ of 0.34 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=rho_pooled_mean fmt=.2f -->
  (within-storm 0.44 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=rho_storm_mean fmt=.2f -->), vs 0.47 pooled on the real 2022–25 test storms (Cole's M2).
- **Skill falls with lead, as it should.** XGBoost within-storm ρ is 0.47 / 0.44 / 0.42 at 24 / 48 / 72 h
  (<!-- src: summary.csv exp=main model=xgb lead=24 cond=baseline col=rho_storm_mean fmt=.2f --><!-- src: summary.csv exp=main model=xgb lead=72 cond=baseline col=rho_storm_mean fmt=.2f -->),
  and its asymmetric loss is 0.063 / 0.067 / 0.071 (<!-- src: summary.csv exp=main model=xgb lead=24 cond=baseline col=asym_mean fmt=.3f --><!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=asym_mean fmt=.3f --><!-- src: summary.csv exp=main model=xgb lead=72 cond=baseline col=asym_mean fmt=.3f -->).
- **Why it is harder than real:** the track errors follow the brief (40/80/120 nmi, about 20% larger than real NHC errors), and the unobserved storm effect is large.
- **Ridge beats XGBoost in this world.** Asym at 48 h is 0.062 <!-- src: summary.csv exp=main model=ridge lead=48 cond=baseline col=asym_mean fmt=.3f -->
  vs 0.069, and within-storm ρ 0.47 <!-- src: summary.csv exp=main model=ridge lead=48 cond=baseline col=rho_storm_mean fmt=.2f --> vs 0.44.
  The simulated truth is smooth in wind and distance, which ridge's polynomial basis captures with little data, while XGBoost has to learn the curve from ~30 storms.
  We have no real-data ridge to compare with, so treat this as a property of the simulator.
- **The upward lean is as intended.** Mean predicted share is 0.15 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=mean_pred_mean fmt=.2f --> vs a mean
  outcome of 0.12 <!-- src: summary.csv exp=main model=xgb lead=48 cond=baseline col=mean_y_mean fmt=.2f -->, which is what the α = 2 loss is designed to do.

## 4. Limitations

- **We built the truth.** Physics pretraining (M3) can only help as much as our fragility curve resembles our own outage process. Both rise
  smoothly with wind, so some resemblance is built in. Real outages also depend on rain, surge, vegetation management and utility practice,
  so the real gain could be smaller. The ±30% slope test changes only the slope of the curve, not its shape or its median. The gain survived it
  (XGBoost Δasym −0.0031 flat / −0.0030 steep / −0.0030 base at 5×) <!-- src: paired_vs_baseline.csv, exp=main, reference=baseline, metric=asym, model=xgb, lead=48, ratio=5, cond in {physics, physics_flat, physics_steep}, col=mean -->,
  but a wrong *shape* (for example, damage driven by rain rather than wind) was never tested.
- **"Statistically real" means real in the simulator.** With 100 independent simulated worlds, gains of 0.1% are significant. A single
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
  both the least faithful and the most harmful method. With SMOTE included, XGBoost's rank correlation is significant (Spearman −0.83 for KS, p = 0.01); without SMOTE it is −0.75 (p = 0.05) for XGBoost and +0.86 (p = 0.01, the opposite sign) for ridge
  <!-- src: fidelity_vs_gain.csv, exp=main, model=xgb, leads=48, level=method_means -->. The discriminator AUC is confounded by storm identity (§3.8).
- **The compute-matched control is conservative for XGBoost.** 300 boosting rounds on real data alone is *worse* than 200 (Δasym +0.0014) <!-- src: paired_vs_baseline.csv, cond=baseline_long, xgb, lead=48 -->,
  so the pretraining gains are measured against a slightly overfit control. Against the plain baseline, the physics gain is −0.0030.
- **No real-data arm.** We never checked the ranking of methods on the real 46 storms.
- **5-fold, not leave-one-storm-out.** Training sets hold about 80% of the storms, so absolute skill is somewhat pessimistic. The comparisons between methods are still fair.
- **Fixed hyperparameters and equal training steps.** A method that would work after tuning (for example, more boosting rounds at ratio 10) is not credited.
- **The GRU only runs at ratios 1 and 5**, and the scarcity experiments only use ridge and XGBoost. The GRU's ranking of methods matches XGBoost's (redraw ≈ copula ≈ physics > perturb > recycled ≫ SMOTE), with larger gains because its real-only baseline is weaker.
- **Bootstrap duplicates.** Each world has about 29 distinct storms out of 46. Duplicated storms count twice in scoring.
- **Copula, not CTGAN.** A deep generative model might reproduce the data better. It would still only recycle the training rows.
- **Track error is about 20% more pessimistic than NHC's real errors for our storms.** M2/M2b gains grow with lead time (XGBoost Δasym
  −0.0029 at 24 h → −0.0045 at 72 h for perturb) <!-- src: paired_vs_baseline.csv, cond=perturb, xgb, ratio=5, leads 24/72 -->, so with real, smaller errors they would likely be smaller.
- **Single idealised coastline.** No peninsulas, bays or storms tracking along the coast.
- **Fidelity is measured on fold 0 only**, at ratio 1.
- **Simulated worlds are about 20% smaller** than the real data (about 8,300 vs 10,567 county-storms) and have slightly more exact zeros.

## 5. What I'd tell the team

Based on 100 simulated worlds (50 for the GRU, 48 for the scarcity runs). The direction of every result below is stable across seeds. The real-world size of the gains is not known (§4).

1. **Everyone: drop SMOTE, and use physics pretraining as the one synthetic method worth building.**
   - SMOTE on severe counties triples ridge's loss and nearly doubles XGBoost's (Δasym +0.18 / +0.06 at 5×, worse in 100% of worlds)
     <!-- src: paired_vs_baseline.csv, cond=smote, ratio=5, lead=48 -->. Oversampling the tail teaches the model that severe outages are common.
     Use the asymmetric loss (α) to target the tail instead.
   - M3 physics pretraining is the only method that, for XGBoost, lowers the loss (−0.0030, −4.5%, 91% of worlds; storm bootstrap CI −0.0036 to −0.0024)
     <!-- src: paired_vs_baseline.csv + storm_bootstrap.csv, cond=physics, xgb, ratio=5, lead=48 -->, raises within-storm ρ (+0.021),
     raises severe recall (+1.1 points), beats the compute-matched control (−0.0044), and is insensitive to a ±30% wrong fragility slope (§3.7).
   - **The clean test of "real information vs recycling" favours information.** M3 and M4 use the *same* synthetic storms, and only the label source differs.
     Physics labels lower the asymmetric loss more than labels from a model fit to the real data, at every ratio for both models (XGBoost +0.0017 at 5×, Holm p = 0.003;
     ridge +0.0002, Holm p = 0.017). For XGBoost they also rank counties better (ρ +0.008). For ridge, ranking goes the other way (ρ −0.003). The reason isn't tested; a likely one is that ridge's fixed basis gets little out of the physics prior's shape
     <!-- src: info_vs_recycle.csv, comparison='pair: physics - recycled', lead=48, ratio=5, metrics asym and rho_storm -->.
   - **The group-level answer is mixed, and we should say so.** For ridge, "adds information" beats "recycles" (+0.0004 asym at 5×, Holm p = 0.018).
     For XGBoost it does not: the Gaussian copula gives XGBoost the largest loss and ρ gains (−0.0052, ρ +0.032). It does this by smoothing, at the cost of severe recall (−5 points)
     <!-- src: info_vs_recycle.csv, comparison='group: info - recycle'; paired_vs_baseline.csv, cond=copula -->. A copula is a regulariser, not a source of
     new knowledge. Don't use it if the goal is catching severe counties.

2. **Cole's GRU and XGBoost tier model** (`Cole_Milestone_2/run_models.py`, `gru.py`). On real data your models are forecast-only and honest (ρ 0.474 XGBoost α = 2,
   0.480 last-advisory GRU at 48 h). Their main failure is severe counties: they predict about 35–42% where 82% went out (predicted/actual 0.43–0.51).
   - **Add a pretraining stage**, which is the change that targets exactly this failure. Generate synthetic storms on the *real* county table (exposure from `inputs_pairs`),
     with forecast features drawn from Mark's NHC error model (σ 53/94/148 km at 24/48/72 h, `m2/out/error_model_track.csv`) and labels from the lognormal fragility
     curve (θ = 65 kt, β = 0.45, `synthetic_study/generate.py:physics_label`). Use about 5× the real training rows.
     - For XGBoost: train 200 rounds on the synthetic rows, then continue 100 rounds on the real rows (`xgb.train(..., xgb_model=booster)`), keeping α = 2.
     - For the GRU: pretrain, then fine-tune at a third of the learning rate. Your early best epochs (4–7) suggest the real data runs out of signal quickly, and pretraining gives it a prior to start from.
     In this study the GRU gains the most from physics pretraining: −10.6% asym loss and +0.034 within-storm ρ at 5× (94% / 96% of worlds), with severe recall unchanged, so it is worth it for both the GRU and XGBoost.
   - **Keep α = 2. Do not add SMOTE or a copula** to fix the severe under-prediction: both lower severe recall here (§1).

3. **Anthony's model** (Milestone 2 write-up; the `origin/anthony_cnn` branch has the U-Net/CNN code but not the transformer code yet). His best honest model is a
   **storm transformer + XGBoost blend: ρ̄ = 0.552** (leave-one-storm-out, all 46 storms, forecast 36 h before landfall), against a 0.562 best-track ceiling.
   Most of his gain over the plain honest XGBoost (0.456) comes from **ordinary-day outage history** (+0.079 ρ), and the blend adds +0.018.
   - The outage-history features are the largest real gain anyone on the team has found, far larger than any synthetic-data gain here (≤ +0.04 ρ).
     **Cole's models should add them first.**
   - Apply the same physics pretrain → fine-tune step to the XGBoost half of the blend. In this study, XGBoost is the model that gains most from it (−4.5% asym vs −1.3% for ridge).
   - For the storm-map CNN (honest ρ 0.396), physics pretraining is the only route here that adds data the CNN can use. Render synthetic storm maps
     (wind-probability, distance and peak-wind layers) from synthetic tracks with `cnn/forecast_features.py`, label them with the fragility curve, pretrain, then fine-tune on the 46 real
     storms. Table-based generators (copula, SMOTE) cannot produce storm maps at all.
   - Better real inputs (county data +0.076 ρ, outage history +0.079 ρ) beat every synthetic method here, so they should stay the first priority.

4. **Mark's scenario simulation** (`origin/mark-milestone2`, `m2/simulate.py`). Mark already has the right error model. It is just used only at *prediction* time.
   - Reuse `simulate()` on the **training** storms: 50 scenarios per advisory with the real labels kept is exactly our M2 perturb.
     Add them to quantile-XGBoost training at about 5× the real rows. In our simulator, training-time perturbation helps XGBoost most at long leads
     (Δasym −0.0029 at 24 h → −0.0045 at 72 h) <!-- src: paired_vs_baseline.csv, cond=perturb, xgb, ratio=5 -->. That matches Mark's finding that scenarios help ranking only at 72 h
     (ρ 0.35 vs 0.31; 48 h 0.41 vs 0.43, `m2/out/metrics.csv`).
   - He can perturb around the forecast, as `simulate.py` does now. Centring on the best track (M2b) made no practical difference here (XGBoost −0.0036 vs
     −0.0035; ridge −0.0008 vs −0.0008), so best-track access isn't needed.
   - Real NHC errors are about 20% smaller than our simulator's, so expect a smaller gain on real storms.

5. **How to evaluate any of this on the real 46 storms.** Judge it with the storm-level bootstrap pooled over leads, not with one paired test per lead. Even in our simulator a
   single-dataset test finds the best method's gain in only half the worlds (§4). Don't pick synthetic data by how realistic it looks: fidelity scores did not
   predict downstream gain, and the discriminator AUC mostly detects which storm a row came from (§3.8).
