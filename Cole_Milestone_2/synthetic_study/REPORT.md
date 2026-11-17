# Does synthetic data help predict hurricane power outages? A Monte Carlo study

*STAT 4243, Milestone 2 side study. Cole Bloch, with the team. All code and results are in
`Cole_Milestone_2/synthetic_study/`. Every assumption is listed in [`DECISIONS.md`](DECISIONS.md).*

## Executive summary

- <!-- A: fill from results — headline: do "adds information" methods beat "recycles" methods (info_vs_recycle.csv, xgb + ridge, lead 48)? -->
- <!-- A: fill from results — best single method and ratio, gain in asym loss vs baseline with 95% interval and Holm p -->
- <!-- A: fill from results — physics (M3) vs recycled (M4): same storms, different labels; the cleanest test -->
- <!-- A: fill from results — does the gain grow when real storms are scarce (15 vs 46)? -->
- <!-- A: fill from results — one honest caveat: what the result does NOT show (simulator, no real-data arm) -->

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
NHC-sized forecast errors) and ran the whole experiment **200 times**, each time on a freshly generated world.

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
the motion, rotated by a heading error, and given intensity and size errors. Errors are AR(1) across advisories:
$$e_k = 0.7\,e_{k-1} + \sqrt{1-0.7^2}\;\sigma_k z_k,\qquad z_k\sim N(0,1).$$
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
  - Fidelity is measured on fold 0, on synthetic data the size of the real training set.

## 3. Results

<!-- A: state the number of completed seeds per experiment here (from results/stats/summary.csv n_seeds). -->

### 3.1 Ratio sweep: does more synthetic data help?

![Metric vs synthetic ratio](figures/fig1_metric_vs_ratio.png)

![Asymmetric-loss gain vs ratio, by lead](figures/fig1b_metric_vs_ratio_by_lead.png)

<!-- table: results/tables/table_main_xgb_48.md -->

<!-- table: results/tables/table_main_ridge_48.md -->

<!-- table: results/tables/table_synthetic_sizes.md -->

<!-- A: 2–3 sentences: which methods improve with ratio, which peak and then degrade, and whether the GRU (table_gru.md) behaves like xgb. -->

<!-- table: results/tables/table_gru.md -->

### 3.2 Monte Carlo distributions

How the per-seed difference from the baseline is spread across the 200 worlds. A method can win on average and still lose in many worlds.

![Per-seed difference vs baseline](figures/fig2_mc_distributions.png)

<!-- A: share of seeds improved for the best and worst methods (paired_vs_baseline.csv). -->

### 3.3 The key question: adds information vs recycles

<!-- table: results/tables/table_tests.md -->

<!-- A: contrast C_s mean, 95% interval, Holm p (info_vs_recycle.csv), for asym, rho_storm, mae_truth, xgb and ridge, lead 48. Lead with physics vs recycled. -->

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

<!-- A: name the 2–3 most important disagreements and what they mean. -->

### 3.5 Calibration

![Reliability curves](figures/fig4_calibration.png)

Under the α = 2 loss we *expect* every model to sit slightly above the diagonal (predicting a bit more than happens), because it is aiming at the
2/3-expectile, not the mean. What matters is whether a synthetic method makes this worse or better than the baseline. SMOTE, which floods
training with severe rows, is the method most likely to push predictions up.

<!-- A: ECE per method at ratio 5 vs baseline. -->

### 3.6 Scarcity: does synthetic data help more when real storms are few?

![Gain vs number of real storms](figures/fig5_gain_vs_storms.png)

<!-- table: results/tables/table_scarcity.md -->

<!-- A: gain at 15 vs 46 storms, Welch / Mann–Whitney p (scarcity.csv). -->

### 3.7 Physics misspecification

What if our fragility curve is wrong? We make it 30% flatter or steeper and repeat.

![Misspecified physics](figures/fig7_misspec.png)

<!-- A: does physics still beat baseline when misspecified (misspec.csv)? If the gain survives ±30%, the physics prior is robust; if only the base curve helps, the gain depends on having guessed the physics right. -->

### 3.8 Fidelity vs gain: does realistic-looking synthetic data help more?

![Fidelity vs gain](figures/fig6_fidelity_vs_gain.png)

A common assumption is that the more realistic synthetic data looks, the more it helps. The copula is designed to reproduce the marginals and
correlations of the real rows, so it should score well on fidelity, yet it adds no new information. If the gain does not line up with fidelity,
that supports the study's main point: **what matters is information, not resemblance.**

<!-- A: Spearman of prop_auc / ks_mean / corr_dist vs ratio-1 gain, across the 8 method means (fidelity_vs_gain.csv). -->

### 3.9 Leakage and sanity checks

- **Train/test storm overlap.** It is 0 in every fold of every seed (`_checks`, `results/stats/leakage.csv`). <!-- A: confirm max overlap = 0 and seeds checked -->
- **Test data is always real.** Test indices only ever point into the real table (`evaluate.check_test_is_real`).
- **Synthetic data comes from training storms only.** It is built per fold from training storms. The physics and recycled storm pool uses no outage labels.
- **Ridge compute control.** For ridge, M1′ equals M1 exactly, because closed-form ridge has no "longer training". Its tests are degenerate by design.
- **Baseline sanity.** <!-- A: baseline metrics per model × lead from leakage.csv; check they are in a sensible range compared with the real-data results (XGBoost ρ ≈ 0.47 at 48 h on real data). -->

## 4. Limitations

- **We built the truth.** Physics pretraining (M3) can only help as much as our fragility curve resembles our own outage process. Both rise
  smoothly with wind, so some resemblance is built in. In the real world, where outages also depend on rain, surge, vegetation management
  and utility practice, the gain could be smaller. The misspecification test (±30% slope) probes this only partly.
- **No real-data arm.** We never checked the ranking of methods on the real 46 storms.
- **5-fold, not leave-one-storm-out.** Training sets hold about 80% of the storms, so absolute skill is somewhat pessimistic. The comparisons between methods are still fair.
- **Fixed hyperparameters and equal training steps.** A method that would work after tuning (for example, more boosting rounds at ratio 10) is not credited.
- **The GRU only runs at ratios 1 and 5**, and the scarcity experiments only use ridge and XGBoost.
- **Bootstrap duplicates.** Each world has about 29 distinct storms out of 46. Duplicated storms count twice in scoring.
- **Copula, not CTGAN.** A deep generative model might reproduce the data better. That would not change the logic, though: it would still only recycle the training rows.
- **Track error is about 20% more pessimistic than NHC's real errors for our storms.** Methods that help with forecast uncertainty may look better here than they would in practice.
- **Single idealised coastline.** No peninsulas, bays or storms tracking along the coast.
- **Fidelity is measured on fold 0 only**, at ratio 1.
- **Simulated worlds are about 20% smaller** than the real data (about 8,300 vs 10,567 county-storms) and have slightly more exact zeros.

## 5. What I'd tell the team

Each recommendation is conditional until the final numbers are in.

1. **Cole's GRU** (`Cole_Milestone_2/writeup.tex`, `results.csv`). On real data:
   - The last-advisory GRU matches XGBoost (ρ = 0.48 vs 0.47 at 48 h; 0.56 vs 0.54 at 24 h, α = 2).
   - The full-sequence GRU trails it (ρ ≈ 0.37 at 48 h).
   - Its best validation epoch is always early (around epoch 4–7), which is a sign it runs out of real signal quickly.

   **If M2b redraw (or M2 perturb) gives the GRU a reliable gain here**, the cheapest next step is to augment the real training storms with redrawn
   forecasts around the HURDAT2 best track. That gives the network many forecast versions of each storm, at no labelling cost, which is exactly the
   variation it cannot learn from 46 storms. **If physics pretraining (M3) helps the GRU**, pretraining it on fragility-labelled synthetic storms before fine-tuning
   could also fix the early-stopping problem. **If neither helps the GRU**, keep the last-advisory GRU and spend the effort elsewhere.
   <!-- A: confirm with numbers -->

2. **Anthony's model** (`origin/anthony_cnn`, `cnn/REPORT.md`). Cole's brief calls it a "transformer + XGBoost blend", but **the branch contains a CNN, not a
   transformer**. It has two parts: a U-Net pretrained on land-cover and canopy-height maps (whose satellite embeddings feed XGBoost), and a storm-map CNN.
   Its key results on real data:
   - The honest, forecast-only storm-map CNN reaches ρ = 0.396, below honest XGBoost (0.456).
   - Averaging the CNN with XGBoost did not improve the ranking.
   - The satellite embeddings did not measurably help.
   - The biggest gain came from county data (+0.079 ρ).

   Anthony's own diagnosis is that the CNN has too few independent storms to learn from, and that the honest storm maps add little beyond the table.
   **If physics pretraining or redraw helps the higher-capacity models in this study**, the storm-map CNN is a natural candidate: pretrain it on
   fragility-labelled synthetic storm maps (unlimited, free), then fine-tune on the 46 real storms. **If recycled/copula data does not help here**, do not expect a
   copula or GAN on the real table to rescue the CNN. <!-- A: confirm with numbers -->

3. **Mark's scenario simulation** (`origin/mark-milestone2`, `m2/simulate.py`, `paper/m2_mark.tex`). Mark fits an NHC forecast-error model by maximum
   likelihood and turns each advisory into 50 scenarios. On the 11 held-out storms, the results are mixed:
   - Simulation improves the coverage of 80% intervals by 7–9 points (significant at every lead).
   - It roughly ties quantile XGBoost on CRPS.
   - It improves ranking only at 72 h (ρ 0.35 vs 0.31 without simulation; at 48 h, 0.41 vs 0.43).

   Mark's simulation uses perturbed forecasts **at prediction time**. Our M2/M2b use the same idea **at training time**. **If M2b redraw helps here**,
   Mark could also train on scenario-perturbed advisories of the training storms. That is the same error model he already has, applied at training time instead of only at prediction time.
   **If M2 perturb hurts while M2b helps**, it is a warning to centre perturbations on the best track, not on the forecast, so the training forecast
   error is not doubled. <!-- A: confirm with numbers -->

4. **For everyone.** **If the info-vs-recycle contrast is positive and survives the storm bootstrap**, the team's rule should be: only generate synthetic data that brings
   knowledge from outside the 46 storms (the NHC error climatology, the best track, engineering fragility). Do not generate data that resamples the 46 storms'
   own rows, however realistic it looks (copula, GAN, model-labelled fakes). **If the contrast is not significant**, the honest conclusion is that with
   46 storms no synthetic method reliably helps, and effort is better spent on real inputs such as county data, which gave Anthony his biggest gain.
   <!-- A: confirm with numbers -->
