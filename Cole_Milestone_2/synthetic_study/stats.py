"""Statistical tests for the synthetic-data Monte Carlo study (Chat B).

    .venv/bin/python Cole_Milestone_2/synthetic_study/stats.py [--raw DIR] [--out DIR] [--boot 2000] [--include-smoke]

Reads every completed seed (a `_metrics.parquet` exists) in results/raw/, skipping exps that start with `smoke_`
(`--include-smoke` keeps them and strips the prefix: for testing only), and writes CSVs to results/stats/.
Missing experiments / seeds / conditions are skipped, never fatal.

STATS_NOTES  (every test, its formula, and the conventions; cite from here)
==========================================================================
Notation. s = Monte Carlo seed (s = 1..N), one independent replicate of the whole world + bootstrap + 5-fold CV.
A "condition" c = (method, variant, ratio); `cond` = method, or method_variant for physics_flat / physics_steep.
Reference r = `baseline` (M1, real data only) or, for physics/recycled only, `baseline_long` (M1-control,
compute-matched real-only training; for ridge it is identical to baseline, so those diffs are exactly 0 and every
test returns NaN).
Lower is better: asym, mae, rmse, mae_truth, ece. Higher is better: rho_*, rec_*, prec_*.

Paired seed-level differences (paired_vs_baseline.csv, misspec.csv)
  d_s = metric_s(c) - metric_s(r), paired on (exp, seed, model, lead).
  mean = d̄, sd = sample sd (ddof 1), median.
  pi_lo/pi_hi = 2.5/97.5 % percentiles of d_s  (spread of the per-seed effect; NOT a CI of the mean).
  ci_lo/ci_hi = d̄ ± t_{0.975,N-1} sd/√N         (95 % CI of the mean effect).
  pct_improved = 100 · #{d_s < 0}/N for lower-better metrics, #{d_s > 0}/N for higher-better (ties = not improved).
  Paired t:  t = d̄ / (sd/√N), df N-1, two-sided.
  Wilcoxon signed-rank: scipy.stats.wilcoxon(d), zero_method='wilcox' (zero diffs dropped), two-sided.
  Cohen's d_z = d̄ / sd.
  Cliff's δ (UNPAIRED version) = P(X_c > X_r) - P(X_c < X_r) over all N² (seed, seed') pairs of raw metric values,
      then sign-flipped for lower-better metrics, so δ > 0 always means "condition better". `sign_delta` is the
      paired analogue  mean_s sign(improvement_s).
  skew = sample skewness of d_s (bias-corrected), exkurt = excess kurtosis (bias-corrected, normal = 0).
  Holm step-down: family = all conditions × models × leads within one (exp, metric, reference), separately for
      the t-test (t_p_holm) and the Wilcoxon (w_p_holm).  p_(i) ↦ max_{j≤i} min(1, (m-j+1) p_(j)).

Storm-level hierarchical bootstrap (storm_bootstrap.csv)
  Per seed s and storm instance j (bootstrap instance index, identical across conditions within a seed):
  d_sj = asym_sj(c) - asym_sj(r), weight w_sj = n_sj (counties), so the full-sample estimate
  Σ w d / Σ w equals the difference of the pooled county-level asym metrics, averaged over seeds by county count.
  Replicate b: draw N seeds with replacement; for every drawn copy of seed s draw J storm instances with
  replacement (implemented exactly as counts C_bsj ~ Multinomial(m_bs·J, 1/J), m_bs = times seed s was drawn).
  θ*_b = Σ C w d / Σ C w.  2,000 reps; the same C is reused for every condition, model and lead of an exp (common
  random numbers). CI = 2.5/97.5 % percentiles; p_boot = min(1, 2·min(P*(θ* ≤ 0), P*(θ* ≥ 0))).

Diebold–Mariano (diebold_mariano.csv)
  Loss differential = per-storm asym loss difference d_sj (unweighted per storm instance).
  Storms are cross-sectional (not a time series), so the long-run variance uses lag 0 (no autocovariance terms).
  (a) per seed: DM_s = d̄_s / √(var(d_s)/J), with the Harvey–Leybourne–Newbold small-sample factor √((J-1)/J)
      (h = 1) and a t_{J-1} reference. We report the share of seeds that reject at 5 % with DM < 0
      (condition better: share_sig_better) and DM > 0 (worse: share_sig_worse), plus mean / median DM_s.
  (b) pooled across seeds: d̄ = mean over all (s, j); seed-clustered variance
      V = G/(G-1) · Σ_s (Σ_j (d_sj - d̄))² / n_tot², DM = d̄/√V, t_{G-1} reference (G = number of seeds).

Friedman + Nemenyi (friedman_ranks.csv, friedman_nemenyi.csv)
  Per exp × model × lead × ratio ∈ {1, 5} × metric ∈ {asym, rho_storm}: the k conditions = baseline,
  baseline_long and every method with variant 'base' at that ratio (physics flat/steep are in misspec.csv).
  Blocks = seeds with no missing value. Rank within seed, rank 1 = best (low asym / high rho_storm), ties averaged.
  Friedman χ² from scipy.stats.friedmanchisquare (tie-corrected), df k-1. Also the Iman–Davenport
  F = (N-1)χ² / (N(k-1) - χ²), df (k-1, (k-1)(N-1)).
  Nemenyi: CD = q_α √(k(k+1)/(6N)), q_α = studentized_range.ppf(0.95, k, ∞)/√2.
  Pairwise p = studentized_range.sf(√2 · |R_a - R_b| / √(k(k+1)/(6N)), k, ∞).

Test disagreement (test_disagreement.csv)
  t vs Wilcoxon: rows of paired_vs_baseline where (t_p_holm < .05) ≠ (w_p_holm < .05).
  t vs storm bootstrap and t vs pooled DM (asym, reference baseline): UNADJUSTED t p < .05 vs bootstrap CI excludes 0
  (resp. DM p < .05), since neither of those is Holm-adjusted. `reason` is a rule-based diagnosis (see _reason()).

Information vs recycling (info_vs_recycle.csv)  THE KEY QUESTION
  gain_{c,s} = baseline_s - c_s for lower-better metrics (asym, mae_truth), c_s - baseline_s for rho_storm.
  So gain > 0 = synthetic data helped. Per exp × model × lead × ratio:
    group:   C_s = mean_{perturb, redraw, physics} gain - mean_{recycled, copula} gain
    best:    C_s = gain of the info method with the largest mean gain - same for the recycle group
             (the selection uses the same seeds, so it is optimistic for both sides symmetrically)
    pair:    C_s = gain_a - gain_b for each info a × recycle b (physics vs recycled is the cleanest: same synthetic
             storms, only the label source differs)
  Stats on C_s as in the paired section (mean, sd, pi, ci, t, Wilcoxon, d_z). Holm family = all models × leads ×
  ratios within one (exp, metric, contrast), per test.

Scarcity (scarcity.csv)
  gain_{c,s} as above at ratios 1 and 5 for n_storms = 15 (scarce15), 30 (scarce30), 46 (main).
  Per n: mean, CI, t p, Wilcoxon p. Across n (seeds are independent across exps): Welch t
  (ttest_ind, equal_var=False) and Mann–Whitney U (two-sided) for gain(15) vs gain(46) and gain(30) vs gain(46).

Misspecification (misspec.csv)
  main, ratios 1 and 5: physics flat / steep vs physics base, and flat / steep / base vs baseline; paired as above.
  Holm family = all rows within one metric.

Fidelity vs gain (fidelity_vs_gain.csv, fidelity_gain_rows.csv)
  NOTE: fidelity is measured in fold 0 only, on a synthetic subset the size of the real training set
  (ratio-1-sized data), so it is matched to the ratio-1 gain of the same seed.
  physics_flat / physics_steep fidelity rows are matched to physics variant flat / steep (main only).
  Spearman and Pearson of each fidelity measure vs gain (asym, rho_storm; xgb, ridge; lead 48 and mean of all
  leads), (i) across all method × seed rows, (ii) across the method means (8 in main, 6 in scarce*). exp='all'
  pools main and scarce*.
  CAVEAT (Chat A, see handoff/SHARED.md UPDATE): the discriminator AUCs (prop_auc, disc_auc_grouped_xgb) are confounded
  by storm-cluster identity. `redraw` is drawn from exactly the true forecast-error process yet prop_auc ≈ 1.0, because a
  fold's ~20 real storms and their synthetic copies form displaced clusters that a random-split classifier memorises;
  the storm-grouped XGBoost AUC inverts below 0.5 for the same reason. Rows with these measures carry
  `caveat='storm-identity-confounded'`; use ks_mean / corr_dist as the fidelity measures.

Leakage (leakage.csv)
  table='overlap': per exp, seeds checked, max train/test storm overlap (must be 0), fold-size ranges.
  table='baseline_sanity': mean baseline / baseline_long metrics per exp × model × lead.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
KEYS = ["exp", "model", "lead", "method", "variant", "ratio"]
PAIR = ["exp", "seed", "model", "lead"]
LOWER = {"mae", "rmse", "mae_truth", "ece", "asym"}
METRICS = ["mae", "rmse", "mae_truth", "rho_pooled", "rho_storm", "rec50", "prec50", "rec_top10", "prec_top10",
           "ece", "asym", "mean_pred", "mean_y"]
PAIRED_METRICS = ["asym", "mae", "rmse", "mae_truth", "rho_storm", "rec_top10", "rec50", "ece"]
GAIN_METRICS = ["asym", "rho_storm", "mae_truth"]
INFO, RECYC = ["perturb", "redraw", "physics"], ["recycled", "copula"]
LONG_REF = ["physics", "recycled"]          # compared against baseline_long too
LABEL = {"baseline": "M1", "baseline_long": "M1-control", "perturb": "M2", "redraw": "M2b", "physics": "M3",
         "recycled": "M4", "copula": "M5", "smote": "M6"}
FID = ["ks_mean", "ks_max", "ks_y", "corr_dist", "prop_auc", "disc_auc_grouped_xgb"]
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def cond_name(method, variant):
    return np.where(pd.Series(variant).isin(["-", "base"]).to_numpy(), method, method + "_" + pd.Series(variant))


# ============================================================================ loading
def load(raw, include_smoke):
    tags = []
    for f in sorted(raw.glob("*_metrics.parquet")):
        tag = f.name[: -len("_metrics.parquet")]
        if tag.startswith("smoke_") and not include_smoke:
            continue
        tags.append(tag)

    def read(kind, cols=None):
        dfs = []
        for t in tags:
            p = raw / f"{t}_{kind}.parquet"
            if p.exists():
                try:
                    dfs.append(pd.read_parquet(p, columns=cols))
                except Exception as e:                     # half-written / corrupt file: skip, don't die
                    log(f"  skip {p.name}: {e}")
        if not dfs:
            return pd.DataFrame()
        d = pd.concat(dfs, ignore_index=True)
        if include_smoke and "exp" in d:
            d["exp"] = d["exp"].str.replace("^smoke_", "", regex=True)
        if "ratio" in d:
            d["ratio"] = d["ratio"].astype(float)
        if "method" in d and "variant" in d:
            d["cond"] = cond_name(d["method"].to_numpy(), d["variant"].to_numpy())
        return d

    M = read("metrics")
    S = read("storms", ["exp", "seed", "model", "lead", "method", "variant", "ratio", "storm", "asym", "n"])
    F = read("fidelity")
    C = read("checks")
    if len(M):
        for m in METRICS:
            if m not in M:
                M[m] = np.nan
    return M, S, F, C


# ============================================================================ helpers
def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    if m:
        o = np.argsort(q)
        adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * q[o]))
        r = np.empty(m)
        r[o] = adj
        out[ok] = r
    return out


def add_holm(df, family, cols=(("t_p", "t_p_holm"), ("w_p", "w_p_holm"))):
    for src, dst in cols:
        df[dst] = np.nan
        if len(df):
            df[dst] = df.groupby(family, dropna=False)[src].transform(lambda s: pd.Series(holm(s.to_numpy()), index=s.index))
    return df


def onesample(d, lower=None):
    """Paired / one-sample summary of per-seed values d (diffs or gains). lower: True -> 'improved' = d < 0,
    False -> d > 0, None -> d > 0 (gains / contrasts are already oriented)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    o = dict(n_seeds=n, mean=np.nan, sd=np.nan, median=np.nan, pi_lo=np.nan, pi_hi=np.nan, ci_lo=np.nan,
             ci_hi=np.nan, pct_improved=np.nan, t_stat=np.nan, t_p=np.nan, w_stat=np.nan, w_p=np.nan, dz=np.nan,
             skew=np.nan, exkurt=np.nan)
    if n == 0:
        return o
    o.update(mean=d.mean(), median=np.median(d), pi_lo=np.percentile(d, 2.5), pi_hi=np.percentile(d, 97.5),
             pct_improved=100 * np.mean(d < 0 if lower else d > 0))
    if n < 2:
        return o
    sd = d.std(ddof=1)
    o["sd"] = sd
    if sd > 0:
        se = sd / np.sqrt(n)
        tq = st.t.ppf(0.975, n - 1)
        o.update(ci_lo=d.mean() - tq * se, ci_hi=d.mean() + tq * se, t_stat=d.mean() / se,
                 t_p=2 * st.t.sf(abs(d.mean() / se), n - 1), dz=d.mean() / sd)
        if n >= 3:
            o.update(skew=st.skew(d, bias=False), exkurt=st.kurtosis(d, bias=False))
    if np.any(d != 0):
        try:
            w = st.wilcoxon(d, zero_method="wilcox")
            o.update(w_stat=w.statistic, w_p=w.pvalue)
        except ValueError:
            pass
    return o


def cliff(x, y, lower):
    """Unpaired Cliff's delta of condition values x vs reference values y, oriented so > 0 = condition better."""
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    if not len(x) or not len(y):
        return np.nan
    dlt = np.sign(x[:, None] - y[None, :]).mean()
    return -dlt if lower else dlt


def group_iter(df, by):
    """Fast groupby: yields (key_tuple, sub-frame positional index array)."""
    if not len(df):
        return
    for k, idx in df.groupby(by, sort=True, dropna=False).indices.items():
        yield (k if isinstance(k, tuple) else (k,)), idx


def safe_write(df, out, name):
    df.to_csv(out / name, index=False)
    log(f"  wrote {name} ({len(df)} rows)")


# ============================================================================ 1. summary
def summary(M):
    if not len(M):
        return pd.DataFrame()
    g = M.groupby(KEYS + ["cond"], dropna=False)
    mets = [m for m in METRICS if M[m].notna().any()]
    parts = [g.size().rename("n_seeds"), g["syn_to_real"].mean().rename("syn_to_real_mean"),
             g["n_syn_per_fold"].mean().rename("n_syn_per_fold_mean")]
    a = g[mets].agg(["mean", "std"])
    a.columns = [f"{m}_{'sd' if s == 'std' else s}" for m, s in a.columns]
    lo = g[mets].quantile(0.025)
    lo.columns = [f"{m}_q025" for m in mets]
    hi = g[mets].quantile(0.975)
    hi.columns = [f"{m}_q975" for m in mets]
    out = pd.concat(parts + [a, lo, hi], axis=1).reset_index()
    out.insert(out.columns.get_loc("cond") + 1, "label", out.method.map(LABEL))
    return out


# ============================================================================ 2. paired vs baseline
def paired_long(M, metrics, ref="baseline", methods=None):
    """Long frame: KEYS + cond + seed + metric + val + ref_val + d."""
    R = M[M.method == ref][PAIR + metrics]
    X = M[M.method != ref] if methods is None else M[M.method.isin(methods)]
    X = X[~X.method.isin(["baseline"]) | (ref != "baseline")]
    X = X[X.method != ref]
    j = X[PAIR + ["method", "variant", "ratio", "cond"] + metrics].merge(R, on=PAIR, suffixes=("", "__ref"))
    parts = []
    for m in metrics:
        p = j[PAIR + ["method", "variant", "ratio", "cond"]].copy()
        p["metric"], p["val"], p["ref_val"] = m, j[m].to_numpy(), j[m + "__ref"].to_numpy()
        parts.append(p)
    L = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(L):
        L["d"] = L.val - L.ref_val
        L["reference"] = ref
    return L


def paired_table(L, by=("exp", "reference", "metric", "model", "lead", "method", "variant", "ratio", "cond")):
    by = list(by)
    rows = []
    d, v, r, met = L.d.to_numpy(), L.val.to_numpy(), L.ref_val.to_numpy(), L.metric.to_numpy()
    for k, idx in group_iter(L, by):
        lower = met[idx[0]] in LOWER
        o = onesample(d[idx], lower)
        o["cliff_delta"] = cliff(v[idx], r[idx], lower)
        dd = d[idx][np.isfinite(d[idx])]
        o["sign_delta"] = np.mean(np.sign(-dd if lower else dd)) if len(dd) else np.nan
        o["cond_mean"], o["ref_mean"] = np.nanmean(v[idx]), np.nanmean(r[idx])
        rows.append(dict(zip(by, k)) | o)
    out = pd.DataFrame(rows)
    if len(out):
        out.insert(by.index("cond") + 1, "label", out.method.map(LABEL))
        out["lower_is_better"] = out.metric.isin(LOWER)
        out = add_holm(out, ["exp", "metric", "reference"])
    return out


# ============================================================================ storm tensors (3, 4)
def storm_blocks(S, M):
    """Yield per (exp, model, lead): seeds, J, cond list, X (S·J, ncond) asym, w (S·J,) county counts."""
    if not len(S):
        return
    for exp, Se in S.groupby("exp"):
        J = int(M.loc[M.exp == exp, "n_storms"].max()) if "n_storms" in M and (M.exp == exp).any() else int(Se.storm.max() + 1)
        J = max(J, int(Se.storm.max()) + 1)
        seeds = np.sort(Se.seed.unique())
        W = Se[Se.method == "baseline"].groupby(["seed", "storm"]).n.first()
        Se = Se.assign(cond=cond_name(Se.method.to_numpy(), Se.variant.to_numpy()))
        wide = Se.set_index(["model", "lead", "seed", "storm", "method", "variant", "ratio", "cond"]).asym
        wide = wide[~wide.index.duplicated()].unstack(["method", "variant", "ratio", "cond"])
        grid = pd.MultiIndex.from_product([seeds, range(J)], names=["seed", "storm"])
        w = W.reindex(grid).fillna(0).to_numpy(float)
        for (model, lead) in sorted({(a, b) for a, b, *_ in wide.index}):
            blk = wide.loc[(model, lead)].reindex(grid)
            yield exp, model, lead, seeds, J, blk.columns.to_frame(index=False), blk.to_numpy(float), w


def boot_counts(nS, J, B, rng, chunk=250):
    """C (B, nS·J) float32 hierarchical bootstrap counts."""
    out = []
    for b0 in range(0, B, chunk):
        b = min(chunk, B - b0)
        m = rng.multinomial(nS, np.full(nS, 1 / nS), size=b)                # seed multiplicities (b, nS)
        c = rng.multinomial(m * J, np.full(J, 1 / J))                       # storm counts (b, nS, J)
        out.append(c.reshape(b, nS * J).astype(np.float32))
    return np.vstack(out)


def storm_tests(S, M, B, seed=20261117):
    """storm_bootstrap.csv and diebold_mariano.csv in one pass over the storm tensors."""
    brows, drows = [], []
    Ccache = {}
    for exp, model, lead, seeds, J, cols, X, w in storm_blocks(S, M):
        key = (exp, len(seeds), J)
        if key not in Ccache:
            Ccache = {key: boot_counts(len(seeds), J, B, np.random.default_rng(seed))}
        C = Ccache[key]
        for ref in ("baseline", "baseline_long"):
            ri = np.where(cols.method.to_numpy() == ref)[0]
            if not len(ri):
                continue
            ci = np.where((cols.method != ref) & (cols.method != "baseline") if ref == "baseline_long"
                          else (cols.method != ref))[0]
            if ref == "baseline_long":
                ci = ci[cols.method.to_numpy()[ci] != "baseline_long"]
                ci = ci[np.isin(cols.method.to_numpy()[ci], LONG_REF)]
            if not len(ci):
                continue
            D = X[:, ci] - X[:, ri[0]][:, None]                              # (S·J, nc)
            ok = np.isfinite(D) & (w[:, None] > 0)
            Wd = np.where(ok, w[:, None], 0.0)
            D0 = np.where(ok, D, 0.0)
            num, den = C @ (Wd * D0).astype(np.float32), C @ Wd.astype(np.float32)
            th = num / np.where(den > 0, den, np.nan)
            est = (Wd * D0).sum(0) / np.where(Wd.sum(0) > 0, Wd.sum(0), np.nan)
            lo, hi = np.nanpercentile(th, [2.5, 97.5], axis=0)
            pb = np.minimum(1, 2 * np.minimum(np.nanmean(th <= 0, 0), np.nanmean(th >= 0, 0)))
            # Diebold-Mariano (lag 0, unweighted per storm instance)
            D3 = np.where(ok, D, np.nan).reshape(len(seeds), J, -1)
            nj = np.sum(np.isfinite(D3), 1)
            mu = np.nanmean(D3, 1)
            sd = np.nanstd(D3, 1, ddof=1)
            dm = mu / (sd / np.sqrt(nj)) * np.sqrt((nj - 1) / nj)
            pdm = 2 * st.t.sf(np.abs(dm), nj - 1)
            ntot = nj.sum(0)
            dbar = np.nansum(D3, (0, 1)) / ntot
            g = np.nansum(D3 - dbar[None, None, :], 1)                        # (S, nc) cluster sums
            G = np.sum(nj > 0, 0)
            V = G / (G - 1) * np.sum(g ** 2, 0) / ntot ** 2
            dmp = dbar / np.sqrt(V)
            pp = 2 * st.t.sf(np.abs(dmp), G - 1)
            for i, c in enumerate(ci):
                base = dict(exp=exp, reference=ref, model=model, lead=lead, method=cols.method[c], variant=cols.variant[c],
                            ratio=cols.ratio[c], cond=cols.cond[c], label=LABEL.get(cols.method[c]))
                brows.append(base | dict(n_seeds=len(seeds), n_storm_instances=J, n_reps=B, mean_diff=est[i],
                                         boot_lo=lo[i], boot_hi=hi[i], boot_p=pb[i],
                                         excludes_zero=bool(lo[i] > 0 or hi[i] < 0)))
                fin = np.isfinite(dm[:, i])
                drows.append(base | dict(n_seeds=int(fin.sum()), n_storm_instances=J, lag=0,
                                         dm_seed_mean=np.nanmean(dm[:, i]), dm_seed_median=np.nanmedian(dm[:, i]),
                                         share_sig_better=np.mean((pdm[fin, i] < .05) & (dm[fin, i] < 0)) if fin.any() else np.nan,
                                         share_sig_worse=np.mean((pdm[fin, i] < .05) & (dm[fin, i] > 0)) if fin.any() else np.nan,
                                         pooled_mean_diff=dbar[i], pooled_cluster_se=np.sqrt(V[i]), pooled_dm=dmp[i],
                                         pooled_p=pp[i], pooled_df=G[i] - 1))
        log(f"  storm tests {exp} {model} L{lead}")
    return pd.DataFrame(brows), pd.DataFrame(drows)


# ============================================================================ 5. Friedman + Nemenyi
def friedman(M, ratios=(1.0, 5.0), metrics=("asym", "rho_storm")):
    rk_rows, pw_rows = [], []
    if not len(M):
        return pd.DataFrame(), pd.DataFrame()
    for (exp, model, lead), G in M.groupby(["exp", "model", "lead"]):
        for r in ratios:
            sub = G[(G.method.isin(["baseline", "baseline_long"])) | ((G.variant == "base") & (G.ratio == r))]
            for met in metrics:
                P = sub.pivot_table(index="seed", columns="cond", values=met, aggfunc="first").dropna()
                k, N = P.shape[1], P.shape[0]
                if k < 3 or N < 2 or not (sub.ratio == r).any():
                    continue
                Xv = P.to_numpy(float)
                ranks = st.rankdata(Xv if met in LOWER else -Xv, axis=1)
                R = ranks.mean(0)
                try:
                    fr = st.friedmanchisquare(*Xv.T)
                    chi2, p = fr.statistic, fr.pvalue
                except ValueError:
                    chi2, p = np.nan, np.nan
                den = N * (k - 1) - chi2
                F = (N - 1) * chi2 / den if den > 0 else np.nan
                pF = st.f.sf(F, k - 1, (k - 1) * (N - 1)) if np.isfinite(F) else np.nan
                se = np.sqrt(k * (k + 1) / (6 * N))
                q = st.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
                CD = q * se
                grp = dict(exp=exp, model=model, lead=lead, ratio=r, metric=met, N=N, k=k, chi2=chi2, p=p,
                           iman_F=F, iman_p=pF, CD=CD, q_alpha=q)
                conds = list(P.columns)
                for c, rv in zip(conds, R):
                    rk_rows.append(grp | dict(cond=c, label=LABEL.get(c.split("_")[0] if c not in LABEL else c),
                                              avg_rank=rv))
                for a in range(k):
                    for b in range(a + 1, k):
                        z = abs(R[a] - R[b]) / se
                        pw_rows.append(grp | dict(cond_a=conds[a], cond_b=conds[b], rank_a=R[a], rank_b=R[b],
                                                  rank_diff=R[a] - R[b], nemenyi_p=st.studentized_range.sf(z * np.sqrt(2), k, np.inf),
                                                  sig_CD=bool(abs(R[a] - R[b]) > CD)))
    return pd.DataFrame(rk_rows), pd.DataFrame(pw_rows)


# ============================================================================ 6. disagreements
def _reason(row, kind):
    sk, ku, imp = row.get("skew", np.nan), row.get("exkurt", np.nan), row.get("pct_improved", np.nan)
    tail = ""
    if np.isfinite(sk) and abs(sk) > 1:
        tail = f"heavy {'right' if sk > 0 else 'left'} tail (skew {sk:.2f})"
    elif np.isfinite(ku) and ku > 3:
        tail = f"heavy tails (excess kurtosis {ku:.1f})"
    if kind == "t_vs_wilcoxon":
        if row["t_sig"] and not row["other_sig"]:
            return (tail + ": mean driven by a few seeds" if tail else
                    f"mean shift without a consistent sign ({imp:.0f}% of seeds improved)")
        med = row.get("median", np.nan)
        way = "improve" if (np.isfinite(med) and (med < 0) == (row.get("metric") in LOWER)) else "worsen"
        share = imp if way == "improve" else 100 - imp
        return (tail + f": outliers inflate the t-test SE while most seeds {way}" if tail else
                f"consistent small shift (~{share:.0f}% of seeds {way}) that the t-test misses because of the variance")
    if kind == "t_vs_storm_bootstrap":
        return ("storm-level resampling adds within-seed storm variability -> wider CI" if row["t_sig"] else
                "county-weighted storm bootstrap tighter than the seed-level t (storm weighting / few heavy seeds)")
    return ("seed-clustered DM wider than the seed-level t (per-storm unweighted losses)" if row["t_sig"] else
            "per-storm (unweighted) DM detects a shift the county-weighted seed-level t does not")


def disagreements(P, Bt, DM, min_seeds=10):
    rows = []
    P = P[P.n_seeds >= min_seeds] if len(P) else P        # with a handful of seeds every test is noise
    if len(P):
        x = P[np.isfinite(P.t_p_holm) & np.isfinite(P.w_p_holm)].copy()
        x["t_sig"], x["other_sig"] = x.t_p_holm < .05, x.w_p_holm < .05
        x = x[x.t_sig != x.other_sig]
        for _, r in x.iterrows():
            rows.append(dict(kind="t_vs_wilcoxon", **{k: r[k] for k in ["exp", "reference", "metric", "model", "lead", "method",
                                                                      "variant", "ratio", "cond"]},
                             mean=r["mean"], median=r["median"], t_p=r.t_p_holm, other_p=r.w_p_holm, t_sig=r.t_sig,
                             other_sig=r.other_sig, skew=r["skew"], exkurt=r.exkurt, pct_improved=r.pct_improved,
                             reason=_reason(r, "t_vs_wilcoxon")))
    if len(P):
        pa = P[P.metric == "asym"]
        keys = ["exp", "reference", "model", "lead", "method", "variant", "ratio", "cond"]
        for kind, O, sigcol, pcol in (("t_vs_storm_bootstrap", Bt, "excludes_zero", "boot_p"),
                                      ("t_vs_dm_pooled", DM, None, "pooled_p")):
            if not len(O):
                continue
            j = pa.merge(O[keys + [pcol] + ([sigcol] if sigcol else [])], on=keys)
            j["t_sig"] = j.t_p < .05
            j["other_sig"] = j[sigcol].astype(bool) if sigcol else j[pcol] < .05
            j = j[np.isfinite(j.t_p) & np.isfinite(j[pcol]) & (j.t_sig != j.other_sig)]
            for _, r in j.iterrows():
                rows.append(dict(kind=kind, **{k: r[k] for k in keys}, metric="asym", mean=r["mean"], median=r["median"],
                                 t_p=r.t_p, other_p=r[pcol], t_sig=r.t_sig, other_sig=r.other_sig, skew=r["skew"],
                                 exkurt=r.exkurt, pct_improved=r.pct_improved, reason=_reason(r, kind)))
    return pd.DataFrame(rows)


# ============================================================================ gains
def gains(M, metrics=GAIN_METRICS):
    """Per seed gain vs baseline, oriented (> 0 = better). Columns PAIR + method, variant, ratio, cond, metric, gain."""
    L = paired_long(M, metrics, "baseline")
    if not len(L):
        return L
    L["gain"] = np.where(L.metric.isin(LOWER), -L.d, L.d)
    return L


# ============================================================================ 7. info vs recycle
def info_vs_recycle(Gn):
    rows = []
    if not len(Gn):
        return pd.DataFrame()
    g = Gn[(Gn.variant == "base") & Gn.method.isin(INFO + RECYC)]
    for (exp, met, model, lead, ratio), sub in g.groupby(["exp", "metric", "model", "lead", "ratio"]):
        W = sub.pivot_table(index="seed", columns="method", values="gain", aggfunc="first")
        info = [m for m in INFO if m in W]
        rec = [m for m in RECYC if m in W]
        if not info or not rec:
            continue
        key = dict(exp=exp, metric=met, model=model, lead=lead, ratio=ratio)
        cons = {"group: info - recycle": (W[info].mean(axis=1, skipna=False) - W[rec].mean(axis=1, skipna=False), "", "")}
        bi, br = W[info].mean().idxmax(), W[rec].mean().idxmax()
        cons["best: info - recycle"] = (W[bi] - W[br], bi, br)
        for a in info:
            for b in rec:
                cons[f"pair: {a} - {b}"] = (W[a] - W[b], a, b)
        for name, (c, a, b) in cons.items():
            o = onesample(c.to_numpy(), None)
            rows.append(key | dict(contrast=name.split(":")[0], comparison=name, info_method=a or "+".join(info),
                                   recycle_method=b or "+".join(rec),
                                   info_gain_mean=float(W[info].mean(axis=1).mean() if not a else W[a].mean()),
                                   recycle_gain_mean=float(W[rec].mean(axis=1).mean() if not b else W[b].mean()),
                                   cleanest=name == "pair: physics - recycled") | o)
    out = pd.DataFrame(rows)
    if len(out):
        out = add_holm(out, ["exp", "metric", "comparison"])
    return out


# ============================================================================ 8. scarcity
def scarcity(Gn, ratios=(1.0, 5.0)):
    EXPN = {"scarce15": 15, "scarce30": 30, "main": 46}
    g = Gn[Gn.exp.isin(EXPN) & Gn.ratio.isin(ratios) & (Gn.variant == "base")]
    g2 = Gn[Gn.exp.isin(EXPN) & (Gn.method == "baseline_long")]        # ratio 0: include as its own row per ratio
    g = pd.concat([g] + [g2.assign(ratio=r) for r in ratios], ignore_index=True) if len(g2) else g
    rows = []
    for (met, model, lead, ratio, method), sub in g.groupby(["metric", "model", "lead", "ratio", "method"]):
        by_n = {EXPN[e]: s.gain.dropna().to_numpy() for e, s in sub.groupby("exp")}
        tests = {}
        for a in (15, 30):
            if a in by_n and 46 in by_n and len(by_n[a]) > 1 and len(by_n[46]) > 1:
                w = st.ttest_ind(by_n[a], by_n[46], equal_var=False)
                try:
                    u = st.mannwhitneyu(by_n[a], by_n[46], alternative="two-sided")
                    up = u.pvalue
                except ValueError:
                    up = np.nan
                tests |= {f"diff_{a}v46": by_n[a].mean() - by_n[46].mean(), f"welch_t_{a}v46": w.statistic,
                          f"welch_p_{a}v46": w.pvalue, f"mw_p_{a}v46": up}
            else:
                tests |= {f"diff_{a}v46": np.nan, f"welch_t_{a}v46": np.nan, f"welch_p_{a}v46": np.nan, f"mw_p_{a}v46": np.nan}
        for n, v in sorted(by_n.items()):
            o = onesample(v, None)
            rows.append(dict(metric=met, model=model, lead=lead, ratio=ratio, method=method, label=LABEL.get(method),
                             n_storms=n, exp={v_: k for k, v_ in EXPN.items()}[n], gain_mean=o["mean"], gain_sd=o["sd"],
                             ci_lo=o["ci_lo"], ci_hi=o["ci_hi"], pct_improved=o["pct_improved"], t_p=o["t_p"],
                             w_p=o["w_p"], n_seeds=o["n_seeds"]) | tests)
    return pd.DataFrame(rows)


# ============================================================================ 9. misspec
def misspec(M, metrics=GAIN_METRICS):
    rows = []
    X = M[(M.exp == "main") & (M.method.isin(["baseline", "physics"]))]
    if not len(X) or not (X.variant.isin(["flat", "steep"])).any():
        return pd.DataFrame()
    for (model, lead), G in X.groupby(["model", "lead"]):
        for r in sorted(G.loc[G.variant.isin(["flat", "steep"]), "ratio"].unique()):
            for met in metrics:
                base = G[G.method == "baseline"].set_index("seed")[met]
                pb = G[(G.method == "physics") & (G.variant == "base") & (G.ratio == r)].set_index("seed")[met]
                for v in ("flat", "steep", "base"):
                    pv = G[(G.method == "physics") & (G.variant == v) & (G.ratio == r)].set_index("seed")[met]
                    refs = [("baseline", base)] + ([("physics_base", pb)] if v != "base" else [])
                    for rn, ref in refs:
                        d = (pv - ref.reindex(pv.index)).to_numpy()
                        o = onesample(d, met in LOWER)
                        rows.append(dict(exp="main", metric=met, model=model, lead=lead, ratio=r, variant=v,
                                         cond="physics" if v == "base" else f"physics_{v}", reference=rn,
                                         comparison=f"physics_{v} - {rn}", cond_mean=pv.mean(), ref_mean=ref.mean(),
                                         lower_is_better=met in LOWER) | o)
    out = pd.DataFrame(rows)
    return add_holm(out, ["metric"]) if len(out) else out


# ============================================================================ 10. fidelity vs gain
def fidelity_vs_gain(F, Gn):
    if not len(F) or not len(Gn):
        return pd.DataFrame(), pd.DataFrame()
    F = F.copy()
    F["variant"] = np.where(F.method.str.startswith("physics_"), F.method.str.replace("physics_", ""), "base")
    F["fid_method"] = F.method
    F["method"] = np.where(F.method.str.startswith("physics_"), "physics", F.method)
    g = Gn[(Gn.ratio == 1.0) & Gn.metric.isin(["asym", "rho_storm"]) & Gn.model.isin(["xgb", "ridge"])]
    g48 = g[g.lead == 48].assign(leads="48")
    gall = g.groupby(["exp", "seed", "model", "method", "variant", "metric"], as_index=False).gain.mean().assign(leads="all")
    G = pd.concat([g48[gall.columns], gall], ignore_index=True)
    fcols = [c for c in FID if c in F]
    rows_df = G.merge(F[["exp", "seed", "method", "variant", "fid_method"] + fcols], on=["exp", "seed", "method", "variant"])
    out = []
    pools = [(e, rows_df[rows_df.exp == e]) for e in sorted(rows_df.exp.unique())] + [("all", rows_df)]
    for exp, R in pools:
        for (model, leads, met), sub in R.groupby(["model", "leads", "metric"]):
            mm = sub.groupby("fid_method")[fcols + ["gain"]].mean()
            for f in fcols:
                for level, x, y in (("rows", sub[f].to_numpy(), sub.gain.to_numpy()),
                                    ("method_means", mm[f].to_numpy(), mm.gain.to_numpy())):
                    ok = np.isfinite(x) & np.isfinite(y)
                    n = int(ok.sum())
                    if n >= 3 and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                        sp, pe = st.spearmanr(x[ok], y[ok]), st.pearsonr(x[ok], y[ok])
                        vals = (sp.statistic, sp.pvalue, pe.statistic, pe.pvalue)
                    else:
                        vals = (np.nan,) * 4
                    out.append(dict(exp=exp, model=model, leads=leads, gain_metric=met, fidelity=f, level=level, n=n,
                                    spearman=vals[0], spearman_p=vals[1], pearson=vals[2], pearson_p=vals[3],
                                    caveat="storm-identity-confounded" if f in ("prop_auc", "disc_auc_grouped_xgb") else ""))
    return pd.DataFrame(out), rows_df


# ============================================================================ 11. leakage
def leakage(C, M):
    rows = []
    if len(C):
        for exp, g in C.groupby("exp"):
            rows.append(dict(table="overlap", exp=exp, seeds_checked=g.seed.nunique(), fold_rows=len(g),
                             max_overlap=int(g.overlap.max()), ok=bool(g.overlap.max() == 0),
                             min_train_storms=g.train_storms.min(), min_test_storms=g.test_storms.min(),
                             n_test_min=g.n_test.min(), n_test_max=g.n_test.max(), n_train_min=g.n_train.min(),
                             n_train_max=g.n_train.max()))
    if len(M):
        b = M[M.method.isin(["baseline", "baseline_long"])]
        a = b.groupby(["exp", "model", "lead", "method"]).agg(
            n_seeds=("seed", "nunique"), asym=("asym", "mean"), mae=("mae", "mean"), rmse=("rmse", "mean"),
            mae_truth=("mae_truth", "mean"), rho_storm=("rho_storm", "mean"), rec_top10=("rec_top10", "mean"),
            mean_pred=("mean_pred", "mean"), mean_y=("mean_y", "mean")).reset_index()
        rows += [dict(table="baseline_sanity") | r for r in a.to_dict("records")]
    return pd.DataFrame(rows)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(HERE / "results" / "raw"))
    ap.add_argument("--out", default=str(HERE / "results" / "stats"))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--include-smoke", action="store_true", help="testing only: keep smoke_* files, strip the prefix")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    M, S, F, C = load(raw, a.include_smoke)
    if not len(M):
        log(f"no completed non-smoke seeds in {raw}; nothing to do")
        return 0
    log("loaded: " + ", ".join(f"{e}={n}" for e, n in M.groupby("exp").seed.nunique().items()) +
        f" seeds; storms rows {len(S)}, fidelity rows {len(F)}, checks rows {len(C)}")

    safe_write(summary(M), out, "summary.csv")

    L = pd.concat([paired_long(M, PAIRED_METRICS, "baseline"),
                   paired_long(M, PAIRED_METRICS, "baseline_long", LONG_REF)], ignore_index=True)
    P = paired_table(L)
    safe_write(P, out, "paired_vs_baseline.csv")

    Bt, DM = storm_tests(S, M, a.boot)
    safe_write(Bt, out, "storm_bootstrap.csv")
    safe_write(DM, out, "diebold_mariano.csv")

    Rk, Pw = friedman(M)
    safe_write(Rk, out, "friedman_ranks.csv")
    safe_write(Pw, out, "friedman_nemenyi.csv")

    safe_write(disagreements(P, Bt, DM), out, "test_disagreement.csv")

    Gn = gains(M)
    safe_write(info_vs_recycle(Gn), out, "info_vs_recycle.csv")
    safe_write(scarcity(Gn), out, "scarcity.csv")
    safe_write(misspec(M), out, "misspec.csv")
    fg, fr = fidelity_vs_gain(F, Gn)
    safe_write(fg, out, "fidelity_vs_gain.csv")
    safe_write(fr, out, "fidelity_gain_rows.csv")
    lk = leakage(C, M)
    safe_write(lk, out, "leakage.csv")
    if len(lk) and "max_overlap" in lk and (lk.max_overlap.fillna(0) > 0).any():
        log("WARNING: train/test storm overlap > 0 in some fold (see leakage.csv)")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
