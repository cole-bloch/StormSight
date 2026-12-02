"""Figures and markdown tables for the synthetic-data study (Chat C).

    .venv/bin/python Cole_Milestone_2/synthetic_study/report.py

Reads every complete, non-smoke seed in results/raw/ (a seed counts only once its _metrics.parquet exists) and,
where available, Chat B's results/stats/*.csv. If a stats file is missing, the figure/table computes what it needs
from raw. Every figure and table is wrapped so that one failure prints a warning and the rest still run.

Outputs
  figures/fig1_metric_vs_ratio.{png,pdf}            metric vs synthetic ratio, main, lead 48 (+ GRU column)
  figures/fig1b_metric_vs_ratio_by_lead.{png,pdf}   asym gain (%) vs ratio, lead x model
  figures/fig2_mc_distributions.{png,pdf}           per-seed delta asym (cond - baseline), ratios 5 and 1
  figures/fig3_cd_diagram.{png,pdf}                 Friedman/Nemenyi critical-difference diagram, ratio 5, asym
  figures/fig4_calibration.{png,pdf}                reliability curves + prediction histograms, ratio 5
  figures/fig5_gain_vs_storms.{png,pdf}             gain vs number of real storms (15/30/46)
  figures/fig6_fidelity_vs_gain.{png,pdf}           fidelity measures vs ratio-1 gain, xgb, lead 48
  figures/fig7_misspec.{png,pdf}                    physics base/flat/steep vs baseline
  results/tables/table_main_<model>_<lead>.md, table_gru.md, table_scarcity.md, table_synthetic_sizes.md, table_tests.md

Conventions
  * Δ = cond − baseline, paired by (exp, seed, model, lead).
  * "gain" is sign-aware, so positive always means the synthetic data helped:
    asym / mae_truth gain % = 100·(baseline − cond)/baseline per seed; Δrho_storm = cond − baseline.
  * Line/point bands in fig1, fig1b, fig5, fig7 are 95% confidence intervals of the Monte Carlo MEAN
    (mean ± t_{0.975,n−1}·sd/√n over seeds). The per-seed spread is in fig2 (violins) and in the tables
    ([2.5%, 97.5%] percentiles over seeds).
Environment overrides (for testing): REPORT_RAW, REPORT_STATS, REPORT_FIG, REPORT_TAB.
"""
import os
import sys
import traceback
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
import numpy as np                                  # noqa: E402
import pandas as pd                                 # noqa: E402
from matplotlib.lines import Line2D                 # noqa: E402
from scipy import stats as st                       # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("REPORT_RAW", HERE / "results" / "raw"))
STATS = Path(os.environ.get("REPORT_STATS", HERE / "results" / "stats"))
FIG = Path(os.environ.get("REPORT_FIG", HERE / "figures"))
TAB = Path(os.environ.get("REPORT_TAB", HERE / "results" / "tables"))

LEAD = 48
RATIOS = [0.5, 1, 2, 5, 10]
METHODS = ["perturb", "redraw", "physics", "recycled", "copula", "smote"]
INFO, RECYCLE = ["perturb", "redraw", "physics"], ["recycled", "copula"]
LOWER = {"asym", "mae", "rmse", "mae_truth", "ece"}
N_STORMS = {"scarce15": 15, "scarce30": 30, "main": 46}
MIN_BIN_N = 50

# ----------------------------------------------------------------------------- style
# Categorical slots 1-6 of the validated reference palette (adjacent CVD ΔE ≥ 9.1, normal-vision ΔE ≥ 19.6);
# every series also carries a distinct marker + line style, so identity never rests on colour alone.
# "Adds info" = solid, "recycles" = dashed, SMOTE (tail-targeting extra, neither group) = dash-dot,
# baselines black / grey.
STYLE = {
    "baseline":      dict(c="#1a1a1a", ls="-",  m="o", lab="M1 baseline"),
    "baseline_long": dict(c="#8c8c8c", ls=":",  m="o", lab="M1′ baseline (compute-matched)"),
    "perturb":       dict(c="#2a78d6", ls="-",  m="o", lab="M2 perturb"),
    "redraw":        dict(c="#eb6834", ls="-",  m="s", lab="M2b redraw"),
    "physics":       dict(c="#1baf7a", ls="-",  m="^", lab="M3 physics"),
    "recycled":      dict(c="#eda100", ls="--", m="v", lab="M4 recycled"),
    "copula":        dict(c="#e87ba4", ls="--", m="D", lab="M5 copula"),
    "smote":         dict(c="#008300", ls="-.", m="P", lab="M6 SMOTE"),
    "physics_flat":  dict(c="#6250d6", ls="-",  m="<", lab="M3 physics, flat (slope −30%)"),
    "physics_steep": dict(c="#e34948", ls="-",  m=">", lab="M3 physics, steep (slope +30%)"),
}
SHORT = {"baseline_long": "M1′ baseline (c-m)"}
MET_LAB = {"asym": "asymmetric loss (α=2)", "rho_storm": "within-storm Spearman ρ", "mae_truth": "MAE vs noise-free truth",
           "rec_top10": "top-10% recall", "ece": "ECE"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#6b6b6b",
    "axes.grid": True, "grid.color": "#e4e4e1", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "lines.markersize": 5, "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


def lab(c):
    return STYLE.get(c, {}).get("lab", c)


def sty(c):
    return STYLE.get(c, dict(c="#555555", ls="-", m="o", lab=c))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote figures/{name}.png/.pdf")


def focus(ax, vals, off=("smote",), factor=2.5, unit="", ytop=0.97, include_zero=True):
    """Zoom the y-axis to every series except `off` (SMOTE) when including it would stretch the axis more than
    `factor`x, and print the off-scale series' range in the corner so it is never silently hidden.
    vals: {cond: iterable of plotted y values (means and interval ends)}.
    include_zero=False for absolute metrics (forcing 0 into the axis flattens every line)."""
    keep = np.array([v for c, xs in vals.items() if c not in off for v in np.ravel(xs)], float)
    offv = np.array([v for c, xs in vals.items() if c in off for v in np.ravel(xs)], float)
    keep, offv = keep[np.isfinite(keep)], offv[np.isfinite(offv)]
    if not len(keep):
        return
    lo, hi = (min(keep.min(), 0), max(keep.max(), 0)) if include_zero else (keep.min(), keep.max())
    span = (hi - lo) or abs(hi) or 1.0
    lo, hi = lo - 0.12 * span, hi + 0.18 * span
    if not len(offv) or max(offv.max(), hi) - min(offv.min(), lo) < factor * (hi - lo):
        if not include_zero and not len(offv):
            ax.set_ylim(lo, hi)
        return
    hi += 0.12 * span                                   # headroom for the note, which always sits at the top
    ax.set_ylim(lo, hi)
    up = np.median(offv) > hi
    names = ", ".join(lab(c) for c in off if c in vals)
    ax.annotate(f"{'↑' if up else '↓'} {names} off-scale: {offv.min():.3g} to {offv.max():.3g}{unit}",
                xy=(0.98, ytop), xycoords="axes fraction", ha="right", va="top",
                fontsize=6.5, color="#52514e",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d5d5d0", lw=0.6, alpha=0.9))


def legend_below(fig, conds, ncol=4, extra=()):
    h = [Line2D([], [], color=sty(c)["c"], ls=sty(c)["ls"], marker=sty(c)["m"], label=lab(c)) for c in conds]
    fig.legend(handles=h + list(extra), loc="outside lower center", ncol=ncol, frameon=False)


# ----------------------------------------------------------------------------- data
def load(kind, complete=None):
    out = []
    for f in sorted(RAW.glob(f"*_{kind}.parquet")):
        tag = f.name[: -len(f"_{kind}.parquet")]
        if tag.startswith("smoke_") or ".tmp" in f.name:
            continue
        if complete is not None and tag not in complete:
            continue
        try:
            out.append(pd.read_parquet(f))
        except Exception as e:                      # a file mid-write: skip it this run
            print(f"  [warn] could not read {f.name}: {e}")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def add_cond(df):
    if df.empty:
        return df
    df = df.copy()
    v = df["variant"].astype(str)
    df["cond"] = np.where(v.isin(["-", "base"]), df["method"], df["method"] + "_" + v)
    df["ratio"] = df["ratio"].astype(float)
    return df


def read_stats(name):
    f = STATS / name
    if not f.exists():
        return None
    try:
        return pd.read_csv(f)
    except Exception as e:
        print(f"  [warn] could not read {f}: {e}")
        return None


def paired(M, metric, ref="baseline"):
    """One row per (exp, seed, model, lead, condition) with the paired difference to `ref`."""
    k = ["exp", "seed", "model", "lead"]
    R = M.loc[M.method == ref, k + [metric]].rename(columns={metric: "ref"})
    C = M.loc[M.method != ref, k + ["cond", "method", "variant", "ratio", metric]].rename(columns={metric: "val"})
    P = C.merge(R, on=k)
    P["diff"] = P.val - P.ref
    if metric in LOWER:
        P["gain"] = -P["diff"]
        P["gain_pct"] = 100 * (P.ref - P.val) / P.ref
    else:
        P["gain"] = P["diff"]
        P["gain_pct"] = P["diff"]                    # rho etc.: plain difference (already on a 0-1 scale)
    return P


def mci(x):
    """mean, 95% CI of the mean (t), 2.5/97.5 percentiles, sd, n (NaNs dropped)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, plo=np.nan, phi=np.nan, sd=np.nan, n=0)
    m, sd = x.mean(), (x.std(ddof=1) if n > 1 else np.nan)
    h = st.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    return dict(mean=m, lo=m - h, hi=m + h, plo=np.percentile(x, 2.5), phi=np.percentile(x, 97.5), sd=sd, n=n)


def summarise(df, by, col):
    rows = [{**dict(zip(by, k if isinstance(k, tuple) else (k,))), **mci(g[col])} for k, g in df.groupby(by)]
    return pd.DataFrame(rows)


def conds_present(df, order=("baseline", "baseline_long", *METHODS, "physics_flat", "physics_steep")):
    have = set(df["cond"]) if "cond" in df else set()
    return [c for c in order if c in have]


def log_ratio_axis(ax, ratios=RATIOS):
    ax.set_xscale("log")
    ax.set_xticks(ratios)
    ax.set_xticklabels([f"{r:g}" for r in ratios])
    ax.minorticks_off()
    ax.set_xlim(min(ratios) / 1.35, max(ratios) * 1.35)


# ----------------------------------------------------------------------------- figure 1
def fig1(M):
    metrics = ["asym", "rho_storm", "mae_truth"]
    panels = [(e, m) for e, m in (("main", "ridge"), ("main", "xgb"), ("main_gru", "gru"))
              if ((M.exp == e) & (M.model == m)).any()]
    if not panels:
        print("  [skip] fig1: no main/main_gru data"); return
    D = M[M.lead == LEAD]
    fig, axes = plt.subplots(len(metrics), len(panels), figsize=(3.0 * len(panels), 2.4 * len(metrics)),
                             squeeze=False, constrained_layout=True)
    shown = set()
    for j, (e, mod) in enumerate(panels):
        d = D[(D.exp == e) & (D.model == mod)]
        nseed = d.seed.nunique()
        ratios = sorted(d.loc[d.ratio > 0, "ratio"].unique())
        for i, met in enumerate(metrics):
            ax = axes[i, j]
            vals = {}
            for c in ("baseline", "baseline_long"):
                s = mci(d.loc[d.cond == c, met])
                if s["n"]:
                    vals[c] = [s["mean"], s["lo"], s["hi"]]
                    ax.axhline(s["mean"], color=sty(c)["c"], ls=sty(c)["ls"], lw=1.3, zorder=3)
                    if c == "baseline":
                        ax.axhspan(s["lo"], s["hi"], color=sty(c)["c"], alpha=0.10, lw=0)
                    shown.add(c)
            for c in METHODS:
                g = d[d.cond == c]
                if g.empty:
                    continue
                S = summarise(g, ["ratio"], met).sort_values("ratio")
                s = sty(c)
                ax.plot(S.ratio, S["mean"], color=s["c"], ls=s["ls"], marker=s["m"], ms=4.5, zorder=4)
                ax.fill_between(S.ratio, S.lo, S.hi, color=s["c"], alpha=0.12, lw=0)
                vals[c] = [S["mean"], S.lo, S.hi]
                shown.add(c)
            focus(ax, vals, factor=1.6, include_zero=False)
            log_ratio_axis(ax, ratios if e == "main_gru" else RATIOS)
            if i == 0:
                ax.set_title(f"{mod}  ({e}, lead {LEAD} h, {nseed} seeds)")
            if j == 0:
                ax.set_ylabel(MET_LAB[met] + ("  ↓" if met in LOWER else "  ↑"))
            if i == len(metrics) - 1:
                ax.set_xlabel("synthetic : real ratio (log)")
    fig.suptitle("Metric vs synthetic ratio (mean over Monte Carlo seeds, band = 95% CI of the mean)", fontsize=9.5)
    legend_below(fig, [c for c in STYLE if c in shown], ncol=4)
    save(fig, "fig1_metric_vs_ratio")


def fig1b(M):
    P = paired(M[M.exp.isin(["main", "main_gru"])], "asym")
    P = P[P.cond.isin(METHODS + ["baseline_long"])]
    if P.empty:
        print("  [skip] fig1b: no paired data"); return
    models = [m for m in ("ridge", "xgb", "gru") if (P.model == m).any()]
    leads = [L for L in (72, 48, 24) if (P.lead == L).any()]
    fig, axes = plt.subplots(len(leads), len(models), figsize=(3.0 * len(models), 2.3 * len(leads)),
                             squeeze=False, constrained_layout=True)
    for i, L in enumerate(leads):
        for j, mod in enumerate(models):
            ax = axes[i, j]
            d = P[(P.lead == L) & (P.model == mod)]
            ax.axhline(0, color="#1a1a1a", lw=1)
            vals = {}
            bl = d[d.cond == "baseline_long"]
            if not bl.empty:
                s = mci(bl.gain_pct)
                ax.axhline(s["mean"], color=sty("baseline_long")["c"], ls=":", lw=1.3)
                vals["baseline_long"] = [s["mean"]]
            for c in METHODS:
                g = d[d.cond == c]
                if g.empty:
                    continue
                S = summarise(g, ["ratio"], "gain_pct").sort_values("ratio")
                s = sty(c)
                ax.plot(S.ratio, S["mean"], color=s["c"], ls=s["ls"], marker=s["m"], ms=4)
                ax.fill_between(S.ratio, S.lo, S.hi, color=s["c"], alpha=0.12, lw=0)
                vals[c] = [S["mean"], S.lo, S.hi]
            focus(ax, vals, unit="%")
            log_ratio_axis(ax, sorted(d.loc[d.ratio > 0, "ratio"].unique()) or RATIOS)
            if i == 0:
                ax.set_title(mod)
            if j == 0:
                ax.set_ylabel(f"lead {L} h\nasym gain vs M1 (%)")
            if i == len(leads) - 1:
                ax.set_xlabel("synthetic : real ratio (log)")
    fig.suptitle("Asymmetric-loss gain over baseline, 100·(M1 − cond)/M1 per seed (> 0 = synthetic helps; band = 95% CI)",
                 fontsize=9.5)
    legend_below(fig, ["baseline_long"] + METHODS, ncol=4)
    save(fig, "fig1b_metric_vs_ratio_by_lead")


# ----------------------------------------------------------------------------- figure 2
def fig2(M):
    P = paired(M[M.exp.isin(["main", "main_gru"])], "asym")
    P = P[(P.lead == LEAD)]
    models = [m for m in ("ridge", "xgb", "gru") if (P.model == m).any()]
    rows = [r for r in (5.0, 1.0) if np.isclose(P.ratio, r).any()]
    if not models or not rows:
        print("  [skip] fig2: no paired data at ratios 5/1"); return
    order = ["baseline_long"] + METHODS
    fig, axes = plt.subplots(len(rows), len(models), figsize=(3.3 * len(models), 2.9 * len(rows)),
                             squeeze=False, constrained_layout=True)
    for i, r in enumerate(rows):
        for j, mod in enumerate(models):
            ax = axes[i, j]
            d = P[(P.model == mod) & ((np.isclose(P.ratio, r) & P.cond.isin(METHODS)) | (P.cond == "baseline_long"))]
            cs = [c for c in order if (d.cond == c).any()]
            data = [d.loc[d.cond == c, "diff"].dropna().to_numpy() for c in cs]
            ok = [k for k, x in enumerate(data) if len(x) >= 2 and np.ptp(x) > 0]
            ax.axhline(0, color="#1a1a1a", lw=1, zorder=1)
            if ok:
                vp = ax.violinplot([data[k] for k in ok], positions=ok, widths=0.8, showextrema=False)
                for body, k in zip(vp["bodies"], ok):
                    body.set_facecolor(sty(cs[k])["c"]); body.set_edgecolor(sty(cs[k])["c"]); body.set_alpha(0.35)
            for k, (c, x) in enumerate(zip(cs, data)):
                if not len(x):
                    continue
                q1, med, q3 = np.percentile(x, [25, 50, 75])
                ax.vlines(k, q1, q3, color=sty(c)["c"], lw=3, zorder=3)
                ax.scatter([k], [med], color="white", edgecolor=sty(c)["c"], s=18, zorder=4, marker="o")
                ax.scatter([k], [x.mean()], color=sty(c)["c"], s=14, zorder=5, marker="_", linewidths=1.5)
                better = 100 * np.mean(x < 0)
                ax.annotate(f"{better:.0f}%", (k, 1.0), xycoords=("data", "axes fraction"), ha="center", va="top",
                            fontsize=6.5, color="#52514e")
            focus(ax, dict(zip(cs, data)), ytop=0.88)
            ax.set_xticks(range(len(cs)))
            ax.set_xticklabels([lab(c).split(" (")[0].replace("M1′ baseline", "M1′") for c in cs], rotation=40, ha="right")
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(f"{mod}, lead {LEAD} h", pad=10)
            if j == 0:
                ax.set_ylabel(f"ratio {r:g}\nΔ asym = cond − M1  (< 0 better)")
    fig.suptitle("Per-seed Monte Carlo distribution of Δ asym loss (violin; bar = IQR, ○ = median, — = mean)\n"
                 "Top numbers = % of seeds improved. M1′ has no ratio and appears in both rows.", fontsize=8.5)
    save(fig, "fig2_mc_distributions")


# ----------------------------------------------------------------------------- figure 3
def friedman_from_raw(M, exp, model, ratio=5.0, metric="asym"):
    d = M[(M.exp == exp) & (M.model == model) & (M.lead == LEAD)
          & (((M.ratio == 0) & M.cond.isin(["baseline", "baseline_long"])) | (np.isclose(M.ratio, ratio) & M.cond.isin(METHODS)))]
    W = d.pivot_table(index="seed", columns="cond", values=metric).dropna()
    if W.shape[0] < 2 or W.shape[1] < 3:
        return None
    X = W.to_numpy() if metric in LOWER else -W.to_numpy()
    R = st.rankdata(X, axis=1)
    N, k = X.shape
    avg = R.mean(0)
    try:
        chi2, p = st.friedmanchisquare(*X.T)
    except Exception:
        chi2, p = np.nan, np.nan
    cd = st.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    return dict(conds=list(W.columns), ranks=avg, cd=cd, N=N, k=k, chi2=chi2, p=p, src="report.py (from raw)")


def friedman_from_stats(R, exp, model, ratio=5.0, metric="asym", n_raw=None):
    if R is None:
        return None
    need = {"exp", "model", "lead", "ratio", "metric", "cond", "avg_rank"}
    if not need <= set(R.columns):
        print(f"  [warn] friedman_ranks.csv lacks {need - set(R.columns)}; computing from raw")
        return None
    d = R[(R.exp == exp) & (R.model == model) & (R.lead == LEAD) & np.isclose(R.ratio, ratio) & (R.metric == metric)]
    if d.empty:
        return None
    col = lambda *names: next((d[n].iloc[0] for n in names if n in d), np.nan)   # noqa: E731
    k = int(col("k")) if np.isfinite(col("k")) else len(d)
    N = col("N", "n_blocks", "n_seeds")
    if n_raw is not None and np.isfinite(N) and N < n_raw:
        print(f"  [info] fig3 {exp}/{model}: Chat B's Friedman file is stale (N={N:.0f} < {n_raw} seeds in raw); "
              "computing from raw. Re-run stats.py, then report.py.")
        return None
    cd = col("CD", "cd")
    if not np.isfinite(cd) and np.isfinite(N):
        cd = st.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N))
    return dict(conds=list(d.cond), ranks=d.avg_rank.to_numpy(float), cd=cd, N=N, k=k,
                chi2=col("chi2", "friedman_chi2"), p=col("p", "friedman_p", "p_friedman"), src="Chat B stats")


def cd_panel(ax, F, title):
    conds, ranks, cd, k = F["conds"], np.asarray(F["ranks"]), F["cd"], F["k"]
    o = np.argsort(ranks)
    conds, ranks = [conds[i] for i in o], ranks[o]
    ax.set_xlim(-2.6, k + 3.6)
    nl = int(np.ceil(len(conds) / 2))
    ax.set_ylim(-(nl + 1.2) * 0.5, 1.15)
    ax.axis("off")
    ax.hlines(0, 1, k, color="#1a1a1a", lw=1)
    for t in range(1, k + 1):
        ax.vlines(t, 0, 0.12, color="#1a1a1a", lw=1)
        ax.text(t, 0.2, str(t), ha="center", va="bottom", fontsize=7.5)
    if np.isfinite(cd):
        ax.hlines(0.85, 1, 1 + cd, color="#1a1a1a", lw=1.6)
        ax.vlines([1, 1 + cd], 0.78, 0.92, color="#1a1a1a", lw=1)
        ax.text(1 + cd / 2, 0.95, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.5)
    for i, (c, r) in enumerate(zip(conds, ranks)):
        left = i < nl
        lvl = -(i + 1) * 0.5 if left else -(len(conds) - i) * 0.5
        x_end = 0.6 if left else k + 0.4
        col = sty(c)["c"]
        ax.plot([r, r, x_end], [0, lvl, lvl], color=col, lw=1.2, ls="-")
        ax.plot([r], [0], marker=sty(c)["m"], color=col, ms=5, zorder=5)
        name = SHORT.get(c, lab(c))
        ax.text(x_end + (-0.1 if left else 0.1), lvl, f"{name}  {r:.2f}" if left else f"{r:.2f}  {name}",
                ha="right" if left else "left", va="center", fontsize=7.5)
    # cliques: maximal runs of consecutive ranks whose spread is < CD (= Nemenyi p ≥ 0.05 for every pair)
    cl = []
    if np.isfinite(cd):
        for a in range(len(ranks)):
            b = a
            while b + 1 < len(ranks) and ranks[b + 1] - ranks[a] < cd:
                b += 1
            if b > a and not any(a >= a2 and b <= b2 for a2, b2 in cl):
                cl.append((a, b))
    for n, (a, b) in enumerate(cl):
        y = -0.12 - 0.11 * n
        ax.hlines(y, ranks[a] - 0.04, ranks[b] + 0.04, color="#1a1a1a", lw=3.2, zorder=6)
    ax.set_title(title, fontsize=8.5, loc="left")


def fig3(M):
    R = read_stats("friedman_ranks.csv")
    panels = [(e, m) for e, m in (("main", "ridge"), ("main", "xgb"), ("main_gru", "gru"))
              if ((M.exp == e) & (M.model == m)).any()]
    Fs = []
    for e, mod in panels:
        n_raw = M.loc[(M.exp == e) & (M.model == mod), "seed"].nunique()
        F = friedman_from_stats(R, e, mod, n_raw=n_raw) or friedman_from_raw(M, e, mod)
        if F is not None:
            Fs.append((e, mod, F))
    if not Fs:
        print("  [skip] fig3: not enough seeds for Friedman"); return
    if R is None:
        print("  [info] fig3: results/stats/friedman_ranks.csv not found, ranks + CD computed from raw")
    fig, axes = plt.subplots(len(Fs), 1, figsize=(7.6, 2.3 * len(Fs)), squeeze=False, constrained_layout=True)
    for ax, (e, mod, F) in zip(axes[:, 0], Fs):
        pstr = f"p = {F['p']:.2g}" if np.isfinite(F["p"]) else "p = n/a"
        cd_panel(ax, F, f"{mod} ({e}), lead {LEAD} h, ratio 5, asym loss: Friedman χ² = {F['chi2']:.1f}, {pstr}, "
                        f"N = {F['N']:.0f} seeds, k = {F['k']}   [{F['src']}]")
    fig.suptitle("Critical-difference diagram (Demšar 2006): average rank across seeds, 1 = lowest loss.\n"
                 "Thick bars join conditions NOT significantly different (Nemenyi, α = 0.05).", fontsize=8.5)
    save(fig, "fig3_cd_diagram")


# ----------------------------------------------------------------------------- figure 4
def fig4(M, Rel):
    if Rel.empty:
        print("  [skip] fig4: no reliability files"); return
    Rel = add_cond(Rel)
    Rel = Rel[(Rel.lead == LEAD) & (((Rel.ratio == 0) & (Rel.cond == "baseline")) |
                                     (np.isclose(Rel.ratio, 5) & Rel.cond.isin(METHODS)))]
    Rel = Rel[Rel.exp.isin(["main", "main_gru"])]
    models = [m for m in ("ridge", "xgb", "gru") if (Rel.model == m).any()]
    if not models:
        print("  [skip] fig4: no ratio-5 reliability data"); return
    Rel = Rel.assign(ny=Rel.n * Rel.y_mean, np_=Rel.n * Rel.p_mean)
    A = Rel.groupby(["model", "cond", "b"], as_index=False)[["n", "ny", "np_"]].sum()
    A["y"], A["p"] = A.ny / A.n, A.np_ / A.n
    A.loc[A.n < MIN_BIN_N, ["y", "p"]] = np.nan          # too few units for a stable bin mean
    E = M[(M.lead == LEAD) & (((M.ratio == 0) & (M.cond == "baseline")) | (np.isclose(M.ratio, 5) & M.cond.isin(METHODS)))]
    E = E.groupby(["model", "cond"]).ece.mean()
    fig, axes = plt.subplots(2, len(models), figsize=(3.4 * len(models), 5.6), squeeze=False,
                             gridspec_kw=dict(height_ratios=[3, 1.3]), constrained_layout=True)
    for j, mod in enumerate(models):
        ax, hx = axes[0, j], axes[1, j]
        ax.plot([0, 1], [0, 1], color="#b5b5b0", lw=1, ls="-", zorder=1)
        for c in ["baseline"] + METHODS:
            d = A[(A.model == mod) & (A.cond == c)].sort_values("b")
            if d.empty:
                continue
            s = sty(c)
            e = E.get((mod, c), np.nan)
            ax.plot(d.p, d.y, color=s["c"], ls=s["ls"], marker=s["m"], ms=3.5, lw=1.4 if c != "baseline" else 2,
                    label=f"{lab(c)}  (ECE {e:.3f})", zorder=4 if c == "baseline" else 3)
            share = d.n / d.n.sum()
            hx.step(d.b * 0.1 + 0.05, share, where="mid", color=s["c"], ls=s["ls"], lw=1.2)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{mod}, lead {LEAD} h, ratio 5")
        ax.set_xlabel("mean prediction ŷ in bin"); ax.set_ylabel("mean observed y in bin")
        ax.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=2.2)
        hx.set_yscale("log"); hx.set_xlim(0, 1)
        hx.set_xlabel("ŷ bin (width 0.1)"); hx.set_ylabel("share of units")
    fig.suptitle("Reliability (n-weighted over seeds; diagonal = perfect calibration; bins with < "
                 f"{MIN_BIN_N} pooled units hidden)\nand the distribution of ŷ. Legend ECE = mean over seeds.", fontsize=8.5)
    save(fig, "fig4_calibration")


# ----------------------------------------------------------------------------- figure 5
def scarcity_frame(M):
    D = M[M.exp.isin(N_STORMS)]
    out = []
    for met in ("asym", "rho_storm"):
        P = paired(D, met)
        P = P[P.cond.isin(METHODS) & P.ratio.isin([1.0, 5.0]) & P.model.isin(["ridge", "xgb"])]
        out.append(P.assign(metric=met, n_storms=P.exp.map(N_STORMS)))
    return pd.concat(out, ignore_index=True)


def fig5(M):
    P = scarcity_frame(M)
    P = P[P.lead == LEAD]
    if P.empty or P.n_storms.nunique() < 1:
        print("  [skip] fig5: no main/scarce data"); return
    models = [m for m in ("ridge", "xgb") if (P.model == m).any()]
    rows = [(met, r) for met in ("asym", "rho_storm") for r in (1.0, 5.0)]
    fig, axes = plt.subplots(len(rows), len(models), figsize=(3.6 * len(models), 2.2 * len(rows)),
                             squeeze=False, constrained_layout=True, sharex=True)
    ns_all = sorted(P.n_storms.unique())
    offs = dict(zip(METHODS, np.linspace(-0.12, 0.12, len(METHODS))))
    for i, (met, r) in enumerate(rows):
        for j, mod in enumerate(models):
            ax = axes[i, j]
            ax.axhline(0, color="#1a1a1a", lw=1)
            d = P[(P.metric == met) & np.isclose(P.ratio, r) & (P.model == mod)]
            vals = {}
            for c in METHODS:
                g = d[d.cond == c]
                if g.empty:
                    continue
                S = summarise(g, ["n_storms"], "gain_pct").sort_values("n_storms")
                x = np.log(S.n_storms) + offs[c]
                s = sty(c)
                ax.errorbar(x, S["mean"], yerr=[S["mean"] - S.lo, S.hi - S["mean"]], color=s["c"], ls=s["ls"],
                            marker=s["m"], ms=4, lw=1.2, capsize=0, elinewidth=1)
                vals[c] = [S["mean"], S.lo, S.hi]
            focus(ax, vals, unit="%" if met == "asym" else "")
            ax.set_xticks(np.log(ns_all)); ax.set_xticklabels([str(n) for n in ns_all])
            if i == 0:
                ax.set_title(f"{mod}, lead {LEAD} h")
            if j == 0:
                ax.set_ylabel(("asym gain (%)" if met == "asym" else "Δ within-storm ρ") + f"\nratio {r:g}")
            if i == len(rows) - 1:
                ax.set_xlabel("real storms in the training world (log)")
    fig.suptitle("Does synthetic data help more when real storms are scarce?\nGain over M1 (> 0 = helps), "
                 "mean ± 95% CI over seeds", fontsize=9)
    legend_below(fig, METHODS, ncol=6)
    save(fig, "fig5_gain_vs_storms")


# ----------------------------------------------------------------------------- figure 6
def fig6(M, Fid, model="xgb"):
    if Fid.empty:
        print("  [skip] fig6: no fidelity files"); return
    Fid = Fid[Fid.exp == "main"]
    P = paired(M[(M.exp == "main") & (M.model == model) & (M.lead == LEAD)], "asym")
    P = P[np.isclose(P.ratio, 1)][["seed", "cond", "gain_pct"]].rename(columns={"cond": "method"})
    D = Fid.merge(P, on=["seed", "method"])
    if D.empty:
        print("  [skip] fig6: fidelity and ratio-1 gains do not overlap"); return
    measures = [(m, t) for m, t in (("prop_auc", "propensity AUC (0.5 = indistinguishable)"),
                                    ("ks_mean", "mean KS statistic over features"),
                                    ("corr_dist", "correlation-matrix distance")) if m in D]
    fig, axes = plt.subplots(1, len(measures), figsize=(3.3 * len(measures), 3.2), squeeze=False, constrained_layout=True,
                             sharey=True)
    order = [c for c in (*METHODS, "physics_flat", "physics_steep") if (D.method == c).any()]
    for ax, (m, title) in zip(axes[0], measures):
        ax.axhline(0, color="#1a1a1a", lw=1)
        means = D.groupby("method")[[m, "gain_pct"]].mean().reindex(order)
        for c in order:
            g = D[D.method == c]
            s = sty(c)
            ax.scatter(g[m], g.gain_pct, color=s["c"], s=6, alpha=0.18, lw=0, marker=s["m"])
        for c in order:
            s = sty(c)
            ax.scatter(means.loc[c, m], means.loc[c, "gain_pct"], color=s["c"], s=60, marker=s["m"],
                       edgecolor="white", linewidth=1.2, zorder=5)
        ok = means.dropna()
        rho_m = st.spearmanr(ok[m], ok.gain_pct).statistic if len(ok) >= 3 else np.nan
        dd = D[[m, "gain_pct"]].dropna()
        rho_r = st.spearmanr(dd[m], dd.gain_pct).statistic if len(dd) >= 3 else np.nan
        ok2 = ok.drop(index="smote", errors="ignore")
        rho_x = st.spearmanr(ok2[m], ok2.gain_pct).statistic if len(ok2) >= 3 else np.nan
        ax.set_title(f"Spearman ρ: means {rho_m:+.2f} (n={len(ok)}), w/o SMOTE {rho_x:+.2f}\n"
                     f"seed×method rows {rho_r:+.2f} (n={len(dd)})", fontsize=7)
        ax.set_xlabel(title)
    axes[0, 0].set_ylabel(f"asym gain over M1 at ratio 1 (%)\n{model}, lead {LEAD} h")
    fig.suptitle("Is synthetic fidelity related to usefulness? Fidelity is measured on fold 0, ratio-1-sized synthetic "
                 "data (faint = seeds, large = method mean)", fontsize=8.5)
    legend_below(fig, order, ncol=4)
    save(fig, "fig6_fidelity_vs_gain")


# ----------------------------------------------------------------------------- figure 7
def fig7(M):
    D = M[(M.exp == "main") & (M.lead == LEAD)]
    vs = ["physics", "physics_flat", "physics_steep"]
    rows = []
    for met in ("asym", "rho_storm"):
        P = paired(D, met)
        rows.append(P[P.cond.isin(vs) & P.ratio.isin([1.0, 5.0])].assign(metric=met))
    P = pd.concat(rows)
    if not P.cond.isin(vs[1:]).any():
        print("  [skip] fig7: no misspecification conditions"); return
    models = [m for m in ("ridge", "xgb") if (P.model == m).any()]
    fig, axes = plt.subplots(2, len(models), figsize=(3.5 * len(models), 4.6), squeeze=False, constrained_layout=True)
    offs = dict(zip(vs, (-0.18, 0, 0.18)))
    for i, met in enumerate(("asym", "rho_storm")):
        for j, mod in enumerate(models):
            ax = axes[i, j]
            ax.axhline(0, color="#1a1a1a", lw=1)
            d = P[(P.metric == met) & (P.model == mod)]
            for c in vs:
                S = summarise(d[d.cond == c], ["ratio"], "gain_pct").sort_values("ratio") if (d.cond == c).any() else None
                if S is None or S.empty:
                    continue
                x = np.arange(len(S)) + offs[c]
                s = sty(c)
                ax.errorbar(x, S["mean"], yerr=[S["mean"] - S.lo, S.hi - S["mean"]], color=s["c"], marker=s["m"],
                            ls="none", ms=6, elinewidth=1.4)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["ratio 1", "ratio 5"]); ax.set_xlim(-0.6, 1.6)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(f"{mod}, lead {LEAD} h")
            if j == 0:
                ax.set_ylabel("asym gain over M1 (%)" if met == "asym" else "Δ within-storm ρ vs M1")
    fig.suptitle("Physics pretraining under a misspecified fragility curve (mean ± 95% CI over seeds)", fontsize=9)
    legend_below(fig, vs, ncol=3)
    save(fig, "fig7_misspec")


# ----------------------------------------------------------------------------- tables
def fmt(v, d=3):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


DIG = {"asym": 4, "mae_truth": 4, "rho_storm": 3, "rec_top10": 3, "ece": 4}


def write_md(name, text):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text(text)
    print(f"  wrote results/tables/{name}")


def cond_rows(d):
    """(cond, ratio) in display order."""
    out = []
    for c in ("baseline", "baseline_long", *METHODS, "physics_flat", "physics_steep"):
        for r in sorted(d.loc[d.cond == c, "ratio"].unique()):
            out.append((c, r))
    return out


def metric_table(d, metrics=("asym", "mae_truth", "rho_storm", "rec_top10", "ece"), sizes=True):
    rows = cond_rows(d)
    S = {(c, r): {m: mci(d.loc[(d.cond == c) & np.isclose(d.ratio, r), m]) for m in metrics} for c, r in rows}
    best = {}
    for m in metrics:
        vals = {k: S[k][m]["mean"] for k in rows if np.isfinite(S[k][m]["mean"])}
        if vals:
            best[m] = (min if m in LOWER else max)(vals, key=vals.get)
    hdr = ["Method", "Ratio"] + [f"{m} {'↓' if m in LOWER else '↑'}" for m in metrics]
    if sizes:
        hdr += ["syn:real", "syn units / fold"]
    hdr += ["seeds"]
    lines = ["| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * 2 + ["---:"] * (len(hdr) - 2)) + "|"]
    for k in rows:
        c, r = k
        g = d[(d.cond == c) & np.isclose(d.ratio, r)]
        cells = [lab(c), "–" if r == 0 else f"{r:g}"]
        for m in metrics:
            s, dg = S[k][m], DIG.get(m, 3)
            txt = f"{fmt(s['mean'], dg)} ({fmt(s['sd'], dg)}) [{fmt(s['plo'], dg)}, {fmt(s['phi'], dg)}]"
            cells.append(f"**{txt}**" if best.get(m) == k else txt)
        if sizes:
            cells += [fmt(g.syn_to_real.mean(), 2) if "syn_to_real" in g else "–",
                      f"{g.n_syn_per_fold.mean():,.0f}" if "n_syn_per_fold" in g else "–"]
        cells.append(str(g.seed.nunique()))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


NOTE = ("Cells: mean (sd) [2.5%, 97.5%] over Monte Carlo seeds. Bold = best mean in the column. "
        "↓ lower is better, ↑ higher is better.")


def tables_main(M):
    for mod in ("ridge", "xgb"):
        for L in (72, 48, 24):
            d = M[(M.exp == "main") & (M.model == mod) & (M.lead == L)]
            if d.empty:
                continue
            write_md(f"table_main_{mod}_{L}.md",
                     f"**exp = main, model = {mod}, lead = {L} h** ({d.seed.nunique()} seeds). {NOTE}\n\n"
                     + metric_table(d) + "\n")


def table_gru(M):
    d0 = M[(M.exp == "main_gru") & (M.model == "gru")]
    if d0.empty:
        print("  [skip] table_gru: no main_gru data"); return
    parts = [f"**exp = main_gru, model = gru** ({d0.seed.nunique()} seeds). {NOTE}\n"]
    for L in (48, 72, 24):
        d = d0[d0.lead == L]
        if not d.empty:
            parts.append(f"\n*Lead {L} h*\n\n" + metric_table(d) + "\n")
    write_md("table_gru.md", "\n".join(parts))


def table_scarcity(M):
    P = scarcity_frame(M)
    if P.empty:
        print("  [skip] table_scarcity: no data"); return
    ns_all = sorted(P.n_storms.unique())
    parts = ["Gain over M1 at lead 48 h, mean [95% CI of the mean] over seeds, (% of seeds improved). "
             "asym: 100·(M1 − cond)/M1 per seed; ρ: cond − M1. Positive = synthetic helps. "
             "The 15/30-storm worlds are independent seeds from the 46-storm (main) worlds. "
             "Welch t and Mann-Whitney tests for 15 vs 46 are in Chat B's `results/stats/scarcity.csv`.\n"]
    for met, title in (("asym", "Asymmetric-loss gain (%)"), ("rho_storm", "Δ within-storm Spearman ρ")):
        dg = 1 if met == "asym" else 3
        hdr = ["Model", "Method", "Ratio"] + [f"{n} storms" for n in ns_all]
        lines = [f"\n**{title}**\n", "| " + " | ".join(hdr) + " |", "|---|---|---|" + "---:|" * len(ns_all)]
        d = P[(P.metric == met) & (P.lead == LEAD)]
        for mod in ("ridge", "xgb"):
            for c in METHODS:
                for r in (1.0, 5.0):
                    g = d[(d.model == mod) & (d.cond == c) & np.isclose(d.ratio, r)]
                    if g.empty:
                        continue
                    cells = [mod, lab(c), f"{r:g}"]
                    for n in ns_all:
                        x = g.loc[g.n_storms == n, "gain_pct"]
                        s = mci(x)
                        cells.append("–" if not s["n"] else
                                     f"{fmt(s['mean'], dg)} [{fmt(s['lo'], dg)}, {fmt(s['hi'], dg)}] ({100 * np.mean(x > 0):.0f}%)")
                    lines.append("| " + " | ".join(cells) + " |")
        parts.append("\n".join(lines))
    write_md("table_scarcity.md", "\n".join(parts) + "\n")


def table_sizes(M):
    d = M[(M.ratio > 0) & (M.lead == M.lead.min())]
    if d.empty:
        print("  [skip] table_synthetic_sizes: no synthetic conditions"); return
    exps = [e for e in ("main", "main_gru", "scarce30", "scarce15") if (d.exp == e).any()]
    hdr = ["Method", "Ratio"] + [f"{e}: syn units/fold (syn:real)" for e in exps]
    lines = ["Mean synthetic units per training fold and the achieved synthetic : real-training-units ratio "
             "(averaged over seeds and folds). Real training units per fold ≈ 4/5 of `n_real_units`.\n",
             "| " + " | ".join(hdr) + " |", "|---|---|" + "---:|" * len(exps)]
    real = {e: M.loc[M.exp == e, "n_real_units"].mean() for e in exps} if "n_real_units" in M else {}
    for c, r in cond_rows(d):
        cells = [lab(c), f"{r:g}"]
        for e in exps:
            g = d[(d.exp == e) & (d.cond == c) & np.isclose(d.ratio, r)]
            cells.append("–" if g.empty else f"{g.n_syn_per_fold.mean():,.0f} ({g.syn_to_real.mean():.2f})")
        lines.append("| " + " | ".join(cells) + " |")
    if real:
        lines.append("| *real units (all folds)* | | " + " | ".join(f"{real[e]:,.0f}" for e in exps) + " |")
    write_md("table_synthetic_sizes.md", "\n".join(lines) + "\n")


def _pick(df, *names):
    return next((n for n in names if n in df.columns), None)


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    if m:
        idx = np.where(ok)[0][np.argsort(p[ok])]
        adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[idx]))
        out[idx] = adj
    return out


def paired_tests_from_raw(M):
    """Fallback for table_tests.md when Chat B's file is missing: paired t + Wilcoxon, Holm over all
    conditions x models x leads within exp=main and one metric (the same family as Chat B's spec)."""
    rows = []
    D = M[M.exp == "main"]
    for met in ("asym", "rho_storm"):
        P = paired(D, met)
        for (mod, L, c, r), g in P.groupby(["model", "lead", "cond", "ratio"]):
            x = g["diff"].dropna().to_numpy()
            if len(x) < 3:
                continue
            nz = np.ptp(x) > 0 or np.any(x != 0)
            pt = st.ttest_1samp(x, 0).pvalue if nz and x.std() > 0 else np.nan
            try:
                pw = st.wilcoxon(x).pvalue if nz else np.nan
            except ValueError:
                pw = np.nan
            better = np.mean(x < 0) if met in LOWER else np.mean(x > 0)
            rows.append(dict(metric=met, model=mod, lead=L, cond=c, ratio=r, n=len(x), mean_diff=x.mean(),
                             lo=np.percentile(x, 2.5), hi=np.percentile(x, 97.5), pct_improved=100 * better,
                             d_z=x.mean() / x.std(ddof=1) if x.std() > 0 else np.nan, p_t=pt, p_w=pw))
    T = pd.DataFrame(rows)
    if T.empty:
        return T
    T["p_t_holm"] = T.groupby("metric").p_t.transform(holm)
    T["p_w_holm"] = T.groupby("metric").p_w.transform(holm)
    return T


def table_tests(M):
    B = read_stats("paired_vs_baseline.csv")
    src = "Chat B `results/stats/paired_vs_baseline.csv`"
    if B is not None and {"metric", "model", "lead"} <= set(B.columns):
        if "reference" in B:
            B = B[B.reference == "baseline"]
        if "exp" in B:
            B = B[B.exp == "main"]
        if "cond" not in B and {"method", "variant"} <= set(B.columns):
            B = add_cond(B)
        cmap = dict(n=_pick(B, "n", "n_seeds"), mean_diff=_pick(B, "mean_diff", "mean", "diff_mean"),
                    lo=_pick(B, "q025", "pi_lo", "lo", "ci_lo", "p2.5"), hi=_pick(B, "q975", "pi_hi", "hi", "ci_hi", "p97.5"),
                    pct_improved=_pick(B, "pct_improved", "pct_seeds_improved", "share_improved"),
                    d_z=_pick(B, "d_z", "cohen_dz", "dz"),
                    p_t_holm=_pick(B, "p_t_holm", "t_p_holm", "holm_p_t", "p_holm_t"),
                    p_w_holm=_pick(B, "p_w_holm", "wilcoxon_p_holm", "holm_p_wilcoxon", "p_holm_wilcoxon", "w_p_holm"))
        missing = [k for k, v in cmap.items() if v is None]
        if missing:
            print(f"  [warn] table_tests: Chat B file lacks {missing}; using report.py's own tests")
            T, src = paired_tests_from_raw(M), "computed by report.py from raw (Chat B's columns not recognised)"
        elif B[cmap["n"]].max() < M.loc[M.exp == "main", "seed"].nunique():
            print(f"  [info] table_tests: Chat B's paired_vs_baseline.csv is stale (n={B[cmap['n']].max()} < "
                  f"{M.loc[M.exp == 'main', 'seed'].nunique()} seeds); using report.py's own tests. Re-run stats.py first.")
            T, src = paired_tests_from_raw(M), "computed by report.py from raw (Chat B's file was older than the raw seeds)"
        else:
            T = B[["metric", "model", "lead", "cond", "ratio"] + list(cmap.values())].copy()
            T.columns = ["metric", "model", "lead", "cond", "ratio"] + list(cmap.keys())
    else:
        print("  [info] table_tests: paired_vs_baseline.csv not found, computing paired tests from raw")
        T, src = paired_tests_from_raw(M), "computed by report.py from raw (Chat B's file not found yet)"
    if T.empty:
        print("  [skip] table_tests: nothing to test"); return
    parts = [f"Paired tests vs M1 baseline, exp = main, lead {LEAD} h. Source: {src}. Δ = cond − M1 per seed; "
             "interval = [2.5%, 97.5%] of the per-seed Δ; Holm-adjusted p (family = all conditions × models × leads "
             "within the metric). `*` = Holm p < 0.05.\n"]
    for met in ("asym", "rho_storm"):
        dg = 4 if met == "asym" else 3
        lines = [f"\n**{met}** ({'lower' if met in LOWER else 'higher'} is better)\n",
                 "| Model | Method | Ratio | mean Δ | 95% interval | % seeds improved | d_z | p_t (Holm) | p_W (Holm) |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
        d = T[(T.metric == met) & (T.lead == LEAD)]
        for mod in ("xgb", "ridge"):
            for c, r in cond_rows(d.assign(seed=0)[d.model == mod] if not d.empty else d):
                g = d[(d.model == mod) & (d.cond == c) & np.isclose(d.ratio, r)]
                if g.empty:
                    continue
                g = g.iloc[0]
                star = lambda p: f"{p:.2g}{'*' if p < 0.05 else ''}" if np.isfinite(p) else "–"   # noqa: E731
                lines.append(f"| {mod} | {lab(c)} | {'–' if r == 0 else f'{r:g}'} | {fmt(g.mean_diff, dg)} | "
                             f"[{fmt(g.lo, dg)}, {fmt(g.hi, dg)}] | {g.pct_improved:.0f}% | {fmt(g.d_z, 2)} | "
                             f"{star(g.p_t_holm)} | {star(g.p_w_holm)} |")
        parts.append("\n".join(lines))
    parts.append(info_vs_recycle_md(M))
    write_md("table_tests.md", "\n".join(parts) + "\n")


def info_vs_recycle_md(M):
    B = read_stats("info_vs_recycle.csv")
    head = "\n**Adds-information vs recycles-assumptions (asym gain contrast, lead 48 h)**\n"
    n_raw = M.loc[M.exp == "main", "seed"].nunique()
    if B is not None and "n_seeds" in B and B.n_seeds.max() < n_raw:
        print(f"  [info] info_vs_recycle.csv is stale (n={B.n_seeds.max()} < {n_raw} seeds); computing from raw")
        B = None
    if B is not None and {"model", "lead", "ratio"} <= set(B.columns):
        d = B[(B.lead == LEAD) & B.model.isin(["xgb", "ridge"])]
        if "exp" in d:
            d = d[d.exp == "main"]
        if "metric" in d:
            d = d[d.metric == "asym"]
        want = dict(comparison=_pick(d, "comparison", "contrast"), info=_pick(d, "info_method"),
                    rec=_pick(d, "recycle_method"), mean=_pick(d, "mean", "mean_diff"), lo=_pick(d, "ci_lo", "lo"),
                    hi=_pick(d, "ci_hi", "hi"), pct=_pick(d, "pct_improved", "pct_positive"), dz=_pick(d, "dz", "d_z"),
                    pt=_pick(d, "t_p_holm", "p_t_holm"), pw=_pick(d, "w_p_holm", "p_w_holm"))
        if all(want.values()):
            if "contrast" in d and "cleanest" in d:          # compact: group, best-of-group, physics − recycled
                d = d[d.contrast.isin(["group", "best"]) | d.cleanest.astype(str).str.lower().eq("true")]
            star = lambda p: f"{p:.2g}{'*' if p < 0.05 else ''}" if np.isfinite(p) else "–"   # noqa: E731
            lines = [head + "Source: Chat B `results/stats/info_vs_recycle.csv`. Per seed, gain = M1 − cond (asym); "
                     "C = gain(adds-info) − gain(recycles), so C > 0 means adds-info helped more. *group* = mean over "
                     "{perturb, redraw, physics} − mean over {recycled, copula}; *best* = best method of each group; "
                     "physics − recycled is the cleanest pair (same synthetic storms, only the labels differ). "
                     "CI = 95% CI of the mean; Holm p; `*` < 0.05. Full set (all pairs, ρ, mae_truth, all leads) in the CSV.\n",
                     "| Model | Ratio | Comparison | adds-info | recycles | mean C | 95% CI | % seeds C > 0 | d_z | p_t (Holm) | p_W (Holm) |",
                     "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
            for mod in ("xgb", "ridge"):
                for _, r in d[d.model == mod].sort_values("ratio", kind="stable").iterrows():
                    lines.append(f"| {mod} | {r.ratio:g} | {r[want['comparison']]} | {r[want['info']]} | {r[want['rec']]} | "
                                 f"{r[want['mean']]:.5f} | [{r[want['lo']]:.5f}, {r[want['hi']]:.5f}] | "
                                 f"{r[want['pct']]:.0f}% | {r[want['dz']]:.2f} | {star(r[want['pt']])} | {star(r[want['pw']])} |")
            return "\n".join(lines)
        print("  [warn] info_vs_recycle.csv columns not recognised; computing the contrast from raw")
    # fallback: compute the group-mean contrast and physics-vs-recycled here
    D = M[(M.exp == "main") & (M.lead == LEAD) & M.model.isin(["xgb", "ridge"])]
    P = paired(D, "asym")
    P = P[P.cond.isin(METHODS)]
    if P.empty:
        return head + "\n(no data)\n"
    G = P.pivot_table(index=["model", "ratio", "seed"], columns="cond", values="gain")
    lines = [head + "Computed by report.py (Chat B's `info_vs_recycle.csv` not found yet). Per seed: gain = M1 − cond "
             "(asym); contrast C = mean gain{perturb, redraw, physics} − mean gain{recycled, copula}. Unadjusted p.\n",
             "| Model | Ratio | Contrast | mean C | 95% CI of mean | % seeds C > 0 | d_z | p_t | p_W |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for (mod, r), g in G.groupby(level=[0, 1]):
        cands = {}
        if set(INFO + RECYCLE) <= set(g.columns):
            cands["info − recycle (group means)"] = g[INFO].mean(axis=1) - g[RECYCLE].mean(axis=1)
        if {"physics", "recycled"} <= set(g.columns):
            cands["physics − recycled"] = g["physics"] - g["recycled"]
        for name, x in cands.items():
            x = x.dropna().to_numpy()
            if len(x) < 3 or x.std() == 0:
                continue
            s = mci(x)
            try:
                pw = st.wilcoxon(x).pvalue
            except ValueError:
                pw = np.nan
            lines.append(f"| {mod} | {r:g} | {name} | {s['mean']:.5f} | [{s['lo']:.5f}, {s['hi']:.5f}] | "
                         f"{100 * np.mean(x > 0):.0f}% | {s['mean'] / s['sd']:.2f} | {st.ttest_1samp(x, 0).pvalue:.2g} | {pw:.2g} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main
def run(name, fn, *a):
    try:
        fn(*a)
    except Exception:
        print(f"  [WARN] {name} failed and was skipped:\n" + "".join(traceback.format_exc().splitlines(True)[-6:]))


def main():
    mfiles = [f for f in RAW.glob("*_metrics.parquet") if not f.name.startswith("smoke_") and ".tmp" not in f.name]
    complete = {f.name[: -len("_metrics.parquet")] for f in mfiles}
    print(f"report.py: {len(complete)} complete seeds in {RAW}")
    M = add_cond(load("metrics"))
    if M.empty:
        print("  no complete seeds yet, nothing to draw"); return 0
    for e, g in M.groupby("exp"):
        print(f"  {e}: {g.seed.nunique()} seeds")
    Rel = load("reliability", complete)
    Fid = load("fidelity", complete)
    for name, fn, a in (("fig1", fig1, (M,)), ("fig1b", fig1b, (M,)), ("fig2", fig2, (M,)), ("fig3", fig3, (M,)),
                        ("fig4", fig4, (M, Rel)), ("fig5", fig5, (M,)), ("fig6", fig6, (M, Fid)), ("fig7", fig7, (M,)),
                        ("tables_main", tables_main, (M,)), ("table_gru", table_gru, (M,)),
                        ("table_scarcity", table_scarcity, (M,)), ("table_sizes", table_sizes, (M,)),
                        ("table_tests", table_tests, (M,))):
        run(name, fn, *a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
