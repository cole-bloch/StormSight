"""Milestone 3: joint method (Cole's XGBoost + Mark's simulation) against baselines on the 2022-2025 holdout storms.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python M3/regen_sim.py     # once, writes M3/cache/samples.npz
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python M3/run_m3.py

Reads (never writes) Cole_Milestone_2/, m2/out/ and data/processed/. Writes M3/results/ and M3/figures/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
M3 = ROOT / "M3"
RES, FIG = M3 / "results", M3 / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

LEADS = [72, 48, 24, 12]
SEVERE, WATCH, WARNING = 0.20, 0.20, 0.50
CLIP = 1e-4
N_BOOT, SEED = 1000, 0
KEY = ["storm_id", "fips", "lead"]
EXPECTED = {72: 1819, 48: 2076, 24: 2276, 12: 2295}

# method key -> (letter, name in tables and figures)
METHODS = {"mean": ("e", "Training mean"),
           "qxgb": ("b", "Quantile XGBoost"),
           "team_xgb": ("ref", "Team XGBoost (point)"),
           "cole": ("a", "Cole XGBoost, alpha=2 (point)"),
           "sim": ("c", "Mark simulation"),
           "joint": ("d", "Joint (median-matched, as planned)"),
           "joint_exp": ("d2", "Joint (expectile-matched, added)")}
TAU = 2 / 3            # Cole's loss with alpha = 2 targets the alpha / (1 + alpha) = 2/3 expectile (Cole's M2, Section 2.2)


# ------------------------------------------------------------------ data
def load():
    """One row per (storm, county, lead) with truth, every method's prediction and the aligned sample matrix."""
    rows = pd.read_parquet(M3 / "cache/rows.parquet").rename(columns={"lead_bucket_h": "lead"})
    rows = rows[KEY + ["y", "customers"]]
    S = np.load(M3 / "cache/samples.npz")["sim"].astype(float)              # (200 draws, rows), row order = rows
    assert S.shape[1] == len(rows)

    base = pd.read_parquet(ROOT / "m2/out/baselines.parquet").rename(columns={"lead_bucket_h": "lead",
                                                                              "xgb": "team_xgb"})
    c = pd.read_parquet(ROOT / "Cole_Milestone_2/test_predictions.parquet")
    c = c[(c.model == "XGBoost") & (c.alpha == 2)].rename(columns={"lead_h": "lead", "yhat": "cole", "y": "y_cole"})
    st = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=["storm_id", "fips", "state"])

    d = rows.merge(c[KEY + ["name", "y_cole", "cole"]], on=KEY, how="left", validate="one_to_one")
    d = d.merge(base, on=KEY, how="left", validate="one_to_one").merge(st, on=["storm_id", "fips"], how="left",
                                                                       validate="many_to_one")
    assert (d[KEY].to_numpy() == rows[KEY].to_numpy()).all(), "merge changed the row order"
    assert not d[["cole", "team_xgb", "q0.50", "state", "customers"]].isna().any().any(), "unmatched rows"
    assert np.abs(d.y - d.y_cole).max() == 0, "labels differ between the two models"
    assert len(c) == len(base) == len(d)
    for L, n in EXPECTED.items():
        assert (d.lead == L).sum() == n, (L, n)
    return d, S


def joint_samples(S, xgb):
    """logit(s') = logit(s) - logit(median_sim) + logit(xgb), everything clipped to [1e-4, 1 - 1e-4] first.

    The shift is one number per county, applied to that county in every draw, so a draw is still one coherent
    world and county values can be summed within it."""
    c = lambda x: np.clip(x, CLIP, 1 - CLIP)
    med = c(np.median(S, axis=0))
    shift = logit(c(xgb)) - logit(med)
    return expit(logit(c(S)) + shift), med, shift


def joint_samples_expectile(S, xgb, tau=TAU):
    """Variant (d2), added after seeing (d)'s state totals; nothing is tuned on test data.

    Same logit shift, but the shift is chosen so that the tau-expectile of the shifted draws (not their median) equals
    Cole's forecast, because the tau = 2/3 expectile is what the alpha = 2 loss estimates. Solved by bisection: the
    expectile e of X satisfies tau E(X - e)+ = (1 - tau) E(e - X)+."""
    c = lambda x: np.clip(x, CLIP, 1 - CLIP)
    LS, e = logit(c(S)), c(xgb)
    lo, hi = np.full(S.shape[1], -20.0), np.full(S.shape[1], 20.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        X = expit(LS + mid)
        g = tau * np.maximum(X - e, 0).mean(0) - (1 - tau) * np.maximum(e - X, 0).mean(0)     # increases with the shift
        lo, hi = np.where(g < 0, mid, lo), np.where(g < 0, hi, mid)
    return expit(LS + (lo + hi) / 2), (lo + hi) / 2


def train_outages():
    f = json.load(open(ROOT / "data/processed/folds.json"))["temporal_holdout"]
    p = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=["storm_id", "peak_frac_clipped"])
    return p[p.storm_id.isin(f["train_storms"])].peak_frac_clipped.to_numpy()


# ------------------------------------------------------------------ metrics
def auc(sev, score):
    """P(random severe county scores above a random non-severe one), ties count one half."""
    n1, n0 = int(sev.sum()), int((~sev).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(score)[sev].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def crps_samples(S, y):
    """Same estimator as m2/run.py: E|X - y| - 0.5 E|X - X'|, X' = the other half of the draws."""
    h = len(S) // 2
    return np.abs(S - y).mean(0) - 0.5 * np.abs(S[:h] - S[h:2 * h]).mean(0)


def crps_quantiles(Q, qs, y):
    """Same estimator as m2/run.py: twice the mean pinball loss over the 19 quantile levels."""
    e = y[:, None] - Q
    return 2 * np.mean(np.maximum(qs * e, (qs - 1) * e), axis=1)


def crps_climatology(train, y):
    """Exact CRPS of the empirical training distribution for every y."""
    t = np.sort(train)
    n = len(t)
    spread = 2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * t) / n ** 2       # E|X - X'|
    cs = np.r_[0, np.cumsum(t)]
    k = np.searchsorted(t, y)
    return (y * k - cs[k] + cs[-1] - cs[k] - y * (n - k)) / n - 0.5 * spread


def state_totals(d, S, m):
    """80% interval of customers out per (storm, state), summed within each draw. Returns one row per cell."""
    out = []
    g = d[m]
    for (sid, st), idx in g.groupby(["storm_id", "state"]).groups.items():
        idx = np.asarray(idx)
        c = d.customers.to_numpy()[idx]
        T = S[:, idx] @ c
        out.append(dict(storm_id=sid, name=d["name"].iloc[idx[0]], state=st,
                        n_counties=len(idx), actual=float(d.y.to_numpy()[idx] @ c),
                        lo=np.quantile(T, .1), med=np.median(T), hi=np.quantile(T, .9)))
    t = pd.DataFrame(out)
    t["covered"] = (t.actual >= t.lo) & (t.actual <= t.hi)
    return t


# ------------------------------------------------------------------ main
def main():
    d, S = load()
    y = d.y.to_numpy()
    sev = y >= SEVERE
    n = len(d)
    J, med_sim, shift = joint_samples(S, d.cole.to_numpy())
    J2, shift2 = joint_samples_expectile(S, d.cole.to_numpy(float))
    qcols = [c for c in d.columns if c.startswith("q0.")]
    qs = np.array([float(c[1:]) for c in qcols])
    Q = d[qcols].to_numpy(float)
    i10, i50, i90 = [int(np.argmin(np.abs(qs - a))) for a in (.1, .5, .9)]
    tr = train_outages()
    const = np.full(n, tr.mean())

    P = {}                                  # point = median prediction, score = ranking score for AUC, lo/hi = 80% interval
    P["mean"] = dict(point=const, score=const, crps=crps_climatology(tr, y),
                     lo=np.full(n, np.quantile(tr, .1)), hi=np.full(n, np.quantile(tr, .9)))
    P["qxgb"] = dict(point=Q[:, i50], score=(Q >= SEVERE).mean(1), crps=crps_quantiles(Q, qs, y), lo=Q[:, i10], hi=Q[:, i90])
    for k in ("team_xgb", "cole"):
        v = d[k].to_numpy(float)
        P[k] = dict(point=v, score=v, crps=np.abs(v - y))
    P["sim"] = dict(point=np.median(S, 0), score=(S >= SEVERE).mean(0), crps=crps_samples(S, y),
                    lo=np.quantile(S, .1, 0), hi=np.quantile(S, .9, 0))
    P["joint"] = dict(point=np.median(J, 0), score=d.cole.to_numpy(float), crps=crps_samples(J, y),
                      lo=np.quantile(J, .1, 0), hi=np.quantile(J, .9, 0))
    P["joint_exp"] = dict(point=np.median(J2, 0), score=d.cole.to_numpy(float), crps=crps_samples(J2, y),
                          lo=np.quantile(J2, .1, 0), hi=np.quantile(J2, .9, 0))
    tier_value = {k: P[k]["point"] for k in P}
    tier_value["joint"] = tier_value["joint_exp"] = d.cole.to_numpy(float)    # tiers come from Cole's XGBoost by design
    # like-for-like check: every distribution scored with the same 19 quantile levels
    q19 = {"qxgb": P["qxgb"]["crps"], "sim": crps_quantiles(np.quantile(S, qs, axis=0).T, qs, y),
           "joint": crps_quantiles(np.quantile(J, qs, axis=0).T, qs, y),
           "joint_exp": crps_quantiles(np.quantile(J2, qs, axis=0).T, qs, y)}

    # ---- check the regenerated simulation against Mark's published numbers
    old = pd.read_csv(ROOT / "m2/out/metrics.csv")
    chk = []
    for L in LEADS:
        m = (d.lead == L).to_numpy()
        o = old[(old.lead == L) & (old.model == "sim")].iloc[0]
        new = dict(cov80=np.mean((y[m] >= P["sim"]["lo"][m]) & (y[m] <= P["sim"]["hi"][m])), crps=P["sim"]["crps"][m].mean(),
                   auc=auc(sev[m], P["sim"]["score"][m]))
        chk += [dict(lead=L, metric=k, m2_out=o[k], regenerated=v, diff=v - o[k]) for k, v in new.items()]
    chk = pd.DataFrame(chk)
    chk.to_csv(RES / "check_sim_vs_m2.csv", index=False)
    print("Regenerated simulation vs m2/out/metrics.csv:\n", chk.round(4).to_string(index=False), "\n")

    # ---- how often the logit shift is extreme
    diag = []
    for L in LEADS:
        m = (d.lead == L).to_numpy()
        z = med_sim[m] <= 1e-3
        wide = (P["joint"]["hi"] - P["joint"]["lo"])[m]
        diag.append(dict(lead=L, n=int(m.sum()), n_median_le_1e3=int(z.sum()), n_median_at_clip=int((med_sim[m] <= CLIP).sum()),
                         n_abs_shift_gt3=int((np.abs(shift[m]) > 3).sum()), median_shift=float(np.median(shift[m])),
                         share_shift_up=float((shift[m] > 0).mean()), n_xgb_at_clip=int((d.cole[m] <= CLIP).sum()),
                         median_shift_exp=float(np.median(shift2[m])), n_abs_shift_exp_gt3=int((np.abs(shift2[m]) > 3).sum()),
                         mean_y=float(y[m].mean()), mean_cole=float(d.cole[m].mean()), mean_sim=float(S[:, m].mean()),
                         mean_joint=float(J[:, m].mean()), mean_joint_exp=float(J2[:, m].mean()),
                         width_joint_zero_median=float(wide[z].mean()) if z.any() else np.nan,
                         width_joint_rest=float(wide[~z].mean())))
    diag = pd.DataFrame(diag)
    diag.to_csv(RES / "joint_shift_diagnostics.csv", index=False)
    print("Logit-shift diagnostics:\n", diag.round(3).to_string(index=False), "\n")

    # ---- metrics per method and lead, with a storm bootstrap (same resamples for every method)
    rec, pair, states = [], [], []
    for L in LEADS:
        m = (d.lead == L).to_numpy()
        idx = np.flatnonzero(m)
        storms = d.storm_id.to_numpy()[idx]
        us = np.unique(storms)
        groups = [np.flatnonzero(storms == s) for s in us]
        rng = np.random.default_rng(SEED + L)
        draws = [np.concatenate([groups[j] for j in rng.integers(len(us), size=len(us))]) for _ in range(N_BOOT)]
        ym, sm = y[idx], sev[idx]
        tot = {k: state_totals(d, X, m) for k, X in (("sim", S), ("joint", J), ("joint_exp", J2))}
        boot = {}
        for k in METHODS:
            pr = {a: b[idx] for a, b in P[k].items()}
            t = tier_value[k][idx]
            r = dict(method=k, letter=METHODS[k][0], label=METHODS[k][1], lead=L, n_pairs=len(idx), n_storms=len(us),
                     n_severe=int(sm.sum()))
            ba = np.array([auc(sm[b], pr["score"][b]) for b in draws])
            bc = np.array([pr["crps"][b].mean() for b in draws])
            boot[k] = dict(auc=ba, crps=bc)
            ci = lambda v: np.nanquantile(v, [.025, .975])
            if "lo" in pr:
                cov = (ym >= pr["lo"]) & (ym <= pr["hi"])
                bv = np.array([cov[b].mean() for b in draws])
                boot[k]["cov80"] = bv
                r.update(cov80=cov.mean(), cov80_lo=ci(bv)[0], cov80_hi=ci(bv)[1], width80=(pr["hi"] - pr["lo"]).mean(),
                         below80=(ym < pr["lo"]).mean(), above80=(ym > pr["hi"]).mean())
            r.update(crps=pr["crps"].mean(), crps_lo=ci(bc)[0], crps_hi=ci(bc)[1],
                     crps_q19=q19[k][idx].mean() if k in q19 else np.nan,
                     auc=auc(sm, pr["score"]), auc_lo=ci(ba)[0], auc_hi=ci(ba)[1],
                     mae=np.abs(pr["point"] - ym).mean(),
                     mae_per_storm=np.mean([np.abs(pr["point"] - ym)[g].mean() for g in groups]),
                     warn_catch=(t[sm] >= WARNING).mean(), warn_flagged=int((t >= WARNING).sum()),
                     warn_precision=sm[t >= WARNING].mean() if (t >= WARNING).any() else np.nan,
                     watch_catch=(t[sm] >= WATCH).mean())
            if k in tot:
                r.update(state_cov80=tot[k].covered.mean(), n_state_cells=len(tot[k]),
                         state_cov80_hit=int(tot[k].covered.sum()),
                         state_below=float((tot[k].actual < tot[k].lo).mean()), state_above=float((tot[k].actual > tot[k].hi).mean()),
                         state_med_over_actual=float((tot[k].med / tot[k].actual).median()),
                         state_width_median=float((tot[k].hi - tot[k].lo).median()))
                states.append(tot[k].assign(method=k, lead=L))
            rec.append(r)
        pt = {q["method"]: q for q in rec if q["lead"] == L}
        for jk in ("joint", "joint_exp"):
            for k in METHODS:
                for metric in ("auc", "crps", "cov80"):
                    if k == jk or metric not in boot[k]:
                        continue
                    lo, hi = np.nanquantile(boot[jk][metric] - boot[k][metric], [.025, .975])
                    pair.append(dict(lead=L, joint=jk, minus=k, metric=metric, diff=pt[jk][metric] - pt[k][metric], lo=lo,
                                     hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    met = pd.DataFrame(rec)
    met.to_csv(RES / "m3_metrics.csv", index=False)
    pd.DataFrame(pair).to_csv(RES / "m3_paired_diffs.csv", index=False)
    pd.concat(states).to_csv(RES / "m3_state_totals.csv", index=False)
    show = ["lead", "method", "cov80", "width80", "crps", "crps_lo", "crps_hi", "crps_q19", "auc", "auc_lo", "auc_hi", "mae",
            "mae_per_storm", "warn_catch", "watch_catch", "state_cov80", "state_below", "state_above", "state_med_over_actual"]
    print(met[show].round(3).to_string(index=False))
    pr = pd.DataFrame(pair)
    print("\nExpectile-matched joint minus other (storm bootstrap):\n",
          pr[(pr.joint == "joint_exp")].round(3).to_string(index=False))

    latex_table(met)
    np.savez_compressed(M3 / "cache/joint.npz", joint=J.astype(np.float32), joint_exp=J2.astype(np.float32))
    fig_cov_auc(met)
    fig_ian(d, P)


# ------------------------------------------------------------------ outputs
def latex_table(met):
    tex = {"mean": r"(e) Training mean", "qxgb": r"(b) Quantile XGBoost", "team_xgb": r"(ref) Team XGBoost, point",
           "cole": r"(a) Cole XGBoost, $\alpha{=}2$, point", "sim": r"(c) Mark simulation", "joint": r"(d) Joint, median-matched (planned)", "joint_exp": r"(d$'$) Joint, expectile-matched (added)"}
    f = lambda v, k=3: "--" if pd.isna(v) else f"{v:.{k}f}"
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Milestone 3 results on the 2022--2025 holdout storms. Cov.\ is the coverage of the 80\% interval "
         r"(target 0.80). CRPS of a point forecast equals its absolute error. AUC and CRPS brackets are 95\% intervals from "
         r"1{,}000 bootstrap resamples of storms. Warn is the share of severe pairs ($y\ge0.20$) flagged at warning level "
         r"($\ge0.50$). State is the coverage of the 80\% interval for customers out per storm and state. The joint method "
         r"ranks counties and assigns tiers with Cole's XGBoost, so its AUC and Warn equal (a) by construction. (d$'$) was "
         r"added after seeing the state totals of (d); its target follows from Cole's loss and was not tuned on test storms.}",
         r"\label{tab:m3}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Lead & Method & Cov.\ (0.80) & CRPS $\downarrow$ & AUC $\uparrow$ & MAE $\downarrow$ & Warn $\uparrow$ & "
         r"State (0.80) \\", r"\midrule"]
    for i, lead in enumerate(LEADS):
        g = met[met.lead == lead].set_index("method")
        for j, k in enumerate(METHODS):
            r = g.loc[k]
            head = f"{lead} h" if j == 0 else (f"\\scriptsize {r.n_pairs:,} pairs" if j == 1 else
                                               f"\\scriptsize {r.n_storms} storms" if j == 2 else "")
            cov = "N/A" if pd.isna(r.cov80) else f(r.cov80)
            L.append(f"{head} & {tex[k]} & {cov} & {f(r.crps)} {{\\scriptsize [{f(r.crps_lo)}, {f(r.crps_hi)}]}} & "
                     f"{f(r.auc)} {{\\scriptsize [{f(r.auc_lo)}, {f(r.auc_hi)}]}} & {f(r.mae)} & {f(r.warn_catch)} & "
                     f"{f(r.state_cov80)} \\\\")
        L.append(r"\midrule" if i < len(LEADS) - 1 else r"\bottomrule")
    L += [r"\end{tabular}}", r"\end{table}"]
    (RES / "m3_table.tex").write_text("\n".join(L) + "\n")


def _style():
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, str(ROOT))
    import paper_style as ps
    ps.PAPER = FIG                                   # keep paper_style from creating figures/paper
    ps.apply()
    import matplotlib.pyplot as plt
    return plt, ps


def fig_cov_auc(met):
    plt, ps = _style()
    style = {"mean": (ps.MUTED, "X", "Training mean"), "qxgb": (ps.AQUA, "^", "Quantile XGBoost"),
             "sim": (ps.BLUE, "o", "Mark simulation"), "joint": (ps.ORANGE, "D", "Joint (d), median-matched"), "joint_exp": (ps.ORANGE, "s", "Joint (d′), expectile-matched")}
    face = {"joint_exp": ps.SURFACE}                        # open marker = the added variant
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.5), sharex=True, sharey=True)
    for ax, lead in zip(axes, LEADS):
        g = met[met.lead == lead].set_index("method")
        ax.axvline(0.80, color=ps.INK2, lw=1, ls="--", zorder=1)
        ax.axhline(g.loc["team_xgb", "auc"], color=ps.MUTED, lw=1, ls=":", zorder=1)
        for k, (c, mk, _) in style.items():
            r = g.loc[k]
            ax.errorbar(r.cov80, r.auc, xerr=[[r.cov80 - r.cov80_lo], [r.cov80_hi - r.cov80]],
                        yerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt="none", ecolor=c, elinewidth=1, alpha=.45, zorder=2)
            ax.scatter(r.cov80, r.auc, s=75, facecolor=face.get(k, c), marker=mk, edgecolor=c if k in face else ps.SURFACE,
                       linewidth=2 if k in face else 1.5, zorder=5 if k in face else 4)
        ax.set_title(f"{lead} h  ({int(g.n_storms.iloc[0])} storms)")
        ax.set_xlabel("coverage of 80% interval")
    axes[0].set_ylabel("AUC, severe outage (≥ 20% out)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=mk, ls="", ms=8, label=n, mfc=face.get(k, c)) for k, (c, mk, n) in style.items()]
    h += [Line2D([], [], color=ps.INK2, ls="--", lw=1, label="target coverage 0.80"),
          Line2D([], [], color=ps.MUTED, ls=":", lw=1, label="Team XGBoost AUC (no interval)")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"coverage_vs_auc.{ext}")
    plt.close(fig)


def fig_ian(d, P, lead=48):
    plt, ps = _style()
    m = ((d["name"] == "Ian") & (d.lead == lead)).to_numpy()
    idx = np.flatnonzero(m)
    idx = idx[np.argsort(d.cole.to_numpy()[idx], kind="stable")[::-1]]             # same county order in both panels
    x, y = np.arange(len(idx)), d.y.to_numpy()[idx]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 8.6), sharex=True, sharey=True)
    for ax, k, c, name in ((axes[0], "sim", ps.BLUE, "Mark simulation"), (axes[1], "joint", ps.ORANGE, "Joint (d), median-matched"),
                           (axes[2], "joint_exp", ps.ORANGE, "Joint (d′), expectile-matched")):
        lo, hi, p = P[k]["lo"][idx], P[k]["hi"][idx], P[k]["point"][idx]
        cov = np.mean((y >= lo) & (y <= hi))
        ax.vlines(x, lo, hi, color=c, alpha=.35, lw=2.2, label="80% interval", zorder=2)
        ax.scatter(x, p, s=9, color=c, label="median forecast", zorder=3)
        ax.scatter(x, y, s=13, color=ps.INK, marker="x", lw=1, label="observed", zorder=4)
        ax.set_title(f"{name}: {cov:.0%} of counties inside the 80% interval")
        ax.set_ylabel("peak share of customers out")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="upper right", ncol=3)
    axes[2].set_xlabel(f"{len(idx)} counties, Hurricane Ian (2022), {lead} h lead, ordered by Cole's XGBoost forecast (highest left)")
    axes[2].set_xlim(-1.5, len(idx) + .5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"hurricane_ian_example.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
