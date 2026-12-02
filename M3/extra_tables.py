"""Extra tables for the full report: without Helene, per storm, warning tiers, whole-storm totals. Reads cached samples.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python M3/extra_tables.py      # after run_m3.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m3 as R

RES = R.RES
d, S = R.load()
y, sev = d.y.to_numpy(), d.y.to_numpy() >= R.SEVERE
Z = np.load(R.M3 / "cache/joint.npz")
D = {"sim": S, "joint": Z["joint"].astype(float), "joint_exp": Z["joint_exp"].astype(float)}
qc = [c for c in d.columns if c.startswith("q0.")]
qs = np.array([float(c[1:]) for c in qc])
Q = d[qc].to_numpy(float)
P = {"qxgb": dict(lo=Q[:, 1], hi=Q[:, 17], med=Q[:, 9], crps=R.crps_quantiles(Q, qs, y), score=(Q >= .2).mean(1))}
for k, X in D.items():
    P[k] = dict(lo=np.quantile(X, .1, 0), hi=np.quantile(X, .9, 0), med=np.median(X, 0), crps=R.crps_samples(X, y),
                score=(X >= .2).mean(0) if k == "sim" else d.cole.to_numpy(float))
NAMES = {"qxgb": "(b) Quantile XGBoost", "sim": "(c) Mark simulation", "joint": "(d) Joint, median", "joint_exp": r"(d$'$) Joint, expectile"}
name = d["name"].to_numpy()
f3 = lambda v: "--" if pd.isna(v) else f"{v:.3f}"


def score(m, k):
    p = P[k]
    r = dict(cov=np.mean((y[m] >= p["lo"][m]) & (y[m] <= p["hi"][m])), crps=p["crps"][m].mean(), auc=R.auc(sev[m], p["score"][m]))
    if k in D:
        t = R.state_totals(d, D[k], m)
        r["state"] = t.covered.mean()
    return r


# ---- without Helene
rec = []
for L in R.LEADS:
    for k in P:
        for tag, m in (("all", (d.lead == L).to_numpy()), ("no_helene", ((d.lead == L) & (d["name"] != "Helene")).to_numpy())):
            rec.append(dict(lead=L, method=k, subset=tag, n=int(m.sum()), n_severe=int(sev[m].sum()), **score(m, k)))
H = pd.DataFrame(rec)
for L in R.LEADS:
    for tag, m in (("all", (d.lead == L).to_numpy()), ("no_helene", ((d.lead == L) & (d["name"] != "Helene")).to_numpy())):
        for k in ("team_xgb", "cole"):
            H = pd.concat([H, pd.DataFrame([dict(lead=L, method=k, subset=tag, n=int(m.sum()), n_severe=int(sev[m].sum()),
                                                 auc=R.auc(sev[m], d[k].to_numpy(float)[m]), crps=np.abs(d[k].to_numpy(float) - y)[m].mean())])])
H.to_csv(RES / "m3_no_helene.csv", index=False)
T = [r"\begin{table}[t]", r"\centering\small", r"\caption{Without Helene 2024: the main metrics on the remaining storms, with the all-storm "
     r"value in parentheses. Helene holds 29--37\% of pairs and 47--52\% of severe pairs.}", r"\label{tab:nohelene}",
     r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcccc}", r"\toprule",
     r"Lead & Method & Cov.\ (0.80) & CRPS $\downarrow$ & AUC $\uparrow$ & State (0.80) \\", r"\midrule"]
for i, L in enumerate(R.LEADS):
    for j, k in enumerate(P):
        a = H[(H.lead == L) & (H.method == k)].set_index("subset")
        npairs = int(a.loc['no_helene', 'n'])
        c = lambda v: "--" if pd.isna(a.loc["all", v]) else f"{a.loc['no_helene', v]:.3f} ({a.loc['all', v]:.3f})"
        T.append(f"{str(L) + ' h' if j == 0 else (f'{npairs:,} pairs' if j == 1 else '')} & {NAMES[k]} & {c('cov')} & {c('crps')} & {c('auc')} & {c('state')} \\\\")
    T.append(r"\midrule" if i < 3 else r"\bottomrule")
(RES / "m3_no_helene.tex").write_text("\n".join(T + [r"\end{tabular}}", r"\end{table}"]) + "\n")

# ---- per storm at 48 h
rec = []
for s in sorted(set(name[(d.lead == 48).to_numpy()])):
    m = ((d.lead == 48) & (d["name"] == s)).to_numpy()
    r = dict(storm=s, year=int(d.storm_id[m].iloc[0][-4:]), n=int(m.sum()), severe=int(sev[m].sum()), mean_y=y[m].mean(), mean_cole=d.cole[m].mean())
    for k in P:
        sc = score(m, k)
        r[f"crps_{k}"], r[f"cov_{k}"] = sc["crps"], sc["cov"]
    rec.append(r)
ST = pd.DataFrame(rec).sort_values("severe", ascending=False)
ST.to_csv(RES / "m3_per_storm_48h.csv", index=False)
T = [r"\begin{table}[t]", r"\centering\small", r"\caption{Each holdout storm at 48\,h, ordered by number of severe pairs. Lowest CRPS per storm in bold.}",
     r"\label{tab:perstorm}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrcc cccc ccc}", r"\toprule",
     r"& & & & & \multicolumn{4}{c}{CRPS $\downarrow$} & \multicolumn{3}{c}{Coverage (0.80)} \\", r"\cmidrule(lr){6-9}\cmidrule(lr){10-12}",
     r"Storm & Pairs & Severe & Mean $y$ & Mean $\hat y$ (Cole) & (b) & (c) & (d) & (d$'$) & (c) & (d) & (d$'$) \\", r"\midrule"]
for _, r in ST.iterrows():
    cr = [r[f"crps_{k}"] for k in P]
    b = [rf"\textbf{{{v:.3f}}}" if round(v, 3) == round(min(cr), 3) else f"{v:.3f}" for v in cr]
    T.append(f"{r.storm} {r.year} & {r.n} & {r.severe} & {r.mean_y:.3f} & {r.mean_cole:.3f} & " + " & ".join(b) + " & " +
             " & ".join(f"{r[f'cov_{k}']:.2f}" for k in D) + r" \\")
(RES / "m3_per_storm.tex").write_text("\n".join(T + [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]) + "\n")

# ---- tiers (Cole's XGBoost, used by the joint method)
T = [r"\begin{table}[t]", r"\centering\small", r"\caption{Warning tiers of the joint method (Cole's XGBoost) by lead. Precision is the share of a tier's pairs "
     r"that are truly severe; catch is the share of all severe pairs in the tier.}", r"\label{tab:tiers}", r"\begin{tabular}{lccccccc}", r"\toprule",
     r"& \multicolumn{3}{c}{Watch ($0.2\le\hat y<0.5$)} & \multicolumn{3}{c}{Warning ($\hat y\ge0.5$)} & Missed \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"Lead & Pairs & Precision & Catch & Pairs & Precision & Catch & ($\hat y<0.2$) \\", r"\midrule"]
tr = []
for L in R.LEADS:
    m = (d.lead == L).to_numpy(); v = d.cole.to_numpy()[m]; s = sev[m]
    wa, wn = (v >= .2) & (v < .5), v >= .5
    r = dict(lead=L, watch=wa.sum(), wp=s[wa].mean(), wc=(s & wa).sum() / s.sum(), warn=wn.sum(), np_=s[wn].mean(), nc=(s & wn).sum() / s.sum(), miss=(s & (v < .2)).sum() / s.sum())
    tr.append(r); T.append(f"{L} h & {r['watch']} & {r['wp']:.3f} & {r['wc']:.3f} & {r['warn']} & {r['np_']:.3f} & {r['nc']:.3f} & {r['miss']:.3f} \\\\")
(RES / "m3_tiers.tex").write_text("\n".join(T + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n")

# ---- whole-storm totals
rec = []
for k, X in D.items():
    for L in R.LEADS:
        for s in sorted(set(name[(d.lead == L).to_numpy()])):
            i = np.flatnonzero(((d.lead == L) & (d["name"] == s)).to_numpy()); c = d.customers.to_numpy()[i]; t = X[:, i] @ c; a = y[i] @ c
            rec.append(dict(method=k, lead=L, storm=s, actual=a, lo=np.quantile(t, .1), med=np.median(t), hi=np.quantile(t, .9)))
W = pd.DataFrame(rec); W["covered"] = (W.actual >= W.lo) & (W.actual <= W.hi); W["below"] = W.actual < W.lo
W.to_csv(RES / "m3_storm_totals.csv", index=False)
print(H[H.method.isin(list(P) + ["team_xgb", "cole"])].round(3).to_string(index=False))
print(ST.round(3).to_string(index=False)); print(pd.DataFrame(tr).round(3).to_string(index=False))
print(W.groupby("method")[["covered", "below"]].agg(["sum", "mean"]).round(3)); print(W.groupby(["method", "lead"]).covered.agg(["sum", "size"]).unstack(0))
print((W.med / W.actual).groupby(W.method).median().round(2))
