"""Step 5: turn the result CSVs into LaTeX tables that writeup.tex \\input's (Section 7).

    .venv/bin/python Cole_Milestone_2/build_tables.py     # after run_models.py and pca_tiers.py

Writes tables/results.tex, robustness.tex, counts.tex, alpha.tex, tiers.tex, pca_variance.tex and pca_loadings.tex.
"""
import pandas as pd

import data

TAB = data.OUT / "tables"


def pm(mean, sd, digits=3):
    """'0.123 $\\pm$ 0.004', or just the mean for single-run models (XGBoost)."""
    s = f"{mean:.{digits}f}"
    return s if pd.isna(sd) else f"{s} {{\\scriptsize $\\pm$ {sd:.{digits}f}}}"


# models shown in the Section 7 tables, in order: (model, alpha, short LaTeX name)
SHOWN = [("XGBoost", 1, "XGBoost"),
         ("XGBoost", 2, "XGBoost"),
         ("GRU (loss-based stopping)", 1, "GRU, loss stop"),
         ("GRU (loss-based stopping)", 2, "GRU, loss stop"),
         ("GRU (rho-based stopping)", 1, r"GRU, $\rho$ stop"),
         ("GRU (rho-based stopping)", 2, r"GRU, $\rho$ stop"),
         ("GRU, last advisory only", 2, r"GRU, last adv.\ only")]


def shown_rows(r):
    """The SHOWN models from one lead / subset of results.csv, in SHOWN order."""
    r = r.set_index(["model", "alpha"])
    return [(name, alpha, r.loc[(model, alpha)]) for model, alpha, name in SHOWN]


def results_table(res):
    """Test metrics per lead for the SHOWN models (alpha 3 and 5 stay in results.csv only)."""
    res = res[res.subset == "all test"]
    lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
             r"Lead (storms / pairs) & Model & $\alpha$ & Spearman $\rho$ $\uparrow$ & MAE $\downarrow$ & "
             r"AUC (severe) $\uparrow$ & Miss rate $\downarrow$ & Best epoch \\", r"\midrule"]
    for i, L in enumerate(data.LEADS):
        for j, (name, alpha, x) in enumerate(shown_rows(res[res.lead_h == L])):
            lead = f"{L} h ({x.n_storms} / {x.n_pairs:,})" if j == 0 else ""
            ep = "--" if pd.isna(x.best_epoch_median) else f"{x.best_epoch_median:.0f}"
            lines.append(f"{lead} & {name} & {alpha} & {pm(x.spearman_mean, x.spearman_std)} & "
                         f"{pm(x.mae_mean, x.mae_std)} & {pm(x.auc_mean, x.auc_std)} & "
                         f"{pm(x.miss_rate_mean, x.miss_rate_std)} & {ep} \\\\")
        lines.append(r"\midrule" if i < len(data.LEADS) - 1 else r"\bottomrule")
    return "\n".join(lines + [r"\end{tabular}"])


def robustness_table(res):
    """48 h test metrics with and without Helene 2024 (means over seeds)."""
    r = res[res.lead_h == 48]
    full, drop = r[r.subset == "all test"], r[r.subset != "all test"]
    nf, nd = full.iloc[0], drop.iloc[0]
    lines = [r"\begin{tabular}{llcccccccc}", r"\toprule",
             f"& & \\multicolumn{{4}}{{c}}{{All test ({nf.n_storms} storms, {nf.n_pairs:,} pairs)}} & "
             f"\\multicolumn{{4}}{{c}}{{Without Helene ({nd.n_storms} storms, {nd.n_pairs:,} pairs)}} \\\\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
             r"Model & $\alpha$ & $\rho$ & MAE & AUC & Miss & $\rho$ & MAE & AUC & Miss \\", r"\midrule"]
    for (name, alpha, a), (_, _, b) in zip(shown_rows(full), shown_rows(drop)):
        cells = [f"{v:.3f}" for x in (a, b) for v in (x.spearman_mean, x.mae_mean, x.auc_mean, x.miss_rate_mean)]
        lines.append(f"{name} & {alpha} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def counts_table():
    """Storms / pairs / severe pairs per split at each lead."""
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Lead & Train ($\le$2020) & Validation (2021) & Test (2022--2025) \\", r"\midrule"]
    for L in data.LEADS:
        c = data.split_counts(data.build(L)["pairs"])
        cells = [f"{c.loc[s, 'storms']} / {c.loc[s, 'pairs']:,} / {c.loc[s, 'severe']:,}" for s in ("train", "val", "test")]
        lines.append(f"{L} h & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def alpha_table(a):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"$\alpha$ & Val.\ miss rate & Val.\ MAE & MAE $\le 1.25\times$ ($\alpha{=}1$) & Selected \\",
             r"\midrule"]
    for alpha, x in a.iterrows():
        lines.append(f"{alpha} & {x.miss_rate:.3f} & {x.mae:.4f} & {'yes' if x.mae_ok else 'no'} & "
                     f"{'\\checkmark' if x.selected else ''} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def tiers_table(t):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Tier & Pairs & Truly severe in tier & Share of all severe & Precision \\", r"\midrule"]
    rule = {"none": r"none ($\hat y < 0.2$)", "watch": r"watch ($0.2 \le \hat y < 0.5$)",
            "warning": r"warning ($\hat y \ge 0.5$)"}
    for _, x in t.iterrows():
        lines.append(f"{rule[x.tier]} & {x.n_pairs:,} & {x.n_truly_severe} & {x.share_of_all_severe:.1%} & "
                     f"{x.precision:.1%} \\\\".replace("%", r"\%"))
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def tt(name):
    """Feature name in typewriter font, with LaTeX-safe underscores."""
    return r"\texttt{" + name.replace("_", r"\_") + "}"


def pca_variance_table(v):
    """Explained-variance share of the first components, for both PCAs."""
    pcs = list(v.component.unique())
    lines = [r"\begin{tabular}{l" + "c" * (len(pcs) + 1) + "}", r"\toprule",
             "PCA & " + " & ".join(pcs) + r" & Cumulative \\", r"\midrule"]
    for name, g in v.groupby("pca", sort=False):
        cells = [f"{x:.1%}" for x in g.explained_variance_ratio] + [f"{g.cumulative.iloc[-1]:.1%}"]
        lines.append(f"{name} & " + " & ".join(cells).replace("%", r"\%") + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


def pca_loadings_table(l):
    """Top loadings (feature and sign) of PC1 and PC2, for both PCAs."""
    lines = [r"\begin{tabular}{ll>{\raggedright\arraybackslash}p{0.62\linewidth}}", r"\toprule", r"PCA & Component & Top loadings \\", r"\midrule"]
    for i, (name, g) in enumerate(l.groupby("pca", sort=False)):
        for j, (pc, h) in enumerate(g.groupby("component")):
            cell = ", ".join(f"{tt(f)} ({x:+.2f})" for f, x in zip(h.feature, h.loading))
            lines.append(f"{name if j == 0 else ''} & {pc} & {cell} \\\\")
        if i == 0:
            lines.append(r"\midrule")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    TAB.mkdir(exist_ok=True)
    res = pd.read_csv(data.OUT / "results.csv")
    best_alpha = int(res[res.selected_alpha].alpha.iloc[0])
    (TAB / "results.tex").write_text(results_table(res))
    (TAB / "robustness.tex").write_text(robustness_table(res))
    (TAB / "counts.tex").write_text(counts_table())
    (TAB / "alpha.tex").write_text(alpha_table(pd.read_csv(data.OUT / "alpha_selection.csv", index_col="alpha")))
    (TAB / "tiers.tex").write_text(tiers_table(pd.read_csv(data.OUT / "tiers.csv")))
    (TAB / "pca_variance.tex").write_text(pca_variance_table(pd.read_csv(data.OUT / "pca_variance.csv")))
    (TAB / "pca_loadings.tex").write_text(pca_loadings_table(pd.read_csv(data.OUT / "pca_loadings.csv")))
    print(f"Wrote 7 tables to {TAB} (selected alpha = {best_alpha})")
