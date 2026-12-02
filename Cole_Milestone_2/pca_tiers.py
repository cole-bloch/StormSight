"""Step 4: PCA of county-storm pairs at 48 h, PCA of the static county features, and the warning tiers.

    .venv/bin/python Cole_Milestone_2/pca_tiers.py       # after run_models.py (needs test_predictions.parquet)

PCA here describes how counties group; it does not explain the model's predictions.
- Combined PCA: latest-advisory forecast features (25) + static features (28) per pair at the 48 h lead.
  Standardized with TRAIN-pair statistics, missing -> 0 after standardizing, PCA fit on TRAIN pairs, test pairs projected.
- Static PCA:   the 28 static features only ("risk profiles" independent of the storm), fit on one row per county
  that appears in a training pair (its most recent training storm), so counties hit often do not count twice.

Tiers come from the 48 h model with the highest VALIDATION (2021) AUC for severe outages; the choice never looks
at test storms. (With the current runs this is XGBoost, alpha = 2.)
none: yhat < 0.2, watch: 0.2 <= yhat < 0.5, warning: yhat >= 0.5.

Writes pca_variance.csv, pca_loadings.csv, tiers.csv and fig_pca.pdf/.png.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import data

LEAD = 48
WATCH, WARNING = 0.2, 0.5
TIERS = ["none", "watch", "warning"]
N_VAR, N_TOP = 5, 5             # report variance of 5 components and the top 5 loadings of PC1 and PC2


def pairs_at_lead(lead):
    """One row per pair with an advisory >= lead h ahead: raw latest-advisory forecast features + raw static."""
    pairs, fc = data.load_tables()
    last = fc[fc.hrs_to_ref_bt >= lead].groupby(["storm_id", "fips"]).tail(1)    # fc is time-ordered
    return pairs.merge(last[["storm_id", "fips", *data.FC_FEATURES]], on=["storm_id", "fips"])


def train_counties():
    """One row per county that appears in a training pair (its most recent training storm's static values)."""
    pairs, _ = data.load_tables()
    return (pairs[pairs.split == "train"].sort_values("year")
            .drop_duplicates("fips", keep="last").reset_index(drop=True))


def fit_pca(fit_df, cols, name, project_df=None):
    """Standardize with fit_df's stats, impute 0, fit PCA on fit_df, and project project_df (if given). Each
    component's sign is flipped so its largest-|loading| feature is positive (PCA signs are arbitrary).
    Returns (pca, projected scores or None, variance, loadings)."""
    scaler = StandardScaler().fit(fit_df[cols])                       # NaNs are ignored when fitting
    z = lambda d: np.nan_to_num(scaler.transform(d[cols]))            # missing -> 0 (= training mean)
    pca = PCA(n_components=N_VAR).fit(z(fit_df))
    flip = np.sign(pca.components_[np.arange(N_VAR), np.abs(pca.components_).argmax(1)])
    pca.components_ *= flip[:, None]
    scores = None if project_df is None else pca.transform(z(project_df))

    var = pd.DataFrame({"pca": name, "component": [f"PC{k + 1}" for k in range(N_VAR)],
                        "explained_variance_ratio": pca.explained_variance_ratio_,
                        "cumulative": pca.explained_variance_ratio_.cumsum()})
    load = []
    for k in range(2):
        s = pd.Series(pca.components_[k], index=cols)
        for rank, f in enumerate(s.abs().sort_values(ascending=False).index[:N_TOP], 1):
            load.append({"pca": name, "component": f"PC{k + 1}", "rank": rank, "feature": f, "loading": s[f]})
    return pca, scores, var, pd.DataFrame(load)


def report(var, load):
    name = var.pca.iloc[0]
    print(f"\n== PCA: {name}")
    print("Explained variance:", ", ".join(f"{c} {v:.1%}" for c, v in zip(var.component, var.explained_variance_ratio)),
          f"(first {N_VAR}: {var.cumulative.iloc[-1]:.1%})")
    for pc, g in load.groupby("component"):
        print(f"{pc} top loadings:", ", ".join(f"{f} ({l:+.2f})" for f, l in zip(g.feature, g.loading)))


def choose_tier_model():
    """The tier model: highest validation (2021) AUC for severe outages at 48 h, mean over seeds."""
    r = pd.read_csv(data.OUT / "runs.csv")
    v = (r[(r.split == "val") & (r.lead_h == LEAD)].groupby(["model", "alpha"])
         [["auc", "miss_rate", "spearman", "mae"]].mean().sort_values("auc", ascending=False))
    print(f"Validation (2021) at {LEAD} h, mean over seeds, sorted by AUC:\n", v.round(3).to_string())
    model, alpha = v.index[0]
    print(f"-> tier model: {model}, alpha={alpha}\n")
    return model, alpha


def main():
    tier_model, tier_alpha = choose_tier_model()
    df = pairs_at_lead(LEAD)
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    counties = train_counties()
    print(f"Combined PCA: fit on {len(train):,} training pairs at {LEAD} h, projected {len(test):,} test pairs. "
          f"Static PCA: fit on {len(counties):,} unique training counties.")

    _, scores, var_c, load_c = fit_pca(train, data.FC_FEATURES + data.STATIC, "forecast + static", test)
    _, _, var_s, load_s = fit_pca(counties, data.STATIC, "static only (unique counties)")
    for v, l in ((var_c, load_c), (var_s, load_s)):
        report(v, l)

    # how well each axis alone ranks severe test pairs (PCA uses no labels; this is only a comparison)
    severe = test.y.to_numpy() >= data.SEVERE
    print(f"\nAUC for severe (y >= 0.2) using PC1 alone: {roc_auc_score(severe, scores[:, 0]):.3f}; "
          f"PC2 alone: {roc_auc_score(severe, scores[:, 1]):.3f}")
    pd.concat([var_c, var_s]).to_csv(data.OUT / "pca_variance.csv", index=False)
    pd.concat([load_c, load_s]).to_csv(data.OUT / "pca_loadings.csv", index=False)

    # warning tiers from the chosen model's 48 h test predictions
    pred = pd.read_parquet(data.OUT / "test_predictions.parquet")
    pred = pred[(pred.model == tier_model) & (pred.alpha == tier_alpha) & (pred.lead_h == LEAD)]
    yhat = test.merge(pred.groupby(["storm_id", "fips"]).yhat.mean().reset_index(),     # mean over seeds
                      on=["storm_id", "fips"], how="left").yhat.to_numpy()
    assert not np.isnan(yhat).any(), "every 48 h test pair should have a prediction"
    tier = np.where(yhat >= WARNING, "warning", np.where(yhat >= WATCH, "watch", "none"))
    severe = test.y.to_numpy() >= data.SEVERE
    t = pd.DataFrame({"tier": TIERS,
                      "n_pairs": [(tier == k).sum() for k in TIERS],
                      "n_truly_severe": [(severe & (tier == k)).sum() for k in TIERS]})
    t["share_of_all_severe"] = t.n_truly_severe / severe.sum()
    t["precision"] = t.n_truly_severe / t.n_pairs.replace(0, np.nan)
    t.to_csv(data.OUT / "tiers.csv", index=False)
    print(f"\nWarning tiers ({tier_model}, alpha={tier_alpha}, {LEAD} h, test: {len(test)} pairs, "
          f"{severe.sum()} truly severe):\n", t.round(3).to_string(index=False))

    plot(scores, tier, severe, var_c, f"{tier_model}, α = {tier_alpha}")


def plot(z, tier, severe, var, model_name):
    sys.path.insert(0, str(data.REPO))
    import matplotlib.pyplot as plt
    import paper_style as ps                             # Milestone 1 palette / rcParams (read-only)
    ps.apply()

    ev = var.explained_variance_ratio.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharex=True, sharey=True)
    panels = [
        (axes[0], f"Warning tier ({model_name})", tier,
         [("none", "none (ŷ < 0.2)", ps.AXIS), ("watch", "watch (0.2 ≤ ŷ < 0.5)", ps.ORANGE),
          ("warning", "warning (ŷ ≥ 0.5)", ps.RED)]),
        (axes[1], "True outcome", np.where(severe, "severe", "not"),
         [("not", "not severe (y < 0.2)", ps.AXIS), ("severe", "severe (y ≥ 0.2)", ps.BLUE)]),
    ]
    for ax, title, groups, levels in panels:
        for key, label, color in levels:                 # grey first so the highlighted groups sit on top
            m = groups == key
            ax.scatter(z[m, 0], z[m, 1], s=10, color=color, edgecolor=ps.SURFACE, linewidth=0.3,
                       label=f"{label}: {m.sum():,}")
        ax.set_title(title)
        ax.set_xlabel(f"PC1 ({ev[0]:.0%} of variance)")
        ax.legend(loc="upper right", fontsize=7.5, markerscale=1.5)
    axes[0].set_ylabel(f"PC2 ({ev[1]:.0%})")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(data.OUT / f"fig_pca.{ext}")


if __name__ == "__main__":
    main()
