"""Steps 2-3: XGBoost vs. GRU with an asymmetric squared-error loss, scored on the 2022-2025 test storms.

    .venv/bin/python Cole_Milestone_2/run_models.py

Models (one per lead; GRUs over 3 seeds):
    XGBoost                     latest advisory + static, alpha = 1 (plain squared error) and alpha = 2
    GRU (loss-based stopping)   full advisory sequence, early stopping on validation loss, alpha in {1, 2, 3, 5}
    GRU (rho-based stopping)    same, early stopping on validation Spearman rho (patience 40, >= 50 epochs), alpha in {1, 2}
    GRU, last advisory only     ablation: same GRU fed only the latest advisory (length-1 sequence), rho-based, alpha = 2

Writes (all in Cole_Milestone_2/):
    runs.csv                 one row per (model, alpha, seed, lead, split) with the four metrics
    alpha_selection.csv      validation miss rate / MAE per alpha (loss-based GRU), and which alpha was picked
    results.csv              test metrics per (model, alpha, lead, subset): mean and std over seeds
    test_predictions.parquet test-set predictions of every run
    fig_rho_vs_lead.pdf/.png Spearman rho vs lead, one panel per alpha
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import data

SEEDS = (0, 1, 2)
MAE_TOLERANCE = 1.25            # alpha must keep val MAE <= 1.25 x the alpha=1 val MAE
XGB_ALPHAS = (1, 2)
# (model name, early-stopping rule, last advisory only?, alphas)
GRU_VARIANTS = [("GRU (loss-based stopping)", "loss", False, (1, 2, 3, 5)),
                ("GRU (rho-based stopping)", "rho", False, (1, 2)),
                ("GRU, last advisory only", "rho", True, (2,))]
ROBUST_LEAD, ROBUST_DROP = 48, "Helene"     # robustness check: 48 h test metrics without Helene 2024


# ---------------------------------------------------------------- metrics
def metrics(y, yhat):
    """Spearman rho, MAE, AUC for severe (y >= 0.2), and miss rate = share of severe pairs predicted < 0.2."""
    severe = y >= data.SEVERE
    return {
        "spearman": spearmanr(y, yhat).statistic,
        "mae": np.mean(np.abs(yhat - y)),
        "auc": roc_auc_score(severe, yhat) if 0 < severe.sum() < len(y) else np.nan,
        "miss_rate": np.mean(yhat[severe] < data.SEVERE) if severe.any() else np.nan,
    }


# ---------------------------------------------------------------- XGBoost
def asym_objective(alpha):
    """Custom XGBoost objective for w * (yhat - y)^2 with w = alpha if yhat < y else 1."""
    def obj(y, yhat):
        w = np.where(yhat < y, alpha, 1.0)
        return 2 * w * (yhat - y), 2 * w                 # gradient, hessian
    return obj


def asym_metric(alpha):
    """Validation metric for early stopping: the same asymmetric loss (lower is better)."""
    def metric(y, yhat):
        return float(np.mean(np.where(yhat < y, alpha, 1.0) * (yhat - y) ** 2))
    return metric


def run_xgb(d, lead, alpha):
    """Latest advisory snapshot + static features, early stopping on validation. alpha = 1 is plain squared error."""
    p = d["pairs"]
    X = np.hstack([d["last"], d["static"]])
    tr, va = (p.split == "train").to_numpy(), (p.split == "val").to_numpy()
    params = dict(n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8,
                  colsample_bytree=0.8, early_stopping_rounds=50, random_state=0, n_jobs=4)
    if alpha == 1:
        model = xgb.XGBRegressor(objective="reg:squarederror", **params)
    else:
        model = xgb.XGBRegressor(objective=asym_objective(alpha), eval_metric=asym_metric(alpha),
                                 base_score=float(p.y[tr].mean()), **params)
    model.fit(X[tr], p.y[tr], eval_set=[(X[va], p.y[va])], verbose=False)
    return np.clip(model.predict(X), 0, 1)              # keep predictions in [0, 1]


# ---------------------------------------------------------------- main
def score(rows, yhat, d, model, alpha, seed, lead, epochs=None, best_epoch=None):
    """Append val + test metrics for one run to `rows` (plus test-without-Helene at 48 h);
    return its test predictions as a DataFrame."""
    p = d["pairs"]
    subsets = {"val": p.split == "val", "test": p.split == "test"}
    if lead == ROBUST_LEAD:
        subsets["test_no_" + ROBUST_DROP.lower()] = (p.split == "test") & (p.name != ROBUST_DROP)
    for sp, m in subsets.items():
        m = m.to_numpy()
        rows.append({"model": model, "alpha": alpha, "seed": seed, "lead_h": lead, "split": sp, "epochs": epochs,
                     "best_epoch": best_epoch, "n_storms": p.storm_id[m].nunique(), "n_pairs": int(m.sum()),
                     "n_severe": int((p.y[m] >= data.SEVERE).sum()), **metrics(p.y[m].to_numpy(), yhat[m])})
    t = (p.split == "test").to_numpy()
    return p.loc[t, ["storm_id", "fips", "name", "year", "y"]].assign(
        model=model, alpha=alpha, seed=seed, lead_h=lead, yhat=yhat[t])


def main():
    t0 = time.time()
    builds = {L: data.build(L) for L in data.LEADS}
    print("Pairs with an early-enough advisory, per lead and split:")
    for L, d in builds.items():
        print(f"\n  Lead {L} h\n", data.split_counts(d["pairs"]).to_string())

    rows, pred_frames = [], []
    for L, d in builds.items():                          # XGBoost: one model per lead and alpha
        for a in XGB_ALPHAS:
            pred_frames.append(score(rows, run_xgb(d, L, a), d, "XGBoost", a, 0, L))
    print(f"\nXGBoost done ({time.time() - t0:.0f} s).")

    import gru                                           # imports torch: only after XGBoost (see gru.py)
    names = {(stop, last): name for name, stop, last, _ in GRU_VARIANTS}
    jobs = [(L, a, s, stop, last) for _, stop, last, alphas in GRU_VARIANTS
            for L in data.LEADS for a in alphas for s in SEEDS]
    print(f"Training {len(jobs)} GRUs on {min(8, os.cpu_count() or 2)} processes...")
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as ex:
        for i, ((L, a, s, stop, last), n_ep, best_ep, yhat) in enumerate(ex.map(gru.run_gru, jobs), 1):
            name = names[(stop, last)]
            pred_frames.append(score(rows, yhat, builds[L], name, a, s, L, n_ep, best_ep))
            print(f"  [{i:2d}/{len(jobs)}] {name}, lead {L:2d} h, alpha {a}, seed {s}: {n_ep} epochs "
                  f"(best {best_ep}) ({time.time() - t0:.0f} s elapsed)", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(data.OUT / "runs.csv", index=False)
    pd.concat(pred_frames).to_parquet(data.OUT / "test_predictions.parquet", index=False)

    # ---- choose one alpha for all leads on VALIDATION (loss-based GRU, first round):
    #      lowest miss rate with MAE <= 1.25 x the alpha=1 MAE
    v = (runs[(runs.model == "GRU (loss-based stopping)") & (runs.split == "val")]
         .groupby("alpha")[["miss_rate", "mae", "spearman"]].mean())
    v["mae_ok"] = v.mae <= MAE_TOLERANCE * v.loc[1, "mae"]
    best_alpha = int(v[v.mae_ok].miss_rate.idxmin())
    v["selected"] = v.index == best_alpha
    v.to_csv(data.OUT / "alpha_selection.csv")
    print("\nValidation, loss-based GRU, averaged over leads and seeds:\n", v.round(4).to_string(),
          f"\n-> best alpha = {best_alpha}")

    # ---- test summary: mean and std over seeds, for the full test set and the no-Helene subset
    t = runs[runs.split.str.startswith("test")].assign(
        subset=lambda r: np.where(r.split == "test", "all test", "no " + ROBUST_DROP))
    res = (t.groupby(["model", "alpha", "subset", "lead_h", "n_storms", "n_pairs", "n_severe"])
           .agg(**{f"{m}_{s}": (m, s) for m in ("spearman", "mae", "auc", "miss_rate") for s in ("mean", "std")},
                epochs_median=("epochs", "median"), best_epoch_median=("best_epoch", "median"))
           .reset_index())
    res["label"] = np.where((res.model == "XGBoost") & (res.alpha == 1), "XGBoost",
                            res.model + ", alpha=" + res.alpha.astype(str))
    res["selected_alpha"] = (res.model == "GRU (loss-based stopping)") & (res.alpha == best_alpha)
    order = {"XGBoost": 0, "GRU (loss-based stopping)": 1, "GRU (rho-based stopping)": 2, "GRU, last advisory only": 3}
    res = (res.assign(_o=res.model.map(order))
           .sort_values(["subset", "lead_h", "_o", "alpha"], ascending=[True, False, True, True]).drop(columns="_o"))
    res.to_csv(data.OUT / "results.csv", index=False)
    print("\nTest results:\n", res[["label", "subset", "lead_h", "n_storms", "spearman_mean", "spearman_std",
                                    "mae_mean", "auc_mean", "miss_rate_mean", "best_epoch_median"]]
          .round(3).to_string(index=False))

    plot_rho(res[res.subset == "all test"])
    print(f"\nDone in {time.time() - t0:.0f} s.")


def plot_rho(res):
    """Two panels (alpha = 1, alpha = 2). Color = model, fixed across panels; the old loss-based GRU in grey."""
    sys.path.insert(0, str(data.REPO))
    import matplotlib.pyplot as plt
    import paper_style as ps                             # Milestone 1 palette / rcParams (read-only)
    ps.apply()

    style = {"XGBoost": (ps.BLUE, "o", "-", "XGBoost"),
             "GRU (rho-based stopping)": (ps.ORANGE, "s", "-", "GRU, full sequence (ρ-based stopping)"),
             "GRU, last advisory only": (ps.AQUA, "D", "-", "GRU, last advisory only (ρ-based stopping)"),
             "GRU (loss-based stopping)": (ps.MUTED, "v", ":", "GRU, full sequence (loss-based stopping, round 1)")}
    pos = {L: i for i, L in enumerate(data.LEADS)}      # evenly spaced, 72 h on the left -> 12 h on the right
    n = res[res.model == "XGBoost"].drop_duplicates("lead_h").set_index("lead_h").n_storms
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    for ax, alpha in zip(axes, (1, 2)):
        for model in ["XGBoost", "GRU (rho-based stopping)", "GRU, last advisory only", "GRU (loss-based stopping)"]:
            r = res[(res.model == model) & (res.alpha == alpha)].sort_values("lead_h", ascending=False)
            if r.empty:
                continue
            color, marker, ls, name = style[model]
            ax.errorbar(r.lead_h.map(pos), r.spearman_mean, yerr=r.spearman_std.fillna(0), color=color,
                        marker=marker, markersize=5, capsize=3, linewidth=1.5 if ls == ":" else 2, linestyle=ls,
                        zorder=1 if ls == ":" else 2, label=name)   # grey reference line sits underneath
        ax.set_xticks(list(pos.values()), [f"{L} h\n({n[L]} storms)" for L in data.LEADS])
        ax.set_title("Plain squared error (α = 1)" if alpha == 1 else "Asymmetric loss (α = 2)")
    axes[0].set_ylabel("Spearman ρ (test, 2022–2025)")
    fig.supxlabel("Forecast lead time before the county's reference time", fontsize=9.5, color=ps.INK2, y=0.14)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(data.OUT / f"fig_rho_vs_lead.{ext}")


if __name__ == "__main__":
    main()
