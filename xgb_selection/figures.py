"""Two figures for the XGBoost improvement study (run after run_cv.py and final_test.py).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/figures.py

fig_selection_paths.png: cross-validated loss along the forward and backward selection paths, one panel per lead.
fig_test_change.png: change on the 2022-2025 test storms, selected model minus Milestone 2 model, with 95% storm
bootstrap intervals.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

from common import FIG, LEADS, RES   # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"            # categorical slots 1-2 (validated light-mode palette)
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False, "lines.linewidth": 2})


def fig_paths(dec):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.2), sharex=True)
    for ax, L in zip(axes.flat, LEADS):
        dl = dec[str(L)]
        base = dl["baseline"]["loss"]
        pct = lambda v: 100 * (v / base - 1)
        for key, color, marker, name in (("forward_path", BLUE, "o", "Forward selection"),
                                         ("backward_path", ORANGE, "s", "Backward elimination")):
            path = dl["selection"][key]
            xs, ys = [len(p["groups"]) for p in path], [pct(p["loss"]) for p in path]
            ax.plot(xs, ys, color=color, marker=marker, markersize=5, label=name, zorder=3)
        f = dl["final"]
        ax.scatter([len(f["groups"])], [pct(f["loss"])], s=130, facecolors="none", edgecolors=INK, linewidths=1.6,
                   zorder=4, label="Chosen model")
        ax.axhline(0, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.set_title(f"{L} h before landfall")
        ax.set_xticks(range(1, 12))
        lo = min(min(pct(p["loss"]) for p in dl["selection"]["backward_path"]), pct(f["loss"]))
        ax.set_ylim(lo - 3, 25)
    for ax in axes[1]:
        ax.set_xlabel("Number of feature groups in the model")
    for ax in axes[:, 0]:
        ax.set_ylabel("CV loss vs. all 63 features (%)")
    axes[0, 0].text(11, 0.6, "all features", color=MUTED, ha="right", va="bottom", fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Leave-one-storm-out loss along the selection paths (2016-2021 storms; lower is better)",
                 y=0.955, fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_selection_paths.{ext}", dpi=200)
    plt.close(fig)


def fig_test(boot, res):
    old = res[(res.subset == "all test") & (res.model == "old")].set_index("lead")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for ax, metric, title, scale, xlabel in (
            (axes[0], "loss", "Cole's alpha = 2 loss (lower is better)", "pct", "Change vs. Milestone 2 model (%)"),
            (axes[1], "auc", "Severe-outage AUC (higher is better)", "abs", "Change vs. Milestone 2 model")):
        b = boot[boot.metric == metric].set_index("lead").loc[list(LEADS)]
        k = (100 / old.loc[b.index, "loss"]) if scale == "pct" else 1
        ys = range(len(b))
        ax.hlines(ys, b.ci_lo * k, b.ci_hi * k, color=BLUE, linewidth=2)
        ax.scatter(b.new_minus_old * k, ys, s=60, color=BLUE, zorder=3, edgecolors=SURFACE, linewidths=1.5)
        ax.axvline(0, color=MUTED, linewidth=1, linestyle="--")
        ax.set_yticks(list(ys), [f"{L} h" for L in b.index])
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    fig.suptitle("Test storms 2022-2025: selected model minus Milestone 2 model, with 95% storm-bootstrap intervals",
                 fontsize=10, color=INK2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"fig_test_change.{ext}", dpi=200)
    plt.close(fig)


def main():
    style()
    dec = json.loads((RES / "decisions.json").read_text())
    fig_paths(dec)
    if (RES / "test_bootstrap.csv").exists():
        fig_test(pd.read_csv(RES / "test_bootstrap.csv"), pd.read_csv(RES / "test_results.csv"))
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
