"""Figure 21: the honest forecast at each lead time, before and after the overnight changes.

Reads data/processed/cnn/lab/results.csv (written by cnn/lab.py) and draws, for the report's five lead times,
the old best XGBoost (F + outage history) against the new single model (true-track Monte Carlo + GEFS gusts +
sharper outage history) on four scores.

    .venv/bin/python cnn/figures_overnight.py      -> figures/cnn/21_overnight.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = pd.read_csv(ROOT / "data/processed/cnn/lab/results.csv").set_index("name")
LEADS = [72, 48, 36, 24, 12]
OLD = {L: "REF" if L == 36 else f"REF_L{L}" for L in LEADS}
NEW = {L: "S+GE+H2:RCT-MC" if L == 36 else f"S+GE+H2_L{L}:RCT-MC" for L in LEADS}
PANELS = [("rho", "Ranking skill (ρ)", "higher is better"), ("mae", "Average error (MAE)", "lower is better"),
          ("auc20", "Separating hit counties (AUC, >20% out)", "higher is better"),
          ("hit20", "Share of flagged counties really hit (>20% out)", "higher is better")]
BLUE, ORANGE, INK, MUTED, SURFACE = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb"

fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), facecolor=SURFACE)
for ax, (col, title, sub) in zip(axes, PANELS):
    old, new = [R.loc[OLD[L], col] for L in LEADS], [R.loc[NEW[L], col] for L in LEADS]
    x = range(len(LEADS))
    ax.plot(x, old, color=BLUE, lw=2, marker="o", ms=6, label="Old best XGBoost (forecast + county data + outage history)")
    ax.plot(x, new, color=ORANGE, lw=2, marker="o", ms=6, label="New: true-track Monte Carlo + GEFS gusts + sharper history")
    for xs, ys, va, dy in ((x, old, "top", -9), (x, new, "bottom", 7)):
        for i in (0, len(LEADS) - 1):
            if abs(old[i] - new[i]) < 0.12 * (max(old + new) - min(old + new)) and ys is old:
                continue                                  # the two labels would sit on top of each other
            ax.annotate(f"{ys[i]:.3f}", (xs[i], ys[i]), textcoords="offset points", xytext=(0, dy), ha="center", va=va,
                        fontsize=9, color=INK)
    ax.set_xticks(list(x), [f"{L} h" for L in LEADS])
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=16)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9, color=MUTED)
    ax.set_xlabel("Forecast issued this long before landfall", fontsize=9, color=MUTED)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    lo, hi = min(old + new), max(old + new)
    ax.set_ylim(lo - 0.18 * (hi - lo), hi + 0.18 * (hi - lo))
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=10, labelcolor=INK)
fig.suptitle("Honest outage forecast at each lead time, 46 storms, leave-one-storm-out", fontsize=13, color=INK, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.08, 1, 0.95))
out = ROOT / "figures/cnn/21_overnight.png"
fig.savefig(out, dpi=150, facecolor=SURFACE)
print(out)
