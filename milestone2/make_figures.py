"""The three new figures for Milestone 2 (the others are reused from figures/cnn/).

    .venv/bin/python milestone2/make_figures.py
Writes milestone2/figures/m2_progress.png, m2_transformer_diagram.png, m2_final_maps.png
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cnn"))
import figures as F  # noqa: E402  (shared colours, map helpers)

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
CNN = F.CNN
EPS = 1e-3


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def progress():
    """Every important attempt: where it started, where it ended, and the change with its interval."""
    rows = [  # label, comparison ρ, new ρ, change, low, high, helped
        ("+ county data", 0.379, 0.456, 0.076, 0.048, 0.107, True),
        ("+ outage history", 0.456, 0.535, 0.079, 0.054, 0.108, True),
        ("+ storm transformer blend", 0.535, 0.552, 0.018, 0.008, 0.028, True),
        ("+ U-Net embeddings", 0.456, 0.455, -0.000, -0.013, 0.011, False),
        ("+ SSL4EO embeddings", 0.456, 0.464, 0.008, -0.003, 0.019, False),
        ("storm-map CNN", 0.456, 0.396, -0.060, -0.084, -0.035, False),
        ("+ night-light CNN", 0.535, 0.537, 0.002, -0.006, 0.011, False),
        ("+ ViT embeddings", 0.535, 0.536, 0.002, -0.004, 0.007, False),
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.8), sharey=True, gridspec_kw={"width_ratios": [1.2, 1]})
    for i, (lab, x0, x1, d, lo, hi, ok) in enumerate(rows):
        col = F.BLUE if ok else F.ORANGE
        a1.annotate("", (x1, i), (x0, i), arrowprops=dict(arrowstyle="-|>", color=col, lw=2, shrinkA=0, shrinkB=0))
        a1.plot(x0, i, "o", color="white", mec=col, mew=1.6, ms=7, zorder=3)
        a1.text(max(x0, x1) + 0.004, i - 0.28, f"{x1:.3f}", va="center", fontsize=9, color=F.INK2)
        a2.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ms=7, lw=2, capsize=0)
    a1.axvline(0.562, color=F.MUTED, ls="--", lw=1.2)
    a1.text(0.566, 4.5, "best-track ceiling (0.562)", rotation=90, ha="left", va="center", fontsize=8.5, color=F.INK2)
    a1.set_yticks(range(len(rows)), [r[0] for r in rows])
    a1.invert_yaxis()
    a1.set_xlim(0.36, 0.60)
    a1.set_xlabel("Spearman ρ (before → after)")
    a1.set_title("Spearman ρ, leave-one-storm-out", loc="left")
    a2.axvline(0, color=F.MUTED, lw=1)
    a2.set_xticks([-0.075, -0.05, -0.025, 0, 0.025, 0.05, 0.075, 0.1], ["−0.075", "", "−0.025", "0", "+0.025", "", "+0.075", ""])
    a2.set_xlabel("Δ Spearman ρ (95% CI)")
    a2.set_title("Change in Spearman ρ", loc="left")
    fig.tight_layout()
    save(fig, "m2_progress")


def transformer_diagram():
    fig, ax = plt.subplots(figsize=(13, 4.0))
    ax.set_axis_off(); ax.set_xlim(0, 13); ax.set_ylim(0.2, 4.6)

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=color, lw=1.6))
        ax.text(x + 0.12, y + h - 0.18, title, fontsize=9.5, weight="bold", color=F.INK, va="top")
        ax.text(x + 0.12, y + h - 0.52, body, fontsize=8.2, color=F.INK2, va="top", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=F.MUTED, lw=1.3))

    # a storm's counties as tokens, with attention lines from one county
    rng = np.random.default_rng(3)
    pts = rng.uniform([0.25, 0.45], [2.7, 2.75], (26, 2))
    q = np.array([1.35, 1.7])
    w = np.exp(-np.linalg.norm(pts - np.array([2.2, 1.0]), axis=1) ** 2 / 0.6)
    for p, wi in zip(pts, w / w.max()):
        ax.plot([q[0], p[0]], [q[1], p[1]], color=F.BLUE, lw=0.4 + 2.6 * wi, alpha=0.25 + 0.6 * wi, zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], s=36, color=F.BLUE_RAMP[4], ec="white", zorder=2)
    ax.scatter(*q, s=90, color=F.ORANGE, ec="white", zorder=3)
    ax.text(0.2, 4.25, "Attention over counties", fontsize=9.5, weight="bold")
    ax.text(0.2, 3.95, "line width = attention weight", fontsize=8.2, color=F.INK2, va="top")
    ax.text(0.2, 0.3, "(illustrative)", fontsize=7.5, color=F.MUTED)

    box(3.3, 2.45, 2.5, 1.9, "County tokens", "forecast features\nNHC wind probabilities\ncounty covariates\noutage history\nposition encoding", F.ORANGE)
    box(3.3, 1.0, 2.5, 1.1, "Optional inputs", "wind-map CNN (96 km)\nViT embeddings (16 PCs)", F.AQUA)
    box(6.4, 2.0, 2.2, 1.2, "Embedding", "2-layer MLP\n→ 64 dimensions", F.VIOLET)
    box(9.0, 2.0, 2.0, 1.2, "Self-attention × 3", "4 heads per layer", F.BLUE)
    box(11.35, 2.5, 1.55, 1.2, "Output", "log₁₀ outage\nshare", F.INK)
    box(11.35, 0.9, 1.55, 1.3, "Blend", "mean with\nXGBoost\n(log scale)", F.INK)
    arrow(2.85, 1.9, 3.3, 3.1); arrow(5.8, 3.2, 6.4, 2.85); arrow(5.8, 1.55, 6.4, 2.3)
    arrow(8.6, 2.6, 9.0, 2.6); arrow(11.0, 2.7, 11.35, 3.0); arrow(12.1, 2.5, 12.1, 2.2)
    ax.set_title("Storm transformer architecture", loc="left")
    save(fig, "m2_transformer_diagram")


def final_maps():
    x = pd.read_parquet(CNN / "history_eval_predictions.parquet").query("features == 'F+ORDINARY'")
    x = x[["storm_id", "fips", "y", "pred"]]
    t = pd.read_parquet(CNN / "transformer/pred_attn.parquet")[["storm_id", "fips", "pred"]].rename(columns={"pred": "tr"})
    x = x.merge(t, on=["storm_id", "fips"])
    x["blend"] = 10 ** ((np.log10(x.pred + EPS) + np.log10(x.tr + EPS)) / 2) - EPS
    base = pd.read_parquet(CNN / "eval_predictions.parquet").query("features == 'F0'")[["storm_id", "fips", "pred"]]
    x = x.merge(base.rename(columns={"pred": "f0"}), on=["storm_id", "fips"], how="left")
    c = F.counties()
    st = F.states_outline(c)
    rows = [("f0", "forecast-track baseline"), ("blend", "XGBoost + transformer"), ("y", "observed")]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10.5))
    for j, (sid, title) in enumerate(F.STORMS.items()):
        g = c.merge(x[x.storm_id == sid], on="fips")
        x0, y0, x1, y1 = g.total_bounds
        for i, (col, lab) in enumerate(rows):
            ax = axes[i, j]
            g.plot(column=col, ax=ax, cmap=F.SEQ, vmin=0, vmax=0.8, edgecolor="white", linewidth=0.15)
            ax.set_xlim(x0 - 60_000, x1 + 60_000); ax.set_ylim(y0 - 60_000, y1 + 60_000)
            st.plot(ax=ax, color=F.INK2, lw=0.4)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlabel(""); ax.set_ylabel("")
            if i == 0:
                ax.set_title(title, loc="left")
    for i, (_, lab) in enumerate(rows):
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", color=F.INK2)
    sm = plt.cm.ScalarMappable(cmap=F.SEQ, norm=plt.Normalize(0, 0.8))
    fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01, label="peak share of customers out")
    save(fig, "m2_final_maps")


if __name__ == "__main__":
    progress()
    transformer_diagram()
    final_maps()
