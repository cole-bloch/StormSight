"""Phase 6 figures (PNG + PDF in short_lead/figures/).

    .venv/bin/python short_lead/figures.py
    accuracy_vs_notice   main figure: density-weighted hit rate vs the median REAL notice (hours from forecast to the
                         storm's closest approach to each county), versions A / B / C, random baseline, real-track ceiling
    slide_observed       slide-ready: per-county lead with vs without the observed-outage update (version C vs B),
                         eligible counties (not yet passed, not yet peaked), 24/12/6/3 h, in the deck's style
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
R, F = HERE / "results", HERE / "figures"
F.mkdir(exist_ok=True)
# reference categorical palette (dataviz skill, light mode), slots 1-3 in fixed order; validated all-pairs for 3 series
COL = {"A": "#2a78d6", "B": "#eb6834", "C2": "#1baf7a"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
NAME = {"A": "A  storm lead (one forecast per storm)", "B": "B  per-county lead",
        "C2": "C  per-county lead + outages already observed (model inputs)"}
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def main_figure():
    t = pd.read_csv(R / "notice.csv")
    ceil = pd.read_csv(R / "ceiling.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor=SURF)
    fig.subplots_adjust(left=0.08, right=0.9, top=0.86, bottom=0.11)
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    rand = t.rand_w.iloc[0]
    ax.axhline(rand, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(60, rand + 1.3, f"random guess {rand:.1f}%", color=INK2, fontsize=9)
    ax.axhline(ceil.hit_w, color=INK2, lw=1.2, ls=(0, (1, 2)))
    ax.text(93, ceil.hit_w + 1.3, f"ceiling with the real track known (36 h inputs, not honest): {ceil.hit_w:.1f}%",
            color=INK2, fontsize=9)
    ends = {}
    for v in ("A", "B", "C2"):
        g = t[t.version == v].sort_values("notice_med")
        if g.empty:
            continue
        ax.plot(g.notice_med, g.hit_w, color=COL[v], lw=2, ls="-", marker="o", ms=8, mec=SURF, mew=2,
                label=NAME[v], zorder=3)
        ends[v] = g.iloc[0]
        if v == "A":
            for _, r in g.iterrows():
                ax.annotate(f"{r.lead:.0f} h", (r.notice_med, r.hit_w), textcoords="offset points", xytext=(0, -16),
                            ha="center", fontsize=8, color=INK2)
    # end labels in the right margin, nudged apart
    ys = sorted(((r.hit_w, v) for v, r in ends.items()), reverse=True)
    placed = []
    for y, v in ys:
        yy = min([y] + [p_ - 2.6 for p_ in placed]) if placed else y
        placed.append(yy)
        r = ends[v]
        ax.annotate(f"{v[0]}  {r.hit_w:.1f}%", xy=(r.notice_med, r.hit_w), xytext=(-2.5, yy), textcoords="data",
                    va="center", ha="left", fontsize=10, color=INK, fontweight="bold", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=COL[v], lw=0.8, shrinkA=0, shrinkB=5))
    a36 = t[(t.version == "A") & (t.lead == 36)]
    if len(a36):
        ax.annotate("today's report: 36 h storm lead", (a36.notice_med.iloc[0], a36.hit_w.iloc[0]), xytext=(20, -48),
                    textcoords="offset points", fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(max(95, t.notice_med.max() + 5), 0)
    ax.set_ylim(0, 78)
    ax.set_xlabel("Real notice: median hours from the forecast to the storm's closest approach to each county  "
                  "(closer to the storm \u2192)")
    ax.set_ylabel("Hit rate, density-weighted (%)")
    fig.text(0.08, 0.95, "Accuracy rises as the forecast gets closer to the storm", fontsize=14, color=INK,
             fontweight="bold")
    fig.text(0.08, 0.905, "Best XGBoost, leave-one-storm-out over 46 storms, all 10,567 county-storm pairs. "
             "Labels under the blue points: storm lead (hours before landfall).", fontsize=9, color=INK2)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.16), frameon=False, fontsize=9.5)
    for ext in ("png", "pdf"):
        fig.savefig(F / f"accuracy_vs_notice.{ext}", dpi=200, facecolor=SURF)
    plt.close(fig)


def slide_figure():
    o = pd.read_csv(R / "observed_eval.csv")
    o = o[(o.version == "C2") & (o.subset == "eligible (not passed, not peaked)")].sort_values("lead", ascending=False)
    if o.empty:
        return
    bg, navy, ink2 = "#e3e8ee", "#1f3557", "#4a5562"
    fig, ax = plt.subplots(figsize=(12.8, 6.0), facecolor=bg)
    ax.set_facecolor(bg)
    x = np.arange(len(o))
    w = 0.36
    for j, (col, lab, c) in enumerate((("hit_w_B", "Per-county forecast (B)", "#9aa9bb"),
                                       ("hit_w_C", "+ outages already observed (C)", "#2b5d8a"))):
        bars = ax.bar(x + (j - 0.5) * (w + 0.02), o[col], w, color=c, label=lab, zorder=3)
        for b, v in zip(bars, o[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=14, color="#1b1f24",
                    fontweight="bold" if j else "normal")
    for xi, (_, r) in zip(x, o.iterrows()):
        top = max(r.hit_w_B, r.hit_w_C) + 6.5
        ax.text(xi, top, f"hit rate {r.d_hit_w:+.1f} pts [{r.d_hit_w_lo:+.1f}, {r.d_hit_w_hi:+.1f}]\n"
                f"error removed {r.d_removed_w:+.1f} pts [{r.d_removed_w_lo:+.1f}, {r.d_removed_w_hi:+.1f}]",
                ha="center", va="bottom", fontsize=11, color=ink2, linespacing=1.4)
    ax.axhline(o.rand_w.iloc[0], color=ink2, ls=(0, (4, 3)), lw=1.3, zorder=2)
    ax.text(-0.62, o.rand_w.iloc[0] + 1.2, f"random {o.rand_w.iloc[0]:.0f}%", ha="left", fontsize=12, color=ink2)
    ax.set_xticks(x, [f"{L:.0f} h per-county lead" for L in o.lead], fontsize=14, color="#1b1f24")
    ax.tick_params(axis="x", pad=8, length=0)
    ax.set_xlim(-0.65, len(o) - 0.35)
    ax.set_ylim(0, 98)
    ax.set_ylabel("Hit rate, density-weighted (%)", fontsize=13, color=ink2)
    ax.grid(axis="y", color="#cdd6df", lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_yticks(range(0, 81, 20))
    fig.legend(loc="upper left", bbox_to_anchor=(0.05, 0.885), frameon=False, fontsize=13, ncol=2)
    fig.text(0.05, 0.93, "Using outages already seen in counties the storm has passed", fontsize=22, color=navy,
             fontweight="bold")
    fig.text(0.05, 0.02, "Counties not yet passed and not yet peaked when their forecast is made. Brackets: 95% interval "
             "of the difference (resampling storms). Leave-one-storm-out, 46 storms.", fontsize=11, color=ink2)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.12)
    for ext in ("png", "pdf"):
        fig.savefig(F / f"slide_observed.{ext}", dpi=150, facecolor=bg)
    plt.close(fig)


if __name__ == "__main__":
    main_figure()
    slide_figure()
