"""Figures for REPORT.md (dataviz skill: default palette slots, validated; direct labels because slots 3-4 are below
3:1 contrast on the light surface).

    fig_utilities   customer-weighted share of customers out vs measured gust bin, ordinary days, named utilities
    fig_ranges      80% range coverage, fix 6 vs the new conditional ranges: all / severe / non-severe, per lead

    .venv/bin/python utility_profile/figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from harness import HERE  # noqa: E402

PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID, SURF = "#1f1f1e", "#898781", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK})
WANT = [("Florida Power & Light", "FPL"), ("Duke Energy Florida", "Duke Energy Florida"),
        ("Entergy Louisiana", "Entergy Louisiana"), ("Central Maine Power", "Central Maine Power")]


def _ax(ax):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_utilities():
    from profiles import base
    d, _, names = base()
    d["name"] = d.util.map(names)
    d["bin"] = pd.cut(d.gust, [-1, 20, 30, 40, 1000], right=False, labels=["< 20", "20-30", "30-40", "40+"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURF)
    _ax(ax)
    k, ends = 0, []
    for pat, label in WANT:
        g = d[d.name.fillna("").str.contains(pat, regex=False)]
        if g.empty:
            continue
        m = g.groupby("bin", observed=False).apply(lambda x: 100 * np.average(x.frac, weights=x.cust), include_groups=False)
        ax.plot(range(4), m.to_numpy(), color=PAL[k], lw=2, marker="o", ms=7, mec=SURF, mew=2, label=label)
        ends.append([m.iloc[-1], f"{label} {m.iloc[-1]:.1f}%"])
        k += 1
    ends.sort()
    for i in range(1, len(ends)):                          # keep end labels apart on the log axis
        ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.18)
    for v, s in ends:
        ax.text(3.1, v, s, color=INK, va="center", fontsize=9)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.2, 0.5, 1, 2, 5]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_xticks(range(4), ["< 20 kt", "20-30 kt", "30-40 kt", "40+ kt"])
    ax.set_xlim(-0.2, 4.3)
    ax.set_xlabel("measured gust that day (nearby airport stations, day and day before)")
    ax.set_ylabel("customers out at the worst moment of the day (log scale)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("Same wind, different damage: ordinary (non-hurricane) days 2014-2025", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(HERE / "figures/utility_gust_profiles.png", dpi=150, facecolor=SURF)


def fig_ranges():
    df = pd.read_csv(HERE / "results/ranges.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), facecolor=SURF, sharey=True)
    subs = [("cov_u_all", "all"), ("cov_u_severe", "severe"), ("cov_u_nonsevere", "not severe")]
    for ax, lead in zip(axes, ["A12", "B12", "A36"]):
        _ax(ax)
        for j, (meth, lab) in enumerate((("fix6", "fix 6 (kept)"), ("new", "new: by predicted level (removed)"))):
            r = df[(df.lead == lead) & (df.method == meth)].iloc[0]
            v = [r[c] for c, _ in subs]
            x = np.arange(3) + (j - 0.5) * 0.36
            ax.bar(x, v, width=0.34, color=PAL[j], label=lab, zorder=3)
            for xi, vi in zip(x, v):
                ax.text(xi, vi + 1, f"{vi:.0f}", ha="center", fontsize=8, color=INK)
        ax.axhline(80, color=MUTED, ls="--", lw=1.2, zorder=2, label="target 80%")
        ax.set_xticks(range(3), [s for _, s in subs])
        ax.set_title(lead.replace("A12", "A 12 h").replace("B12", "B 12 h").replace("A36", "A 36 h"), loc="left",
                     fontsize=11)
    axes[0].set_ylabel("share of counties inside their 80% range (%)")
    axes[0].set_ylim(0, 100)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.99), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(HERE / "figures/range_coverage.png", dpi=150, facecolor=SURF)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["ranges", "utilities"]
    if "ranges" in which:
        fig_ranges()
    if "utilities" in which:
        fig_utilities()
