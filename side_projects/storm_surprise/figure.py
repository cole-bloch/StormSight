"""One figure (PLAN.md step 7): on the fair set E_L (storm not there yet, county < 1% out), density-weighted hit rate
and error removed vs per-county lead, version B vs the best adoptable variant (M), with the random baseline.

    .venv/bin/python storm_surprise/figure.py           (after evaluate.py)
Writes figures/fair_set_vs_lead.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from harness import HERE  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"                   # dataviz default categorical slots 1, 2 (validated)
INK, MUTED, GRID, SURF = "#1f1f1e", "#898781", "#e1e0d9", "#fcfcfb"
BEST = "M"

df = pd.read_csv(HERE / "results/summary.csv")
df = df[df.set == "E"]
leads = [24, 18, 12, 6]
get = lambda v, c: [df[(df.label == v) & (df.L == L)][c].iloc[0] for L in leads]

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURF)
x = list(range(len(leads)))
for ax, col, title, rand in ((axes[0], "hit_w", "Hit rate (density-weighted, %)", True),
                             (axes[1], "removed_w", "Error removed vs naive guess (density-weighted, %)", False)):
    ax.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    b, m = get("B", col), get(BEST, col)
    ax.plot(x, b, color=BLUE, lw=2, marker="o", ms=7, mec=SURF, mew=2, label="B: forecast only", zorder=3)
    ax.plot(x, m, color=ORANGE, lw=2, marker="o", ms=7, mec=SURF, mew=2,
            label="M: + storm surprise as model input", zorder=3)
    if rand:
        r = get("B", "rand_w")
        ax.plot(x, r, color=MUTED, lw=1.5, ls="--", label="random guess", zorder=2)
        ax.text(x[-1] + 0.08, r[-1], f"random\n{r[-1]:.0f}%", color=MUTED, va="center", fontsize=9)
    sep = 2.5 if rand else 0.6                         # label offset in axis units (hit panel spans 0-80)
    ax.text(x[-1] + 0.08, b[-1] + (sep if b[-1] >= m[-1] else -sep), f"B {b[-1]:.1f}", color=INK, va="center",
            fontsize=9)
    ax.text(x[-1] + 0.08, m[-1] + (sep if m[-1] > b[-1] else -sep), f"M {m[-1]:.1f}", color=INK, va="center",
            fontsize=9)
    i12 = leads.index(12)
    ax.annotate(f"{b[i12]:.1f}", (x[i12], b[i12]), textcoords="offset points", xytext=(0, 9 if b[i12] >= m[i12] else -14),
                ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, [f"{L} h" for L in leads])
    ax.set_xlim(-0.3, len(leads) - 0.4)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
axes[0].set_ylim(0, 80)
lo = min(min(get("B", "removed_w")), min(get(BEST, "removed_w")))
hi = max(max(get("B", "removed_w")), max(get(BEST, "removed_w")))
axes[1].set_ylim(lo - 3, hi + 3)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.93), ncol=3, frameon=False, fontsize=9)
fig.supxlabel("per-county lead: forecast issued this many hours before the storm centre reaches the county",
              fontsize=10, color=INK)
fig.suptitle("Counties with no outage yet: adding Florida-style 'storm surprise' does not change the forecast",
             x=0.01, ha="left", fontsize=12, color=INK)
fig.tight_layout(rect=(0, 0, 0.98, 0.88))
out = HERE / "figures/fair_set_vs_lead.png"
fig.savefig(out, dpi=150, facecolor=SURF)
print(out)
