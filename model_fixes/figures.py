"""model_fixes figures (PNG + PDF in model_fixes/figures/), same style as short_lead/figures.py.

    overfit_checks   change in density-weighted hit rate vs leave-one-storm-out for each overfitting check (A 36 h,
                     B 3 h, C 3 h), 95% intervals, +-3 pt tolerance band
    baselines        our model vs the four baselines at A 36 h, A 3 h, B 3 h (density-weighted hit rate)
    intervals        80% range coverage per method at A 36 h and C 3 h, target band 77-83%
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
SER = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]      # reference categorical slots 1-5, fixed order
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(F / f"{name}.{ext}", dpi=200, facecolor=SURF)
    plt.close(fig)


def overfit_checks():
    o = pd.read_csv(R / "overfit.csv")
    sib = pd.read_csv(R / "sibling_test.csv")
    diag = pd.read_csv(R / "season_diag.csv")
    rows = []
    for pt in ("A36", "B3", "C3"):
        def get(df, lab):
            r = df[df.label == lab]
            return None if r.empty else r.iloc[0]
        for name, r in (("Leave out later same-year storms\n(real-time setting)", get(sib, f"no-future-siblings {pt}")),
                        ("Leave out earlier same-year storms", get(sib, f"no-past-siblings {pt}")),
                        ("Leave out the whole season", get(o, f"0b season-out {pt}")),
                        ("Train on 2016-21, test on 2022-25", get(o, f"0c forward {pt}"))):
            if r is not None:
                rows.append(dict(point=pt, check=name, d=r.d_hit_w, lo=r.d_hit_w_lo, hi=r.d_hit_w_hi))
        rg = diag[diag.label.str.startswith("random groups") & diag.label.str.endswith(" " + pt)]
        if len(rg):
            rows.append(dict(point=pt, check="Leave out random storm groups\n(season-sized; mean of 3)",
                             d=rg.d_hit_w.mean(), lo=rg.d_hit_w.min(), hi=rg.d_hit_w.max()))
    t = pd.DataFrame(rows)
    checks = list(dict.fromkeys(t.check))
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=SURF)
    ax.set_facecolor(SURF)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.8, bottom=0.12)
    ax.axvspan(-3, 3, color=GRID, alpha=0.6, lw=0)
    ax.axvline(0, color=INK2, lw=1)
    name = {"A36": "A  storm lead 36 h", "B3": "B  per-county lead 3 h", "C3": "C  per-county 3 h + observed outages"}
    for k, pt in enumerate(("A36", "B3", "C3")):
        g = t[t.point == pt].set_index("check").reindex(checks)
        y = np.arange(len(checks)) + (k - 1) * 0.22
        ax.errorbar(g.d, y, xerr=[g.d - g.lo, g.hi - g.d], fmt="o", color=SER[k], ms=8, mec=SURF, mew=1.5, lw=1.6,
                    capsize=0, label=name[pt], zorder=3)
    ax.set_yticks(np.arange(len(checks)), checks)
    ax.invert_yaxis()
    ax.set_xlabel("Change in density-weighted hit rate vs leave-one-storm-out (pts); bars = 95% interval "
                  "(random groups: range of 3)")
    ax.text(3.15, 0.012, "plan's tolerance \u00b13 pts", ha="left", va="bottom", fontsize=8.5, color=INK2,
            transform=ax.get_xaxis_transform())
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="upper left", bbox_to_anchor=(0.3, 0.875), ncol=3, frameon=False, fontsize=9)
    fig.text(0.02, 0.94, "Holding out more than one storm costs little, except a whole season at 3 h",
             fontsize=14, color=INK, fontweight="bold")
    fig.text(0.02, 0.895, "Same-year storms overlap in what they teach; the real-time setting (only later storms "
             "removed) costs 1-2 pts.", fontsize=9.5, color=INK2)
    _save(fig, "overfit_checks")


def baselines():
    b = pd.read_csv(R / "fix5.csv")
    pts = ["A36", "A3", "B3"]
    lab = {"A36": "A  36 h before landfall", "A3": "A  3 h before landfall", "B3": "B  3 h per-county lead"}
    names = ["Our model"] + list(dict.fromkeys(b.baseline))
    short = {"Our model": "Our model (best XGBoost)", "B1 NHC wind probabilities": "NHC wind probabilities",
             "B2 wind fragility curve": "Wind fragility curve",
             "B3 SGHOPM-style random forest": "SGHOPM-style random forest",
             "B4 our model without outage history and GEFS": "Ours without outage history & GEFS"}
    fig, ax = plt.subplots(figsize=(11, 6), facecolor=SURF)
    ax.set_facecolor(SURF)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.1)
    w = 0.16
    for k, nm in enumerate(names):
        vals = []
        for p in pts:
            g = b[b.point == p]
            vals.append(g.hit_w.iloc[0] if nm == "Our model" else g[g.baseline == nm].base_hit_w.iloc[0])
        x = np.arange(len(pts)) + (k - (len(names) - 1) / 2) * (w + 0.015)
        bars = ax.bar(x, vals, w, color=SER[k], label=short[nm], zorder=3)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    rand = b.rand_w.iloc[0]
    ax.axhline(rand, color=INK2, ls=(0, (4, 3)), lw=1.2, zorder=2)
    ax.text(len(pts) - 0.5, rand + 1.2, f"random\nguess\n{rand:.1f}%", ha="left", va="bottom", fontsize=9,
            color=INK2)
    ax.set_xlim(-0.5, len(pts) - 0.22)
    ax.set_xticks(np.arange(len(pts)), [lab[p] for p in pts], fontsize=11)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Hit rate, density-weighted (%)")
    ax.set_ylim(0, 85)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="upper left", bbox_to_anchor=(0.06, 0.895), ncol=3, frameon=False, fontsize=9)
    fig.text(0.02, 0.94, "Our model against existing methods, same storms and same honest inputs", fontsize=14,
             color=INK, fontweight="bold")
    fig.text(0.02, 0.02, "Leave-one-storm-out over 46 storms. Baselines use the single NHC forecast; our model averages "
             "200 simulated tracks.", fontsize=8.5, color=INK2)
    _save(fig, "baselines")


def intervals():
    t = pd.read_csv(R / "fix6.csv")
    meth = ["chosen", "joint", "joint-scaled", "residual-only", "track-only"]
    nice = {"chosen": "Track spread + model error (chosen per storm)", "joint": "Track spread + model error",
            "joint-scaled": "... scaled by track spread", "residual-only": "Model error only (conformal-style)",
            "track-only": "Track spread only"}
    pts = [p for p in ("A36", "C3") if p in set(t.point)]
    fig, ax = plt.subplots(figsize=(10, 5.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.12)
    ax.axhspan(77, 83, color=GRID, alpha=0.8, lw=0)
    ax.text(len(pts) - 0.5, 83.5, "target 77-83%", ha="right", fontsize=9, color=INK2)
    w = 0.15
    for k, m in enumerate(meth):
        vals = [t[(t.point == p) & (t.method == m)].cov_w_all.iloc[0] for p in pts]
        x = np.arange(len(pts)) + (k - 2) * (w + 0.015)
        bars = ax.bar(x, vals, w, color=SER[k], label=nice[m], zorder=3)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=9, color=INK)
    lab = {"A36": "A  36 h before landfall", "C3": "C  3 h per-county lead + observed outages"}
    ax.set_xticks(np.arange(len(pts)), [lab[p] for p in pts], fontsize=11)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Share of counties inside their 80% range (%, density-weighted)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.legend(loc="upper left", bbox_to_anchor=(0.06, 0.885), ncol=3, frameon=False, fontsize=9)
    fig.text(0.02, 0.94, "How often the true outage falls inside each county's 80% range", fontsize=14, color=INK,
             fontweight="bold")
    _save(fig, "intervals")


if __name__ == "__main__":
    import sys
    for name in (sys.argv[1:] or ["overfit_checks", "baselines", "intervals"]):
        globals()[name]()
