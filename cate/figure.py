"""Figures for the CATE score (PNG + PDF in cate/figures/). Colours: the project's validated palette (paper_style.py).

    cate_model   real vs forecast effect of being in the 34 / 50 / 64 kt zone, headline model, and the share recovered
                 at each lead time
    cate_unet    the same real outages with the wind zone drawn by NOAA and by the U-Net
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as ps  # noqa: E402

ps.apply()
F = HERE / "figures"
F.mkdir(exist_ok=True)
KTS = (34, 50, 64)
W = "density-weighted"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(F / f"{name}.{ext}")
    plt.close(fig)


def pair_bars(ax, a, b, a_ci, b_ci, labels, la, lb):
    x = np.arange(len(labels))
    for off, v, ci, col, lab in ((-0.19, a, a_ci, ps.BLUE, la), (0.19, b, b_ci, ps.ORANGE, lb)):
        ax.bar(x + off, v, 0.34, color=col, label=lab)
        ax.errorbar(x + off, v, yerr=[np.subtract(v, ci[0]), np.subtract(ci[1], v)], fmt="none", ecolor=ps.INK2, elinewidth=1,
                    capsize=2.5)
        for xi, vi, hi in zip(x + off, v, ci[1]):
            ax.text(xi, hi + 1.2, f"{vi:+.0f}", ha="center", va="bottom", fontsize=8.5, color=ps.INK)
    ax.set_xticks(x, labels)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")


def cate_model():
    s = pd.read_csv(HERE / "results/cate_scores.csv")
    s = s[(s.weights == W) & (s.context == "all counties")]
    head = "B 12 h (headline)" if (s.model == "B 12 h (headline)").any() else s.model.iloc[0]
    h = s[(s.model == head) & (s.estimate == "pooled")].set_index("kt").loc[list(KTS)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.1, 1]})
    pair_bars(a1, h.cate_real.values, h.cate_model.values, (h.real_lo.values, h.real_hi.values),
              (h.model_lo.values, h.model_hi.values), [f"≥ {k} kt zone" for k in KTS], "Real outages", "Model's forecast")
    a1.set_ylabel("Extra customers out vs counties outside\nthe 34 kt zone (points)")
    a1.set_title(f"The model flattens the wind-zone step ({head.split(' (')[0]})")
    leads = s[s.model.str.match(r"A \d+ h, no gust fill") & (s.estimate == "pooled")].copy()
    if len(leads):
        leads["lead"] = leads.model.str.extract(r"A (\d+) h")[0].astype(int)
        for kt, col in zip(KTS, ps.CAT):
            g = leads[leads.kt == kt].sort_values("lead")
            a2.plot(g.lead, g.recovered, color=col, marker="o", ms=5, label=f"≥ {kt} kt")
            a2.annotate(f"≥ {kt} kt", (g.lead.iloc[0], g.recovered.iloc[0]), xytext=(-6, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=ps.INK)
        a2.axhline(100, color=ps.AXIS, lw=1, ls="--")
        a2.text(72, 101.5, "100% = the real effect", fontsize=8, color=ps.INK2, ha="left", va="bottom")
        a2.set_xlim(78, 0)
        a2.set_xticks([72, 48, 36, 24, 12, 3])
        a2.set_ylim(0, 110)
        a2.set_xlabel("Forecast lead before landfall (h)")
        a2.set_ylabel("Share of the real effect in the forecast (%)")
        a2.set_title("It recovers more closer to landfall")
    else:
        a2.set_axis_off()
    ps.caption(fig, "Density-weighted; bars show 95% ranges from resampling storms. Wind zones: NOAA's record (HURDAT2 wind radii).")
    save(fig, "cate_model")


def cate_unet():
    u = pd.read_csv(HERE / "results/cate_unet.csv")
    u = u[(u.weights == W) & (u.context == "all counties") & (u.estimate == "pooled")]
    n, un = (u[u.zone == z].set_index("kt").loc[list(KTS)] for z in ("NOAA, frame times", "U-Net"))
    fig, ax = plt.subplots(figsize=(6.2, 4.1))
    pair_bars(ax, n.cate.values, un.cate.values, (n.lo.values, n.hi.values), (un.lo.values, un.hi.values),
              [f"≥ {k} kt zone" for k in KTS], "Zone drawn by NOAA (after the fact)", "Zone drawn by the U-Net (satellite only)")
    ax.set_ylabel("Extra customers out vs counties outside\nthat source's 34 kt zone (points)")
    ax.set_title("U-Net wind zones separate outages almost like NOAA's")
    ps.caption(fig, "Real outages, density-weighted; 95% ranges from resampling storms. Same satellite frame times for both.")
    save(fig, "cate_unet")


if __name__ == "__main__":
    cate_model()
    cate_unet()
