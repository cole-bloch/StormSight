"""Pipeline diagram for the summary PDF.   .venv/bin/python homemade/diagram.py -> homemade/figures/pipeline.png/.pdf"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as ps  # noqa: E402

ps.apply()
FILL = {"data": "#efeee9", "dl": "#cde2fb", "ml": "#fde3d6", "out": "#d3f0e4"}


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=FILL[kind], ec=ps.AXIS, lw=0.8))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=ps.INK)
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=7.2, color=ps.INK2, linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=ps.INK2, shrinkA=2, shrinkB=2))


def main():
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.set_xlim(0, 1), ax.set_ylim(-0.03, 1), ax.axis("off")
    W, H = 0.21, 0.2
    # row 1: inputs
    box(ax, 0.02, 0.76, W, H, "Satellite pictures", "infrared + water vapour,\nevery 6 hours", "data")
    box(ax, 0.275, 0.76, W, H, "Weather models", "everyday global models\n(GFS, GEFS, Canadian, UK,\nECMWF, US Navy)", "data")
    box(ax, 0.53, 0.76, W, H, "Gust + soil forecasts", "GEFS gusts, HRRR soil\nmoisture at each county", "data")
    box(ax, 0.785, 0.76, 0.195, H, "County data", "customers, grid, terrain,\npast outages", "data")
    # row 2: deep learning
    box(ax, 0.02, 0.47, W, H, "1  Satellite network", "CNN: where the storm is,\npeak wind, pressure,\n34 / 50 / 64 kt radii, now", "dl")
    box(ax, 0.26, 0.47, 0.185, H, "2  U-Net", "draws the cloud shield\nand the 34 / 50 / 64 kt\nwind zones", "dl")
    # row 3: forecast
    box(ax, 0.02, 0.18, 0.465, H, "3  Our storm forecast", "boosted trees: position, wind and radii 6 to 72 h ahead\n-> a path; 200 simulated paths from our own past errors;\nour own chance of 34 / 50 / 64 kt wind at each county", "ml")
    box(ax, 0.53, 0.18, 0.45, H, "4  Outage model", "average of four XGBoost models (logit target)\ntrained on measured outages of the other storms", "ml")
    box(ax, 0.53, 0.0, 0.45, 0.12, "Outage forecast", "share of customers without power, per county", "out")
    for a, b in (((0.125, 0.76), (0.125, 0.67)), ((0.20, 0.76), (0.31, 0.67)), ((0.125, 0.47), (0.125, 0.38)), ((0.38, 0.47), (0.33, 0.38)),
                 ((0.465, 0.76), (0.465, 0.38)), ((0.485, 0.28), (0.53, 0.28)), ((0.635, 0.76), (0.66, 0.38)), ((0.88, 0.76), (0.86, 0.38)),
                 ((0.755, 0.18), (0.755, 0.115))):
        arrow(ax, a, b)
    ax.text(0.02, 0.12, "Blue: deep learning.  Orange: boosted trees.\nGrey: public data.\nNot used: NOAA's hurricane forecast, track,\nwind probabilities, or hurricane models.",
            fontsize=7.4, color=ps.INK2, va="top", linespacing=1.4)
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/pipeline.{ext}")


if __name__ == "__main__":
    main()
