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
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=ps.INK)
    ax.text(x + w / 2, y + h - 0.085, body, ha="center", va="top", fontsize=6.8, color=ps.INK2, linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=ps.INK2, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.set_xlim(-0.03, 1.03), ax.set_ylim(-0.03, 1), ax.axis("off")
    H = 0.2
    # row 1: public data
    box(ax, 0.0, 0.78, 0.39, 0.18, "Storm pictures", "satellite infrared + water vapour, every 6 hours", "data")
    box(ax, 0.43, 0.78, 0.16, 0.18, "Weather models", "7 everyday global\nmodels (GFS,\nECMWF, UK, ...)", "data")
    box(ax, 0.63, 0.78, 0.165, 0.18, "Weather + county", "gust + soil forecasts,\ncustomers, grid,\nterrain, past outages", "data")
    box(ax, 0.835, 0.78, 0.165, 0.18, "Land pictures", "Sentinel-2, taken\nbefore each county's\nfirst storm", "data")
    # row 2: deep learning
    box(ax, 0.0, 0.5, 0.18, H, "1 Satellite network", "CNN: storm position,\npeak wind, pressure,\nwind radii, now", "dl")
    box(ax, 0.21, 0.5, 0.18, H, "2 Boundary tracker", "U-Net: cloud shield\nand 34 / 50 / 64 kt\nwind boundaries", "dl")
    box(ax, 0.835, 0.5, 0.165, H, "5 County U-Net", "maps trees, tree\nheight and buildings\nin every county", "dl")
    # row 3: boosted trees
    box(ax, 0.0, 0.2, 0.59, H, "3 Our storm forecast", "boosted trees: position, wind and radii 6 to 72 h ahead = a path;\n200 simulated paths from our own past errors;\nour own chance of 34 / 50 / 64 kt wind at each county", "ml")
    box(ax, 0.65, 0.2, 0.35, H, "4 Outage model", "average of four XGBoost models,\ntrained on measured outages\nof the other storms", "ml")
    box(ax, 0.65, 0.0, 0.35, 0.12, "Outage forecast", "share of customers out, per county", "out")
    for a, b in (((0.09, 0.768), (0.09, 0.712)), ((0.30, 0.768), (0.30, 0.712)), ((0.09, 0.488), (0.09, 0.412)), ((0.30, 0.488), (0.30, 0.412)),
                 ((0.51, 0.768), (0.51, 0.412)), ((0.602, 0.3), (0.638, 0.3)), ((0.7125, 0.768), (0.7125, 0.412)), ((0.9175, 0.768), (0.9175, 0.712)),
                 ((0.9175, 0.488), (0.9175, 0.412)), ((0.825, 0.188), (0.825, 0.132))):
        arrow(ax, a, b)
    ax.text(0.0, 0.13, "Blue: deep learning.  Orange: boosted trees.  Grey: public data.\nNot used anywhere: NOAA's hurricane forecast, official track,\nwind probabilities, or hurricane models.",
            fontsize=7.4, color=ps.INK2, va="top", linespacing=1.4)
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/pipeline.{ext}")


if __name__ == "__main__":
    main()
