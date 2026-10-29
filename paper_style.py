"""Figure style for visualizations.ipynb: one validated, colorblind-safe palette, and PDF + PNG export to figures/paper/.

Palette checks (dataviz validator, light surface):
- categorical slots 1-3 (blue, orange, aqua) pass all-pairs CVD and normal-vision separation, so up to three
  series can share any chart form; aqua sits below 3:1 contrast, so it always comes with a legend or direct label;
- the 5-step intensity ramp (blue 250 -> 700) passes the ordinal checks (monotone lightness, visible gaps);
- sequential = one blue hue light -> dark; diverging = blue <-> red with a grey midpoint.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

PAPER = Path("figures/paper")

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
LAND, LAND_EDGE = "#efeee9", "#d6d5cd"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
CAT = [BLUE, ORANGE, AQUA]                                  # never more than three categorical series per chart
RED = "#e34948"
BLUE_RAMP = ["#eef5fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = mcolors.LinearSegmentedColormap.from_list("seq", BLUE_RAMP)
DIV = mcolors.LinearSegmentedColormap.from_list("div", ["#0d366b", "#3987e5", "#9ec5f4", "#f0efec",
                                                        "#f4a9a8", "#e34948", "#8f2324"])

# Saffir-Simpson classes at landfall, as an ordinal ramp
INTENSITY = [("TS", 34, 63), ("Cat 1-2", 64, 95), ("Cat 3", 96, 112), ("Cat 4", 113, 136), ("Cat 5", 137, 999)]
INTENSITY_COLORS = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]


def intensity_class(vmax_kt):
    for (name, lo, hi) in INTENSITY:
        if lo <= vmax_kt <= hi:
            return name
    return None


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "text.color": INK, "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 9.5, "legend.fontsize": 8.5, "legend.frameon": False,
        "lines.linewidth": 2, "patch.linewidth": 0, "savefig.dpi": 200, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    PAPER.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    """Write figures/paper/<name>.pdf and .png."""
    for ext in ("pdf", "png"):
        fig.savefig(PAPER / f"{name}.{ext}")


def map_axes(ax):
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return ax


def caption(fig, text, y=-0.02):
    fig.text(0.01, y, text, fontsize=8, color=INK2, ha="left", va="top", wrap=True)


mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=CAT)
