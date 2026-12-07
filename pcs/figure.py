"""Figure for the stability check (pcs/figures/stability_<table>.png): every alternative choice's change in error
removed against the headline, with its 95% storm-bootstrap range, grouped by the kind of choice.

    .venv/bin/python pcs/figure.py [L12_pc]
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


def main(name):
    r = pd.read_csv(HERE / f"results/perturbations_{name}.csv")
    r = r[r.group != "headline"].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.2, 0.21 * len(r) + 1.6))
    y = np.arange(len(r))
    for kept, col, lab in ((True, ps.BLUE, "Kept (predicts about as well as the headline)"),
                           (False, ps.ORANGE, "Screened out (clearly worse)")):
        m = (r.kept == kept).to_numpy()
        if m.any():
            ax.errorbar(r.d_removed_w[m], y[m], xerr=[r.d_removed_w[m] - r.d_lo[m], r.d_hi[m] - r.d_removed_w[m]], fmt="o",
                        ms=5, color=col, ecolor=col, elinewidth=1.4, capsize=0, label=lab)
    ax.axvline(0, color=ps.INK2, lw=1, ls="--")
    ax.set_yticks(y, [f"{g}: {a}" for g, a in zip(r.group, r.alternative)], fontsize=8)
    ax.set_ylim(-0.8, len(r) - 0.2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in error removed vs the headline model (points, density-weighted)")
    ax.set_title("One choice changed at a time: the headline barely moves")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2)
    ps.caption(fig, "Dots: change against the headline; lines: 95% range from resampling storms. Leave one storm out, 46 storms.")
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/stability_{name}.{ext}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "L12_pc")
