"""One chart for the add and swap tests: error removed and hit rate per variant, with 95% ranges (PLAN.md section 10).

Ranges are the paired storm-bootstrap range of each variant's change against the headline, drawn around the variant's
value. Colours: the project's validated palette (paper_style.py; blue / orange / aqua pass the colour-blind checks
as a set of three), one colour per test, with the test named under each group.

    .venv/bin/python unet_features/figure.py     -> unet_features/figures/unet_tests.png (+ .pdf)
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
ORDER = [("FULL", "Headline\n(FULL)", "ref"), ("ADD", "ADD\n+ U-Net", "add"), ("ADD-STATE", "ADD-STATE\n+ storm state", "add"),
         ("ADD-placebo", "ADD\nplacebo", "add"), ("DROP", "DROP\nno NHC now", "swap"), ("SWAP", "SWAP\n+ U-Net", "swap"),
         ("SWAP-placebo", "SWAP\nplacebo", "swap"), ("NOAA-SWAP", "NOAA-SWAP\n(not honest)", "swap")]
COL = {"ref": ps.AQUA, "add": ps.BLUE, "swap": ps.ORANGE}
NAME = {"ref": "Headline", "add": "Add test: headline + outlines", "swap": "Swap test: NHC's right-now inputs removed"}


def main():
    s = pd.read_csv(HERE / "results/summary.csv")
    s = s[(s.table == "B 12 h") & s.variant.isin([o[0] for o in ORDER])].drop_duplicates("variant").set_index("variant")
    order = [o for o in ORDER if o[0] in s.index]
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.6), sharex=True)
    x = np.arange(len(order))
    for ax, (col, dcol, title) in zip(axes, (("removed_w", "d_removed_w", "Error removed (%, density-weighted)"),
                                             ("hit_w", "d_hit_w", "Hit rate (%, density-weighted; random guess 8.7%)"))):
        v = np.array([s.loc[o[0], col] for o in order])
        lo = np.array([s.loc[o[0], col] + s.loc[o[0], dcol + "_lo"] - s.loc[o[0], dcol] for o in order])
        hi = np.array([s.loc[o[0], col] + s.loc[o[0], dcol + "_hi"] - s.loc[o[0], dcol] for o in order])
        ax.bar(x, v, 0.62, color=[COL[o[2]] for o in order])
        isref = np.array([o[2] == "ref" for o in order])
        ax.errorbar(x[~isref], v[~isref], yerr=[(v - lo)[~isref], (hi - v)[~isref]], fmt="none", ecolor=ps.INK2, elinewidth=1,
                    capsize=3)
        ax.axhline(v[0], color=ps.INK2, lw=1, ls="--")
        for xi, vi, h in zip(x, v, np.where(isref, v, hi)):
            ax.text(xi, h + 0.25, f"{vi:.1f}", ha="center", va="bottom", fontsize=8.5, color=ps.INK)
        pad = max(1.5, (hi.max() - lo.min()) * 0.25)
        ax.set_ylim(min(lo.min(), v.min()) - pad, max(hi.max(), v.max()) + pad)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[1].set_xticks(x, [o[1] for o in order])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[k]) for k in ("ref", "add", "swap")]
    axes[0].legend(handles, [NAME[k] for k in ("ref", "add", "swap")], loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=3)
    ps.caption(fig, "Per-county 12 h lead, leave one storm out (46 storms). Whiskers: 95% range of the change vs the headline "
                    "(dashed line), resampling storms.\nThe y-axes do not start at 0, to make the small differences visible.")
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/unet_tests.{ext}")


if __name__ == "__main__":
    main()
