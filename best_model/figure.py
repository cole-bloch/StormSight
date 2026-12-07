"""Change in error removed of the recommended model vs the headline, on every table and split, with 95% ranges.

    .venv/bin/python best_model/figure.py     -> best_model/figures/confirm.png (+ .pdf)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_style as ps  # noqa: E402

ps.apply()
ROWS = [("L12_pc", "LOSO", "B 12 h (headline table; used to pick)"), ("L12_pc", "real-time", "B 12 h, real-time split"),
        ("L12_pc", "forward", "B 12 h, train 2016-21, test 2022-25"), ("L3_pc", "LOSO", "B 3 h"), ("L6_pc", "LOSO", "B 6 h"),
        ("L24_pc", "LOSO", "B 24 h"), ("L36_pc", "LOSO", "B 36 h"), ("L12", "LOSO", "A 12 h (before landfall)"),
        ("L12", "real-time", "A 12 h, real-time split"), ("L12", "forward", "A 12 h, train 2016-21, test 2022-25"),
        ("outage", "LOSO", "A 36 h (original export)")]


def main(model="mean of four"):
    r = pd.read_csv(HERE / "results/confirm.csv").drop_duplicates(["table", "check", "model"])
    r = r[r.model == model].set_index(["table", "check"])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for i, (t, c, name) in enumerate(ROWS):
        k = r.loc[(t, c)]
        y = len(ROWS) - 1 - i
        ax.plot([k.d_removed_w_lo, k.d_removed_w_hi], [y, y], color=ps.INK2, lw=1.2)
        ax.plot(k.d_removed_w, y, "o", color=ps.BLUE, ms=7)
        ax.text(k.d_removed_w_hi + 0.2, y, f"{k.d_removed_w:+.1f}", va="center", fontsize=8.5, color=ps.INK)
    ax.axvline(0, color=ps.INK2, lw=1, ls="--")
    ax.set_yticks(range(len(ROWS)), [x[2] for x in ROWS][::-1])
    ax.set_xlabel("Change in error removed vs the headline model (points, density-weighted)")
    ax.set_title("Recommended model (average of four) against the headline")
    ax.grid(axis="y", visible=False)
    ps.caption(fig, "Dot: change on all storms. Line: 95% range, resampling storms 1,000 times. Right of the dashed line = better.")
    (HERE / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/confirm.{ext}")


if __name__ == "__main__":
    main()
