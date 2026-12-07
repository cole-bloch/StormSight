"""Ours vs NOAA's forecast vs weather only, by how long before landfall the forecast is made.
    .venv/bin/python homemade/figure.py [variant]   -> homemade/figures/leads.png/.pdf"""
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
ROWS = [("NOAA's hurricane forecast (recommended model)", "NOAA's hurricane forecast", ps.ORANGE, "s"),
        ("+ county U-Net land measures (final)", "Ours (no NOAA hurricane forecast)", ps.BLUE, "o"),
        ("weather only (no storm information)", "Weather and county data only", ps.AQUA, "^")]


def main(variant="pictures_global_unet"):
    fs = {12: HERE / f"results/outage2_{variant}.csv", **{L: HERE / f"results/outage2_{variant}_L{L}.csv" for L in (6, 24, 36, 48)}}
    d = pd.concat([pd.read_csv(f).assign(lead=L) for L, f in fs.items() if f.exists()])
    leads = sorted(d.lead.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, (col, title) in zip(axes, (("removed_w", "Error removed (%)"), ("hit_w", "Hit rate (%)"))):
        for key, name, c, mk in ROWS:
            g = d[d.model == key].set_index("lead").reindex(leads)
            ax.plot(leads, g[col], color=c, marker=mk, ms=6, label=name)
        ax.set_title(title)
        ax.set_xticks(leads)
        ax.set_xlabel("Forecast made this many hours before landfall")
        ax.invert_xaxis()
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=3, columnspacing=1.2, handlelength=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"figures/leads.{ext}")
    print(d[d.model.isin([r[0] for r in ROWS])].pivot(index="lead", columns="model", values=["removed_w", "hit_w"]).round(1).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
