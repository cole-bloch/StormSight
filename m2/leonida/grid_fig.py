"""Figure for grid_launch.py. Run from the repo root: python grid_fig.py <out_dir>"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import paper_style as ps
OUT = Path(sys.argv[1]); ps.apply()
h = pd.read_parquet(OUT / "grid_launch_hourly.parquet")
L = pd.Timestamp("2026-11-19")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=False, gridspec_kw={"wspace": 0.22})
for a, g in zip(ax, ["Lower 48 (reporting BAs)", "Florida"]):
    x = h[h.group == g]
    pl = x[(x.day.dt.dayofweek < 5) & (x.day != L)]
    q = pl.groupby("hr").err_pct.quantile([0.1, 0.5, 0.9]).unstack()
    a.fill_between(q.index + 0.5, q[0.1], q[0.9], color=ps.GRID, label="Other weekdays since 1 Sep, middle 80%")
    a.plot(q.index + 0.5, q[0.5], color=ps.MUTED, lw=1.2, label="Other weekdays, median")
    l = x[x.day == L].sort_values("hr")
    a.plot(l.hr + 0.5, l.err_pct, color=ps.ORANGE, lw=2, marker="o", ms=3.5, label="GTA VI launch day, 19 Nov")
    a.set_xlim(0, 24); a.set_xticks(range(0, 25, 6)); a.set_xlabel("Hour of day (Eastern)")
    a.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    a.set_title("Lower 48" if g.startswith("Lower") else g)
ax[0].set_ylabel("Demand minus day-ahead forecast")
ax[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
fig.savefig(OUT / "grid_launch.png"); fig.savefig(OUT / "grid_launch.pdf")
