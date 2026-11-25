"""Figure for the synthetic-data report: (A) forecast outage against how far the storm passes, (B) causal estimates
against the known truth. Run from the repo root after synthetic_seasons.py and causal_sandbox.py:
python m2/leonida/synthetic_fig.py   (writes figures/leonida/synthetic_report.{png,pdf})"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import paper_style as ps              # noqa: E402

HERE, FIG = Path(__file__).parent, Path("figures/leonida")
ps.apply()
lib = pd.read_csv(HERE / "synthetic_seasons_library.csv")
C = json.load(open(HERE / "causal_sandbox.json"))

fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.6), gridspec_kw={"wspace": 0.5})

a = ax[0]
for sid, g in lib.groupby("storm_id"):
    a.plot(g.offset_km, g.state_median, color=ps.BLUE_RAMP[3], lw=0.6, alpha=0.45)
q = lib.groupby("offset_km").state_median.quantile([.25, .5, .75]).unstack()
a.fill_between(q.index, q[.25], q[.75], color=ps.BLUE, alpha=0.25, lw=0, label="Middle half of storms")
a.plot(q.index, q[.5], color=ps.BLUE_RAMP[7], lw=2.2, label="Median storm")
a.set_xlabel("Leonida's position across the storm track (km; 0 = landfall point)")
a.set_ylabel("Forecast share of customers without power")
a.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); a.set_ylim(0, 0.8)
a.legend(loc="upper left")
a.set_title("A. Each thin line is one real storm, slid across Leonida")

b = ax[1]
order = [("naive", "Naive comparison"), ("regression, region only", "Regression, wealth left out"),
         ("regression", "Regression adjustment"), ("ipw", "Inverse-probability weighting"), ("aipw", "Doubly robust")]
y = np.arange(len(order))[::-1]
truth = 100 * C["true_effect"]
b.axvline(truth, color=ps.INK, lw=1.2, ls="--"); b.text(truth + 0.06, len(order) - 0.45, f"Truth {truth:.1f}", ha="left", fontsize=9, color=ps.INK)
for yy, (k, lab) in zip(y, order):
    e = C["estimates"][k]; ok = e["lo"] <= C["true_effect"] <= e["hi"]
    col = ps.BLUE if ok else ps.ORANGE
    b.hlines(yy, 100 * e["lo"], 100 * e["hi"], color=col, lw=5, alpha=0.4, capstyle="round")
    b.scatter(100 * e["estimate"], yy, s=50, color=col, edgecolor=ps.SURFACE, linewidth=1.3, zorder=3)
    b.text(100 * e["lo"] - 0.12, yy, f"{100 * e['estimate']:.1f}", ha="right", va="center", fontsize=9, color=col, fontweight="bold")
b.set_yticks(y); b.set_yticklabels([l for _, l in order]); b.set_ylim(-0.6, len(order) - 0.1); b.set_xlim(-8, -3.5)
b.grid(axis="y", visible=False)
b.set_xlabel("Estimated effect of hardening on outages (percentage points, 95% interval)")
b.set_title("B. Orange misses the true effect, blue covers it")

FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "synthetic_report.png"); fig.savefig(FIG / "synthetic_report.pdf")
print(q.loc[[-300, -100, 0, 100, 300]].round(3))
