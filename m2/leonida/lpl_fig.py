"""Cone-of-uncertainty map and the 'Leonida Power & Light' outage forecast.
Run from the repo root after lpl_forecast.py: python m2/leonida/lpl_fig.py  (writes figures/leonida/leonida_cone.{png,pdf})"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from shapely.geometry import MultiPoint, Point
from shapely.ops import unary_union

sys.path.insert(0, ".")
import paper_style as ps              # noqa: E402

HERE, FIG = Path(__file__).parent, Path("figures/leonida")
ps.apply()
R = json.load(open(HERE / "lpl_forecast.json"))
Z = np.load(HERE / "lpl_forecast.npz")
NAMES = list(Z["names"])
A = Z["anchor"]
km = lambda xy: (np.asarray(xy) - A) / 1000          # noqa: E731   kilometres east/north of Leonida
BOX = dict(boxstyle="round,pad=0.35", fc=ps.SURFACE, ec="none", alpha=0.88)
Q67 = np.sqrt(-2 * np.log(1 / 3))                    # Rayleigh: 67% of track errors fall within Q67 * sigma

trk, sig, sims, land = km(Z["track"]), Z["sigma_km"] * Q67, km(Z["sims"]), km(Z["land"])
circ = [Point(p).buffer(max(r, 1), 48) for p, r in zip(trk, sig)]
cone = unary_union([MultiPoint(list(a.exterior.coords) + list(b.exterior.coords)).convex_hull for a, b in zip(circ, circ[1:])])
i0 = int(np.argmin(np.hypot(*trk.T)))
width, miss = 2 * sig[i0], float(np.hypot(*trk[i0]))

fig, ax = plt.subplots(1, 2, figsize=(12.6, 5.2), gridspec_kw={"width_ratios": [1, 1.12], "wspace": 0.42})

# ---- A. the cone, with Leonida to scale
a = ax[0]
for x, y in land:
    a.add_patch(Rectangle((x - 5, y - 5), 10, 10, fc="#dedcd3", ec="#dedcd3", lw=0.3, zorder=1))
a.fill(*cone.exterior.xy, fc=ps.BLUE_RAMP[2], ec=ps.BLUE_RAMP[4], lw=1, alpha=0.38, zorder=2)
for s in sims[:30]:
    a.plot(s[:, 0], s[:, 1], color=ps.BLUE_RAMP[5], lw=0.5, alpha=0.35, zorder=3)
a.plot(trk[:, 0], trk[:, 1], color=ps.BLUE_RAMP[7], lw=2, zorder=4)
a.scatter(trk[:, 0], trk[:, 1], s=14, color=ps.BLUE_RAMP[7], zorder=4)
a.add_patch(Rectangle((-5.45, -8), 10.9, 16, fc=ps.ORANGE, ec=ps.SURFACE, lw=0.8, zorder=5))
a.annotate("Leonida, whole state,\nto scale", (5.45, 0), (90, -215), fontsize=9, color=ps.INK, va="center", bbox=BOX,
           arrowprops=dict(arrowstyle="-", color=ps.INK2, lw=0.8), zorder=6)
a.text(-415, 400, "NHC forecast track (dark)\nand 30 simulated tracks", fontsize=8.5, color=ps.INK2, va="top", bbox=BOX, zorder=7)
a.text(-415, -330, f"Shaded cone: where the centre falls\n2 times in 3. At Leonida it is\n{width:.0f} km wide; the state is 10.9 km.",
       fontsize=8.5, color=ps.INK2, va="bottom", bbox=BOX, zorder=7)
a.set_xlim(-430, 330); a.set_ylim(-340, 420); a.set_aspect("equal")
a.set_xticks([]); a.set_yticks([]); a.grid(False)
for sp in a.spines.values():
    sp.set_visible(False)
a.plot([200, 300], [-320, -320], color=ps.INK2, lw=1.5, zorder=7); a.text(250, -310, "100 km", ha="center", fontsize=8, color=ps.INK2, zorder=7)
a.set_title(f"A. Ian's forecast cone, advisory of 26 Sep 2022")

# ---- B. Leonida Power & Light outage forecast
b = ax[1]
y = np.arange(len(NAMES))[::-1].astype(float)
for lead, col, off in (("48", ps.BLUE, 0.17), ("12", ps.ORANGE, -0.17)):
    r = R["leonida"][lead]["regions"]
    lo, hi, med = (np.array([r[n][k] for n in NAMES]) for k in ("lo", "hi", "median"))
    b.hlines(y + off, lo, hi, color=col, lw=6, alpha=0.35, capstyle="round")
    b.scatter(med, y + off, s=46, color=col, edgecolor=ps.SURFACE, linewidth=1.3, zorder=3,
              label=f"{lead} h lead: median and 80% interval")
    for yy, n in zip(y + off, NAMES):
        b.text(1.07, yy, f"{r[n]['p_severe']:.0%}", va="center", ha="center", fontsize=8.5, color=col, fontweight="bold")
b.text(1.07, 5.55, "Chance of\n20%+ out", ha="center", va="bottom", fontsize=8, color=ps.INK2)
b.set_yticks(y); b.set_yticklabels(NAMES); b.set_ylim(-0.6, 6.2); b.set_xlim(-0.02, 1.13)
b.set_xticks(np.arange(0, 1.01, 0.2)); b.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
b.set_xlabel("Forecast peak share of customers without power"); b.grid(axis="y", visible=False)
b.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2)
b.set_title("B. Leonida Power & Light outage forecast")

FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "leonida_cone.png"); fig.savefig(FIG / "leonida_cone.pdf")
print(f"cone width at Leonida {width:.0f} km = {width / 10.9:.0f} x state width; forecast track passes {miss:.0f} km away; tau {Z['tau'][i0]:.0f} h")
