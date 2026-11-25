"""Figure for the Leonida experiment. Run from the repo root after leonida_sim.py: python leonida_fig.py <out_dir>"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, ".")
import paper_style as ps              # noqa: E402
import inputs_pipeline as ip          # noqa: E402

OUT = Path(sys.argv[1])
ps.apply()
S = json.load(open(OUT / "leonida_summary.json"))
W = np.load(OUT / "leonida_wind.npz", allow_pickle=True)
NAMES = list(W["names"])
REAL = {"Vice City": "12086", "Leonida Keys": "12087", "Grassrivers": "12021",
        "Ambrosia": "12051", "Port Gellhorn": "12005", "Mount Kalaga": "12077"}
COUNTY = {"12086": "Miami-Dade", "12087": "Monroe", "12021": "Collier", "12051": "Hendry", "12005": "Bay", "12077": "Liberty"}

fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1, 1.05, 1.25], "wspace": 0.32})

# ---- A. everything to scale
a = ax[0]
sig48 = S["error_sigma_km"]["48"]
rmax = float(ip.holland_rmax_km(np.array([130.0]), np.array([26.7]))[0])
a.add_patch(Circle((0, 0), sig48, fc=ps.BLUE_RAMP[0], ec=ps.BLUE_RAMP[3], lw=1))
a.add_patch(Circle((0, 0), rmax, fc=ps.BLUE_RAMP[2], ec=ps.BLUE_RAMP[4], lw=1))
a.add_patch(Rectangle((-5.45, -8), 10.9, 16, fc=ps.ORANGE, ec=ps.SURFACE, lw=1))
a.text(0, sig48 - 16, f"48 h track error, 1 s.d.\n(radius {sig48:.0f} km)", ha="center", va="top", fontsize=8.5, color=ps.INK2)
a.text(0, rmax + 3, f"Ian's eyewall (radius {rmax:.0f} km)", ha="center", va="bottom", fontsize=8.5, color=ps.INK2)
a.annotate("Leonida, whole state\n(10.9 x 16 km)", (0, -8), (0, -58), fontsize=8.5, color=ps.INK,
           arrowprops=dict(arrowstyle="-", color=ps.MUTED, lw=0.8), ha="center", va="top")
a.set_xlim(-102, 102); a.set_ylim(-102, 102); ps.map_axes(a)
a.set_title("A. Leonida at true scale")

# ---- B. how many of the six regions get hurricane-force wind (48 h lead)
b = ax[1]
k = np.arange(7)
dr, dl = np.array(S["48"]["real"]["n_regions_ge64_dist"]), np.array(S["48"]["leonida"]["n_regions_ge64_dist"])
b.bar(k - 0.2, dr, 0.36, color=ps.BLUE, label="Real Florida counties")
b.bar(k + 0.2, dl, 0.36, color=ps.ORANGE, label="Leonida at true scale")
for x, v in list(zip(k - 0.27, dr)) + list(zip(k + 0.27, dl)):
    if v >= 0.005:
        b.text(x, v + 0.012, f"{v:.0%}", ha="center", fontsize=7, color=ps.INK2)
b.set_xticks(k); b.set_xlabel("Regions (of 6) with peak wind of 64 kt or more")
b.set_ylabel("Share of 2,000 simulated tracks"); b.set_ylim(0, 1)
b.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); b.grid(axis="x", visible=False)
b.legend(loc="upper center")
b.set_title("B. Ian, advisory of 26 Sep (48 h lead)")

# ---- C. what the real counterparts lost
c = ax[2]
lab = pd.read_parquet("data/processed/labels_county_storm.parquet")
lab = lab[lab.fips.isin(REAL.values())]
storms = [("AL112017", "Irma 2017", ps.BLUE, "o"), ("AL142018", "Michael 2018", ps.ORANGE, "s"), ("AL092022", "Ian 2022", ps.AQUA, "D")]
rows = pd.read_parquet("m2/out/rows.parquet")
Z = np.load("m2/out/samples.npz")["sim"]
y = np.arange(len(NAMES))[::-1]
for i, n in enumerate(NAMES):
    c.axhline(y[i], color=ps.GRID, lw=0.6, zorder=0)
    m = ((rows.storm_id == "AL092022") & (rows.fips == REAL[n]) & (rows.lead_bucket_h == 24)).to_numpy()
    if m.any():
        lo, hi = np.quantile(Z[:, m], [0.1, 0.9])
        c.plot([lo, hi], [y[i] - 0.22] * 2, color=ps.AQUA, lw=5, alpha=0.35, solid_capstyle="round",
               label="Our 80% forecast interval for Ian (24 h lead)" if n == "Vice City" else None)
for sid, name, col, mk in storms:
    d = lab[lab.storm_id == sid].set_index("fips").peak_frac.clip(upper=1)
    xs = [d.get(REAL[n], np.nan) for n in NAMES]
    off = -0.22 if sid == "AL092022" else 0.0
    c.scatter(xs, y + off, s=55, color=col, marker=mk, edgecolor=ps.SURFACE, linewidth=1.5, zorder=3, label=name)
c.set_yticks(y); c.set_yticklabels([f"{n}\n({COUNTY[REAL[n]]})" for n in NAMES], fontsize=8.5)
c.set_xlim(-0.03, 1.05); c.set_ylim(-0.7, 5.6); c.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
c.set_xlabel("Peak share of customers without power"); c.grid(axis="y", visible=False)
c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
c.set_title("C. What the real counterparts lost")

fig.savefig(OUT / "leonida_experiment.png"); fig.savefig(OUT / "leonida_experiment.pdf")
print("rmax", rmax, "sig48", sig48)
