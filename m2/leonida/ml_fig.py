"""Figure for the machine-learning part of the Leonida side quest.
Run from the repo root: python m2/leonida/ml_fig.py   (writes figures/leonida/leonida_ml.{png,pdf})"""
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
R = json.load(open(HERE / "weather_ml.json"))
V = json.load(open(HERE / "vae_frames.json"))
N = np.load(HERE / "weather_null_144.npz")
L = pd.read_csv(HERE / "storm_league.csv").head(12).iloc[::-1]

fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.1), gridspec_kw={"width_ratios": [1, 1.15, 1.1], "wspace": 0.5})

# ---- A. which features can read the weather off a frame
a = ax[0]
rows = [("CLIP, linear probe", R["probe"]["clip_probe"]["lovo_accuracy"]),
        ("Our VAE latents,\nlinear probe", V["probe_lovo_accuracy"]),
        ("Colour statistics,\nlinear probe", R["probe"]["colour_baseline"]["lovo_accuracy"]),
        ("CLIP, zero-shot\n(no labels)", R["zero_shot"]["accuracy_4"])]
y = np.arange(len(rows))[::-1]
a.barh(y, [v for _, v in rows], 0.55, color=ps.BLUE)
for yy, (_, v) in zip(y, rows):
    a.text(v + 0.015, yy, f"{v:.0%}", va="center", fontsize=9, color=ps.INK2)
maj = max(pd.Series(np.where(pd.read_csv(HERE / "leonida_weather_log.csv").code.isin(list("ORF")), "X",
                             pd.read_csv(HERE / "leonida_weather_log.csv").code)).value_counts(normalize=True))
a.axvline(maj, color=ps.MUTED, lw=1, ls=(0, (3, 3)))
a.text(maj + 0.01, 3.47, "always guess\n\"indoors\"", fontsize=7.5, color=ps.MUTED, va="center")
a.set_yticks(y); a.set_yticklabels([n for n, _ in rows]); a.set_xlim(0, 1); a.set_ylim(-0.5, 3.75)
a.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); a.grid(axis="y", visible=False)
a.set_xlabel("Agreement with hand labels,\ntrained on one playthrough, tested on the other")
a.set_title("A. Reading weather off a frame")

# ---- B. generative null for "sunnier than Miami"
b = ax[1]
bins = np.linspace(0, 1, 41)
p = R["generative_null"]["144 min per in-game day"]
b.hist(N["resampled"], bins, density=True, color=ps.BLUE, alpha=0.55, label=f"Windows resampled from the real Miami record\n({p['miami_resampled']['p_ge_hand']:.0%} are as sunny as Leonida)")
b.hist(N["markov"], bins, density=True, histtype="step", color=ps.AQUA, lw=2, label=f"Markov-chain weather generator fit to Miami\n({p['markov_generator']['p_ge_hand']:.0%} are as sunny as Leonida)")
h = R["hand_clear_share"]
top = b.get_ylim()[1]; b.set_ylim(0, top * 1.75)
b.plot([h, h], [0, top * 1.08], color=ps.ORANGE, lw=2.5)
p = R["generative_null"]["144 min per in-game day"]
b.text(h + 0.02, top * 1.05, f"Leonida\n{h:.0%}", color=ps.ORANGE, fontsize=9, va="top", fontweight="bold")
b.set_xlabel("Clear share of daylight frames, seen through\nthe same gaps as the game footage")
b.set_ylabel("Density"); b.set_yticks([]); b.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); b.set_xlim(0, 1.12)
b.legend(loc="upper left", fontsize=8, handlelength=1.4)
b.set_title("B. Is Leonida sunnier than Miami?")


# ---- C. which real storm would hurt Leonida most
c = ax[2]
y = np.arange(len(L))
c.hlines(y, L.state_lo, L.state_hi, color=ps.BLUE, lw=5, alpha=0.35, capstyle="round")
c.scatter(L.state_median, y, s=42, color=ps.BLUE, edgecolor=ps.SURFACE, linewidth=1.2, zorder=3)
c.set_yticks(y); c.set_yticklabels([f"{n} {yr}" for n, yr in zip(L.name, L.year)]); c.set_xlim(0, 1)
c.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); c.grid(axis="y", visible=False)
c.set_xlabel("Forecast mean outage share across Leonida\n(median and 80% interval)")
c.set_title("C. Leonida's worst storms")

FIG.mkdir(parents=True, exist_ok=True)
fig.savefig(FIG / "leonida_ml.png"); fig.savefig(FIG / "leonida_ml.pdf")

# ---- second figure: the VAE's reconstructions and a night-to-day walk through its latent space
import matplotlib.image as mpimg      # noqa: E402
VD = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if VD:
    rec, walk = mpimg.imread(VD / "vae_recon.png"), mpimg.imread(VD / "vae_walk.png")
    h = rec.shape[0] // 2
    parts = [("Real frames", rec[:h]), ("VAE reconstructions", rec[h:]), ("Latent walk from the average night frame to the average clear-day frame", walk)]
    f2, ax2 = plt.subplots(3, 1, figsize=(11, 3.2), gridspec_kw={"hspace": 0.32})
    for a2, (ttl, im) in zip(ax2, parts):
        a2.imshow(im); a2.axis("off"); a2.set_title(ttl, fontsize=9.5, pad=3)
    f2.savefig(FIG / "leonida_vae.png"); f2.savefig(FIG / "leonida_vae.pdf")
