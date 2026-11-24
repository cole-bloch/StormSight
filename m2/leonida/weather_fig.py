import json, sys
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np
sys.path.insert(0, "."); import paper_style as ps
OUT = Path(sys.argv[1]); ps.apply(); r = json.load(open(OUT / "leonida_weather.json"))
lab = {"C": "Clear or partly cloudy", "O": "Overcast", "R": "Storm or visible rain", "F": "Fog or haze"}
k = list(lab); y = np.arange(len(k))[::-1]
g = [r["game_share"][c] for c in k]; m = [r["miami_all_year_share"][c] for c in k]
fig, ax = plt.subplots(figsize=(6.6, 3.3))
ax.barh(y + 0.19, g, 0.34, color=ps.ORANGE, label=f"Leonida ({r['n_daylight_outdoor']} daylight frames, {r['hours_of_play']} h of play)")
ax.barh(y - 0.19, m, 0.34, color=ps.BLUE, label="Miami, daylight hours 2016-2025")
for yy, v in list(zip(y + 0.19, g)) + list(zip(y - 0.19, m)):
    ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=8.5, color=ps.INK2)
ax.set_yticks(y); ax.set_yticklabels([lab[c] for c in k]); ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"); ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of daylight time"); ax.legend(loc="lower right")
ax.set_title("Daylight weather in Leonida footage and in Miami")
fig.savefig(OUT / "leonida_weather.png"); fig.savefig(OUT / "leonida_weather.pdf")
