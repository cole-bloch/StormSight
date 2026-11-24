"""Hand-logged Leonida weather from two full GTA VI playthroughs on YouTube (one storyboard frame every 5 min),
compared with ten years of real hourly Miami weather (Open-Meteo archive).
Codes: I unusable (indoors, menu, close-up), N night, C clear or partly cloudy day, O overcast day, R storm/rain, F fog or haze.
Usage: python weather_log.py <miami.json> <out_dir>   (run from repo root for the figure style)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
OUT = Path(sys.argv[2])
V = {
 "gBLQ-t_tywk": "I N O I N I I I N C  C N I N I N I N I O  C C C I I I N C C I  N C C I O C C I I O "
                "I N N I I I N C I C  R I I I C N N I I I  I I C I I O I N I I  C C C I N N N N N N "
                "I O O I I I I C N I  N I N N N I C I I C  C C I C I N N N C I  C C N I I I I I I I "
                "I I I I C I I I I I  I N O O O O I I I",
 "BGUTv2K_SWs": "I I I C C C R N I C  C I C C I C C C C C  I C C I C I I I I C  O I I N I O C C I I "
                "I I N C C C I I I O  O O O I O C C I I I  C C C C I C I C F C  C C C I C N N C C C "
                "C C C I N N N I N I  I C C C C I C C C C  I C I C C C N N I C  C C I C F C I C C C "
                "C I C C C C F F I I  N O I O I C N N I I  C I C",
}
rows = [(v, i, 150 + 300 * i, c) for v, s in V.items() for i, c in enumerate(s.split())]
log = pd.DataFrame(rows, columns=["video", "frame", "t_s", "code"]); log.to_csv(OUT / "leonida_weather_log.csv", index=False)
print(log.groupby("video").code.value_counts().unstack(fill_value=0))
day = log[log.code.isin(list("CORF"))]
n = len(day); game = day.code.value_counts().reindex(list("CORF"), fill_value=0)

m = json.load(open(sys.argv[1]))["hourly"]; h = pd.DataFrame(m); h["time"] = pd.to_datetime(h.time); h = h[h.is_day == 1].dropna()
def cls(r):
    if r.precipitation >= 1.0: return "R"            # rain heavy enough to see in a small frame
    if r.weather_code in (45, 48): return "F"
    return "O" if r.cloud_cover >= 80 else "C"
h["code"] = [cls(r) for r in h.itertuples()]
real = h.code.value_counts(normalize=True).reindex(list("CORF"), fill_value=0)
nov = h[h.time.dt.month == 11].code.value_counts(normalize=True).reindex(list("CORF"), fill_value=0)
res = {"n_frames": len(log), "n_daylight_outdoor": int(n), "hours_of_play": round(len(log) * 300 / 3600, 1),
       "game_counts": game.to_dict(), "game_share": (game / n).round(3).to_dict(),
       "miami_all_year_share": real.round(3).to_dict(), "miami_november_share": nov.round(3).to_dict(),
       "n_miami_daylight_hours": int(len(h))}
# chance of seeing <= observed rain frames if Leonida rained as often as Miami (frames treated as independent: optimistic)
from scipy.stats import binom
res["p_rain_le_obs_if_miami"] = float(binom.cdf(int(game["R"]), n, real["R"]))
res["p_rain_le_obs_if_miami_november"] = float(binom.cdf(int(game["R"]), n, nov["R"]))
# conservative version: count 30-min blocks instead of 5-min frames
res["p_conservative_blocks"] = float(binom.cdf(int(game["R"]), n // 6, real["R"]))
json.dump(res, open(OUT / "leonida_weather.json", "w"), indent=1); print(json.dumps(res, indent=1))
