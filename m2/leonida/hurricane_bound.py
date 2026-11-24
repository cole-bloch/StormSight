"""Rule of three: zero hurricanes seen in n in-game days gives a 95% upper bound of -ln(0.05)/n (about 3/n) per day.
Run from the repo root: python m2/leonida/hurricane_bound.py   (writes m2/leonida/hurricane_bound.json)"""
import json
import math
from pathlib import Path

HERE = Path(__file__).parent
HOURS = json.load(open(HERE / "leonida_weather.json"))["hours_of_play"]        # footage sampled, real hours
DAY_MIN = {"reported for GTA VI (unconfirmed)": 144, "GTA V": 48}             # real minutes per in-game day
MIAMI_RETURN_YEARS = 6.0     # approximate NHC return period for a hurricane passing within 50 nmi of Miami
K = -math.log(0.05)

out = {"hours_of_play": HOURS, "miami_rate_per_day": 1 / (MIAMI_RETURN_YEARS * 365.25), "cases": {}}
for name, m in DAY_MIN.items():
    n = HOURS * 60 / m
    need_days = K * MIAMI_RETURN_YEARS * 365.25
    out["cases"][name] = {"min_per_day": m, "in_game_days": round(n, 1), "upper_per_day": round(K / n, 3),
                          "upper_per_year": round(K / n * 365.25, 0),
                          "ratio_to_miami": round(K / n * MIAMI_RETURN_YEARS * 365.25, 0),
                          "real_hours_needed_to_reject_miami_rate": round(need_days * m / 60, 0)}
    print(name, out["cases"][name])
json.dump(out, open(HERE / "hurricane_bound.json", "w"), indent=1)
