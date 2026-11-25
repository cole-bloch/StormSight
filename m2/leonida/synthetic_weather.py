"""Synthetic numeric weather for Leonida. The footage supplies the weather TYPE at each step (clear, overcast, rain or
storm, fog); real Miami hours of the same type supply the NUMBERS (wind, rain). Runs of one type in the footage are
filled with real Miami runs of that type, so wind and rain keep their real persistence. Each playthrough becomes one
event window for the Milestone 2 fragility ensemble (peak wind, hours above thresholds, total rain).
Run from the repo root: python m2/leonida/synthetic_weather.py <miami_wind.json>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from m2.data import pairs, split, HAZARD, STATIC, SEVERE       # noqa: E402
from m2.run import train_ensemble, draw                       # noqa: E402

HERE = Path(__file__).parent
K = 400
REAL = {"Vice City": "12086", "Leonida Keys": "12087", "Grassrivers": "12021",
        "Ambrosia": "12051", "Port Gellhorn": "12005", "Mount Kalaga": "12077"}
NAMES = list(REAL)
rng = np.random.default_rng(0)

m = pd.DataFrame(json.load(open(sys.argv[1]))["hourly"]).dropna().reset_index(drop=True)
typ = np.where(m.precipitation >= 1.0, "R", np.where(m.weather_code.isin([45, 48]), "F", np.where(m.cloud_cover >= 80, "O", "C")))
wind, rain = m.wind_speed_10m.to_numpy(), m.precipitation.to_numpy()
cut = np.flatnonzero(np.r_[True, typ[1:] != typ[:-1], True])
runs = {k: [(a, b - a) for a, b in zip(cut[:-1], cut[1:]) if typ[a] == k] for k in "CORF"}
runs["F"] = runs["F"] if len(runs["F"]) >= 30 else runs["O"]            # fog is too rare in Miami to resample: use overcast


def fill(seq):
    """Real Miami hour indices for a sequence of weather types, run by run."""
    idx, i = [], 0
    while i < len(seq):
        j = i
        while j < len(seq) and seq[j] == seq[i]:
            j += 1
        need = j - i
        while need > 0:
            long = [r for r in runs[seq[i]] if r[1] >= need]
            a, n = long[rng.integers(len(long))] if long else runs[seq[i]][rng.integers(len(runs[seq[i]]))]
            take = min(need, n); off = rng.integers(0, n - take + 1)
            idx.extend(range(a + off, a + off + take)); need -= take
        i = j
    return np.array(idx)


def features(idx):
    w = wind[idx]
    return {"wind_peak_kt": w.max(), "wind_peak_max_kt": w.max(), "hrs_ge34kt": float((w >= 34).sum()), "hrs_ge50kt": float((w >= 50).sum()),
            "hrs_ge64kt": float((w >= 64).sum()), "dist_km": 300.0, "rain_mm": rain[idx].sum()}


# weather-type sequences: one step = 5 real minutes, about one in-game hour at 144 real minutes per in-game day
log = pd.read_csv(HERE / "leonida_weather_log.csv")
seqs = {}
for v, g in log.groupby("video", sort=False):
    s = g.code.where(g.code.isin(list("CORF"))).ffill().bfill().to_numpy()        # indoor and night steps take the nearest observed type
    seqs[f"Story playthrough {len(seqs) + 1} (hand-labelled)"] = s
L = int(np.mean([len(s) for s in seqs.values()]))
seqs["Free roam before the patch (always clear)"] = np.array(["C"] * L)
scen = {k: [features(fill(s)) for _ in range(K)] for k, s in seqs.items()}
starts = rng.integers(0, len(m) - L, K)
scen["Real Miami, random windows"] = [features(np.arange(a, a + L)) for a in starts]

train, _ = split(); P = pairs(); nets, sc = train_ensemble(P, train)
latest = P.assign(yr=P.storm_id.str[-4:].astype(int)).sort_values("yr").drop_duplicates("fips", keep="last").set_index("fips")
st = latest.loc[[REAL[n] for n in NAMES], STATIC].reset_index(drop=True)
tr = P[P.storm_id.isin(train)]
res = {"steps_per_window": L, "window_in_game_days": round(L / 24, 1), "k": K,
       "type_share": {k: {c: float((s == c).mean()) for c in "CORF"} for k, s in seqs.items()},
       "miami_type_share": {c: float((typ == c).mean()) for c in "CORF"},
       "miami_wind_kt_by_type": {c: {"median": float(np.median(wind[typ == c])), "p95": float(np.quantile(wind[typ == c], .95))} for c in "CORF" if (typ == c).any()},
       "training_wind_peak_kt_min": float(tr.wind_peak_kt.min()), "training_wind_peak_kt_p05": float(tr.wind_peak_kt.quantile(.05)), "scenarios": {}}
out = []
for name, F in scen.items():
    frames = [pd.concat([pd.DataFrame([f] * 6)[HAZARD], st], axis=1) for f in F]
    S, _, _ = draw(nets, sc, frames, np.array(["x"] * 6), rng)            # (K, 6), a fresh latent per window
    mean = S.mean(1); F = pd.DataFrame(F)
    res["scenarios"][name] = {"wind_peak_kt": {"median": float(F.wind_peak_kt.median()), "p90": float(F.wind_peak_kt.quantile(.9)), "max": float(F.wind_peak_kt.max())},
                              "rain_mm": {"median": float(F.rain_mm.median()), "p90": float(F.rain_mm.quantile(.9))},
                              "p_any_hour_ge34kt": float((F.hrs_ge34kt > 0).mean()),
                              "share_below_training_min_wind": float((F.wind_peak_kt < tr.wind_peak_kt.min()).mean()),
                              "outage_state_mean": {"median": float(np.median(mean)), "lo": float(np.quantile(mean, .1)), "hi": float(np.quantile(mean, .9))},
                              "p_state_ge20": float((mean >= SEVERE).mean()),
                              "outage_by_region_median": dict(zip(NAMES, np.median(S, 0).round(4).tolist()))}
    out.append(F.assign(scenario=name, outage_state_mean=mean))
    r = res["scenarios"][name]; print(f"{name:46s} wind {r['wind_peak_kt']['median']:.1f} (p90 {r['wind_peak_kt']['p90']:.1f}) rain {r['rain_mm']['median']:.0f} "
                                      f"outage {r['outage_state_mean']['median']:.3f} [{r['outage_state_mean']['lo']:.3f}, {r['outage_state_mean']['hi']:.3f}] P20 {r['p_state_ge20']:.3f} below-train {r['share_below_training_min_wind']:.2f}")
pd.concat(out).to_csv(HERE / "synthetic_weather.csv", index=False)
json.dump(res, open(HERE / "synthetic_weather.json", "w"), indent=1)
print(res["type_share"], res["miami_wind_kt_by_type"])
