"""Synthetic hurricane seasons for Leonida. Each imaginary year draws a number of threatening storms (Poisson, at the
rate real storms came within 300 km of Miami-Dade in the dataset). Each storm is a real storm from the dataset with
Leonida placed at a random cross-track offset (uniform within 300 km) from its mainland landfall point; rainfall comes
from the real county nearest that spot. The Milestone 2 fragility ensemble turns each into an outage share.
Run from the repo root: python m2/leonida/synthetic_seasons.py   (writes synthetic_seasons.{json,npz})"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import inputs_pipeline as ip                                  # noqa: E402
from m2.data import pairs, split, HAZARD, STATIC, INP, SEVERE  # noqa: E402
from m2.run import train_ensemble, draw                       # noqa: E402
from m2.simulate import hazard_for_advisory                   # noqa: E402
sys.path.insert(0, str(Path(__file__).parent))
from storm_league import REAL, LEO, NAMES                     # noqa: E402

HERE = Path(__file__).parent
OFFS = np.arange(-300, 301, 20.0)          # km, cross-track
K, YEARS = 40, 20000


def main():
    rng = np.random.default_rng(0)
    train, _ = split(); P = pairs(); nets, sc = train_ensemble(P, train)
    tracks = pd.read_parquet(INP / "nhc_ofcl_tracks.parquet")
    lf = pd.read_parquet(INP / "storm_landfalls.parquet").set_index("storm_id")
    latest = P.assign(yr=P.storm_id.str[-4:].astype(int)).sort_values("yr").drop_duplicates("fips", keep="last").set_index("fips")
    st = latest.loc[[REAL[n] for n in NAMES], STATIC].reset_index(drop=True)
    off5 = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]) * 1000.0
    yrs = P.storm_id.str[-4:].astype(int)
    n_years = int(yrs.max() - yrs.min() + 1)
    rate = P[P.fips == "12086"].storm_id.nunique() / n_years
    frames, meta = [], []
    for sid, g in tracks.groupby("storm_id"):
        if sid not in lf.index or sid not in set(P.storm_id):
            continue
        a = g[g.tau == 0].assign(valid_time=lambda d: d.synoptic_time)
        last = g[(g.synoptic_time == g.synoptic_time.max()) & (g.tau > 0)]
        f = pd.concat([a, last]); f = f[f.vmax_kt.notna()].drop_duplicates("valid_time").sort_values("valid_time")
        f = f.assign(tau=(f.valid_time - f.valid_time.min()) / pd.Timedelta(hours=1))
        if len(f) < 3:
            continue
        s = lf.loc[sid]
        anchor = ip._to_xy(pd.Series([s.mainland_landfall_lon]), pd.Series([s.mainland_landfall_lat]))[0]
        xy = ip._to_xy(f.lon, f.lat); i = int(np.hypot(*(xy - anchor).T).argmin())
        d = xy[min(i + 1, len(xy) - 1)] - xy[max(i - 1, 0)]; d = d / max(np.hypot(*d), 1e-6)
        right = np.array([d[1], -d[0]])
        ps = P[P.storm_id == sid]
        for o in OFFS:
            c0 = anchor + right * o * 1000
            C = c0[None] + np.array([LEO[n] for n in NAMES]) * 1000
            cent = pd.DataFrame(C, index=NAMES, columns=["cx", "cy"])
            pts = pd.DataFrame({"fips": np.repeat(NAMES, 5), "x": (C[:, None, 0] + off5[None, :, 0]).ravel(), "y": (C[:, None, 1] + off5[None, :, 1]).ravel()})
            h = hazard_for_advisory(f, np.array(NAMES), pts, cent, None, None).set_index("fips").loc[NAMES].reset_index()
            host = ps.loc[np.hypot(ps.cx - c0[0], ps.cy - c0[1]).idxmin()]
            h["rain_mm"] = host.rain_obs_mm_max
            frames.append(pd.concat([h[HAZARD], st], axis=1))
            meta.append({"storm_id": sid, "name": host["name"], "offset_km": o, "wind_kt": float(h.wind_peak_kt.mean()), "rain_mm": float(host.rain_obs_mm_max)})
        print(sid, len(frames), flush=True)
    M = pd.DataFrame(meta); n = len(frames)
    # the generated model inputs: one row per (library event, region), 7 hazard + 21 static columns
    pd.concat([fr.assign(event=i, region=NAMES, storm_id=meta[i]["storm_id"], offset_km=meta[i]["offset_km"])
               for i, fr in enumerate(frames)], ignore_index=True).to_parquet(HERE / "synthetic_seasons_rows.parquet", index=False)
    S, _, _ = draw(nets, sc, [fr for fr in frames for _ in range(K)], np.array(["x"] * 6), rng)
    S = S.reshape(n, K, 6); M["state_median"] = np.median(S.mean(2), 1)

    cnt = rng.poisson(rate, YEARS); tot = int(cnt.sum())
    e, k = rng.integers(0, n, tot), rng.integers(0, K, tot)
    ev = S[e, k]                                  # (tot, 6) outage share by region for every synthetic storm
    yr = np.repeat(np.arange(YEARS), cnt)
    worst = np.zeros((YEARS, 6)); np.maximum.at(worst, yr, ev)
    state = np.zeros(YEARS); np.maximum.at(state, yr, ev.mean(1))
    q = lambda x, rp: float(np.quantile(x, 1 - 1 / rp))      # noqa: E731
    res = {"rate_per_year": rate, "years_in_data": n_years, "library_events": n, "storms": int(M.storm_id.nunique()), "synthetic_years": YEARS,
           "synthetic_storms": tot, "p_year_no_storm": float((cnt == 0).mean()),
           "state_worst_of_year": {"median": float(np.median(state)), **{f"1_in_{rp}": q(state, rp) for rp in (5, 10, 25, 50, 100)}},
           "p_year_state_ge20": float((state >= SEVERE).mean()), "p_year_state_ge50": float((state >= .5).mean()),
           "event_p_wind_ge64": float((M.wind_kt >= 64).mean()), "event_p_wind_ge34": float((M.wind_kt >= 34).mean()),
           "regions": {nm: {"1_in_10": q(worst[:, i], 10), "1_in_100": q(worst[:, i], 100), "p_year_ge20": float((worst[:, i] >= SEVERE).mean())} for i, nm in enumerate(NAMES)}}
    w = M.sort_values("state_median", ascending=False).head(5)
    res["worst_library_events"] = w[["name", "offset_km", "wind_kt", "state_median"]].round(3).to_dict("records")
    json.dump(res, open(HERE / "synthetic_seasons.json", "w"), indent=1)
    M.to_csv(HERE / "synthetic_seasons_library.csv", index=False)
    np.savez_compressed(HERE / "synthetic_seasons.npz", state=state.astype(np.float32), worst=worst.astype(np.float32), count=cnt)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); main()
