"""Which real hurricane would hurt Leonida most? For every storm in the dataset, drop Leonida (true scale) on the storm's
US mainland landfall point, compute the wind it would have felt from the NHC analysis positions (tau = 0 of every
advisory), take rainfall from the real county nearest the landfall, and run the Milestone 2 fragility ensemble.
Run from the repo root: python m2/leonida/storm_league.py   (writes m2/leonida/storm_league.csv)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import inputs_pipeline as ip                                  # noqa: E402
from m2.data import pairs, split, HAZARD, STATIC, INP, SEVERE  # noqa: E402
from m2.run import train_ensemble, draw                       # noqa: E402
from m2.simulate import hazard_for_advisory                   # noqa: E402

HERE = Path(__file__).parent
REAL = {"Vice City": "12086", "Leonida Keys": "12087", "Grassrivers": "12021",
        "Ambrosia": "12051", "Port Gellhorn": "12005", "Mount Kalaga": "12077"}
LEO = {"Vice City": (4.0, -3.0), "Leonida Keys": (0.5, -7.5), "Grassrivers": (-3.0, -4.5),
       "Ambrosia": (0.0, 1.0), "Port Gellhorn": (-4.5, 2.5), "Mount Kalaga": (0.0, 7.0)}
NAMES = list(REAL)


def main():
    rng = np.random.default_rng(0)
    train, test = split()
    P = pairs()
    nets, sc = train_ensemble(P, train)
    tracks = pd.read_parquet(INP / "nhc_ofcl_tracks.parquet")
    lf = pd.read_parquet(INP / "storm_landfalls.parquet").set_index("storm_id")
    latest = P.assign(yr=P.storm_id.str[-4:].astype(int)).sort_values("yr").drop_duplicates("fips", keep="last").set_index("fips")
    st = latest.loc[[REAL[n] for n in NAMES], STATIC].reset_index(drop=True)
    off = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]) * 1000.0
    rec = []
    for sid, g in tracks.groupby("storm_id"):
        if sid not in lf.index or sid not in set(P.storm_id):
            continue
        # analysis positions of every advisory, then the last advisory's forecast where the archive stops early
        a = g[g.tau == 0].assign(valid_time=lambda d: d.synoptic_time)
        last = g[(g.synoptic_time == g.synoptic_time.max()) & (g.tau > 0)]
        f = pd.concat([a, last])
        f = f[f.vmax_kt.notna()].drop_duplicates("valid_time").sort_values("valid_time")
        f = f.assign(tau=(f.valid_time - f.valid_time.min()) / pd.Timedelta(hours=1))
        if len(f) < 3:
            continue
        s = lf.loc[sid]
        anchor = ip._to_xy(pd.Series([s.mainland_landfall_lon]), pd.Series([s.mainland_landfall_lat]))[0]
        C = anchor[None] + np.array([LEO[n] for n in NAMES]) * 1000
        cent = pd.DataFrame(C, index=NAMES, columns=["cx", "cy"])
        pts = pd.DataFrame({"fips": np.repeat(NAMES, len(off)), "x": (C[:, None, 0] + off[None, :, 0]).ravel(),
                            "y": (C[:, None, 1] + off[None, :, 1]).ravel()})
        h = hazard_for_advisory(f, np.array(NAMES), pts, cent, None, None).set_index("fips").loc[NAMES].reset_index()
        ps = P[P.storm_id == sid]
        host = ps.loc[np.hypot(ps.cx - anchor[0], ps.cy - anchor[1]).idxmin()]      # real county nearest the landfall
        h["rain_mm"] = host.rain_obs_mm_max
        fr = pd.concat([h[HAZARD], st], axis=1)
        S, _, _ = draw(nets, sc, [fr] * 400, np.array([sid] * 6), rng)
        m = S.mean(1)
        rec.append({"storm_id": sid, "name": host["name"], "year": int(sid[-4:]), "in_training": sid in train,
                    "landfall_vmax_kt": float(s.mainland_landfall_vmax_kt), "leonida_wind_kt": float(h.wind_peak_kt.mean()),
                    "rain_mm": float(host.rain_obs_mm_max), "track_end_minus_landfall_h": float((f.valid_time.max() - s.us_mainland_landfall) / pd.Timedelta(hours=1)), "state_median": float(np.median(m)),
                    "state_lo": float(np.quantile(m, .1)), "state_hi": float(np.quantile(m, .9)),
                    "p_all_severe": float(((S >= SEVERE).sum(1) == 6).mean()),
                    "worst_region": NAMES[int(np.median(S, 0).argmax())], "best_region": NAMES[int(np.median(S, 0).argmin())],
                    "host_fips": host.fips, "host_observed": float(host.y)})
    d = pd.DataFrame(rec).sort_values("state_median", ascending=False)
    d.to_csv(HERE / "storm_league.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.round(2).to_string(index=False))
    print("worst region counts", d.worst_region.value_counts().to_dict(), "best", d.best_region.value_counts().to_dict())
    print("spearman(state_median, host_observed)", d[["state_median", "host_observed"]].corr("spearman").iloc[0, 1].round(2),
          "holdout only", d[~d.in_training][["state_median", "host_observed"]].corr("spearman").iloc[0, 1].round(2))


if __name__ == "__main__":
    main()
