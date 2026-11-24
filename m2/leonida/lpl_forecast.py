"""'Leonida Power & Light' outage forecast: the Milestone 2 fragility ensemble and forecast-error generator, run on
Hurricane Ian's advisories for Leonida at its true in-game scale (10.9 x 16 km, dropped on Ian's mainland landfall).
Hazard is computed at each region's true-scale location; static features are borrowed from the real county the
region is modelled on; rainfall is the WPC forecast for Lee County, where the box sits.
Run from the repo root: python m2/leonida/lpl_forecast.py   (writes m2/leonida/lpl_forecast.{json,npz})"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import inputs_pipeline as ip                                  # noqa: E402
from m2.data import pairs, split, HAZARD, STATIC, INP, OUT, SEVERE, LEADS   # noqa: E402
from m2.run import train_ensemble, draw                       # noqa: E402
from m2.simulate import hazard_for_advisory, _perturb         # noqa: E402

HERE = Path(__file__).parent
SID, HOST, N_SCEN, K = "AL092022", "12071", 200, 4
REAL = {"Vice City": "12086", "Leonida Keys": "12087", "Grassrivers": "12021",
        "Ambrosia": "12051", "Port Gellhorn": "12005", "Mount Kalaga": "12077"}
LEO = {"Vice City": (4.0, -3.0), "Leonida Keys": (0.5, -7.5), "Grassrivers": (-3.0, -4.5),
       "Ambrosia": (0.0, 1.0), "Port Gellhorn": (-4.5, 2.5), "Mount Kalaga": (0.0, 7.0)}
NAMES = list(REAL)


def main():
    rng = np.random.default_rng(0)
    train, _ = split()
    P = pairs()
    nets, sc = train_ensemble(P, train)
    trk = pd.read_csv(OUT / "error_model_track.csv")
    rain = pd.read_csv(OUT / "error_model_rain.csv").set_index("lead_bucket_h")
    tracks = pd.read_parquet(INP / "nhc_ofcl_tracks.parquet")
    tracks = tracks[tracks.storm_id == SID]
    L = pd.read_parquet(INP / "forecast_leads.parquet")
    L = L[(L.storm_id == SID) & (L.fips == HOST)].set_index("lead_bucket_h")
    lf = pd.read_parquet(INP / "storm_landfalls.parquet").set_index("storm_id").loc[SID]
    anchor = ip._to_xy(pd.Series([lf.mainland_landfall_lon]), pd.Series([lf.mainland_landfall_lat]))[0]

    C = anchor[None] + np.array([LEO[n] for n in NAMES]) * 1000
    cent = pd.DataFrame(C, index=NAMES, columns=["cx", "cy"])
    off = np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]) * 1000.0      # five sample points per region
    pts = pd.DataFrame({"fips": np.repeat(NAMES, len(off)), "x": (C[:, None, 0] + off[None, :, 0]).ravel(),
                        "y": (C[:, None, 1] + off[None, :, 1]).ravel()})
    latest = P.assign(yr=P.storm_id.str[-4:].astype(int)).sort_values("yr").drop_duplicates("fips", keep="last").set_index("fips")
    st = latest.loc[[REAL[n] for n in NAMES], STATIC].reset_index(drop=True)      # most recent vintage of each county
    storms = np.array([SID] * len(NAMES))

    Z = rng.standard_normal((N_SCEN, 4))
    res, arrays = {}, {}
    for lead in LEADS:
        syn, qpf = L.synoptic_time[lead], float(L.qpf72_max_mm[lead])
        f = tracks[tracks.synoptic_time == syn]

        def frame(z):
            h = hazard_for_advisory(f, np.array(NAMES), pts, cent, z, trk).set_index("fips").loc[NAMES].reset_index()
            zr = 0.0 if z is None else z[3]
            h["rain_mm"] = max((qpf + 5) * np.exp(rain.bias[lead] + rain.sd[lead] * zr) - 5, 0)
            return pd.concat([h[HAZARD], st], axis=1)

        frames = [frame(z) for z in Z]
        S, _, _ = draw(nets, sc, [fr for fr in frames for _ in range(K)], storms, rng)        # (N_SCEN*K, 6)
        S0, _, _ = draw(nets, sc, [frame(None)] * 200, storms, rng)                           # no track simulation
        wind = np.array([fr.wind_peak_kt.to_numpy() for fr in frames])
        k = (S >= SEVERE).sum(1)
        cc = np.corrcoef(S.T)
        res[lead] = {
            "advisory": str(pd.Timestamp(syn)), "qpf_mm": qpf,
            "regions": {n: {"median": float(np.median(S[:, i])), "lo": float(np.quantile(S[:, i], .1)),
                            "hi": float(np.quantile(S[:, i], .9)), "mean": float(S[:, i].mean()),
                            "p_severe": float((S[:, i] >= SEVERE).mean()), "p_half": float((S[:, i] >= .5).mean()),
                            "p_wind64": float((wind[:, i] >= 64).mean()), "median_wind_kt": float(np.median(wind[:, i])),
                            "nosim_median": float(np.median(S0[:, i])), "nosim_lo": float(np.quantile(S0[:, i], .1)),
                            "nosim_hi": float(np.quantile(S0[:, i], .9))}
                        for i, n in enumerate(NAMES)},
            "state_mean": {"median": float(np.median(S.mean(1))), "lo": float(np.quantile(S.mean(1), .1)),
                           "hi": float(np.quantile(S.mean(1), .9))},
            "n_severe_dist": (np.bincount(k, minlength=7) / len(k)).round(4).tolist(),
            "p_none_severe": float((k == 0).mean()), "p_all_severe": float((k == 6).mean()),
            "mean_offdiag_corr": float(cc[np.triu_indices(6, 1)].mean()),
        }
        arrays[f"S{lead}"], arrays[f"wind{lead}"] = S.astype(np.float32), wind.astype(np.float32)
        r = res[lead]
        print(lead, r["advisory"], "state", {a: round(b, 2) for a, b in r["state_mean"].items()},
              "none/all severe", round(r["p_none_severe"], 2), round(r["p_all_severe"], 2), "corr", round(r["mean_offdiag_corr"], 2))
        for n in NAMES:
            print(f"   {n:14s}", {a: round(b, 2) for a, b in r["regions"][n].items()})

    # real counterparts and the host county from the Milestone 2 holdout run, for comparison
    rows = pd.read_parquet(OUT / "rows.parquet")
    Sm = np.load(OUT / "samples.npz")["sim"]
    real = {}
    for lead in LEADS:
        idx = [np.flatnonzero((rows.storm_id == SID) & (rows.fips == fp) & (rows.lead_bucket_h == lead)) for fp in [*REAL.values(), HOST]]
        ok = [len(i) == 1 for i in idx]
        A = np.column_stack([Sm[:, i[0]] for i, o in zip(idx, ok) if o])
        names = [n for n, o in zip([*NAMES, "Lee (host)"], ok) if o]
        six = A[:, :sum(ok[:6])]
        cc = np.corrcoef(six.T)
        real[lead] = {"regions": {n: {"median": float(np.median(A[:, j])), "lo": float(np.quantile(A[:, j], .1)),
                                      "hi": float(np.quantile(A[:, j], .9)), "observed": float(rows.y[idx[[*NAMES, 'Lee (host)'].index(n)][0]])}
                                  for j, n in enumerate(names)},
                      "p_all_severe": float(((six >= SEVERE).sum(1) == six.shape[1]).mean()),
                      "p_none_severe": float(((six >= SEVERE).sum(1) == 0).mean()),
                      "mean_offdiag_corr": float(cc[np.triu_indices(len(cc), 1)].mean())}
        print("real", lead, {n: (round(v["median"], 2), round(v["observed"], 2)) for n, v in real[lead]["regions"].items()},
              "all/none", round(real[lead]["p_all_severe"], 2), round(real[lead]["p_none_severe"], 2), "corr", round(real[lead]["mean_offdiag_corr"], 2))

    # tracks for the cone figure: forecast and 60 simulated tracks of the 48 h advisory
    f = tracks[tracks.synoptic_time == L.synoptic_time[48]]
    f = f[f.vmax_kt.notna()].sort_values("tau")
    xy = ip._to_xy(f.lon, f.lat)
    sims = np.array([_perturb(f, xy, z, trk)[0] for z in Z[:60]])
    sig = np.interp(f.tau.to_numpy(float), trk.tau, trk.sigma_km)
    florida = pd.read_parquet(INP / "county_points_10km.parquet")
    florida = florida[florida.fips.str[:2].isin(["12", "13", "01"])]
    np.savez(HERE / "lpl_forecast.npz", **arrays, names=np.array(NAMES), track=xy, tau=f.tau.to_numpy(float), sigma_km=sig,
             sims=sims, anchor=anchor, centers=C, land=florida[["x", "y"]].to_numpy())
    json.dump({"leonida": res, "real": real, "n_draws": N_SCEN * K}, open(HERE / "lpl_forecast.json", "w"), indent=1)


if __name__ == "__main__":
    main()
