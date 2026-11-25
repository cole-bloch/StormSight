"""Leonida experiment: run Hurricane Ian's NHC advisories through the M2 forecast-error generator over
(a) the real Florida counties that GTA VI's regions are modelled on and (b) Leonida at its true in-game scale
(about 16 km x 10.9 km), dropped on Ian's real landfall point. Run from the repo root."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
import inputs_pipeline as ip          # noqa: E402
import outage_pipeline as op          # noqa: E402
from m2.simulate import _perturb      # noqa: E402

OUT = Path(sys.argv[1])
INP = Path("data/processed/inputs")
SID, N = "AL092022", 2000
STEP_H = 0.5

# Leonida region -> real Florida county it is modelled on (fan-inferred; only Vice City = Miami is official)
REAL = {"Vice City": "12086", "Leonida Keys": "12087", "Grassrivers": "12021",
        "Ambrosia": "12051", "Port Gellhorn": "12005", "Mount Kalaga": "12077"}
# Leonida at true scale: offsets (km east, km north) inside a 10.9 x 16 km box, from fan-map relative positions
LEO = {"Vice City": (4.0, -3.0), "Leonida Keys": (0.5, -7.5), "Grassrivers": (-3.0, -4.5),
       "Ambrosia": (0.0, 1.0), "Port Gellhorn": (-4.5, 2.5), "Mount Kalaga": (0.0, 7.0)}
NAMES = list(REAL)

trk = pd.read_csv("m2/out/error_model_track.csv")
tracks = pd.read_parquet(INP / "nhc_ofcl_tracks.parquet")
tracks = tracks[tracks.storm_id == SID]
lf = pd.read_parquet(INP / "storm_landfalls.parquet").set_index("storm_id").loc[SID]
cent = pd.read_parquet(INP / "inputs_pairs.parquet", columns=["fips", "cx", "cy"]).drop_duplicates("fips").set_index("fips")

P_real = cent.loc[[REAL[n] for n in NAMES], ["cx", "cy"]].to_numpy()
anchor = ip._to_xy(pd.Series([lf.mainland_landfall_lon]), pd.Series([lf.mainland_landfall_lat]))[0]
P_leo = anchor[None] + np.array([LEO[n] for n in NAMES]) * 1000
P = np.vstack([P_real, P_leo])


def peak_wind(f, z):
    f = f[f.vmax_kt.notna()].sort_values("tau")
    xy = ip._to_xy(f.lon, f.lat)
    if z is not None:
        xy, v = _perturb(f, xy, z, trk)
        f = f.assign(vmax_kt=v)
    f = f.assign(time=f.valid_time, x=xy[:, 0], y=xy[:, 1])
    it = ip.interp_track(f[["time", "x", "y", "vmax_kt", *op.RADII]], STEP_H)
    w = ip.wind_field(P, it, ip._lat_of(it))
    return np.nanmax(w, 1)


_L = pd.read_parquet(INP / "forecast_leads.parquet")
LEAD_ADV = _L[(_L.storm_id == SID) & (_L.fips == "12071")].set_index("lead_bucket_h").synoptic_time

rng = np.random.default_rng(0)
Z = rng.standard_normal((N, 4))
res, summary = {}, {}
for lead in (72, 48, 24, 12):
    syn = LEAD_ADV[lead]            # the advisory Milestone 2 uses for this lead bucket
    f = tracks[tracks.synoptic_time == syn]
    W = np.array([peak_wind(f, z) for z in Z])                 # (N, 12)
    W0 = peak_wind(f, None)
    res[lead] = W
    s = {"advisory": str(pd.Timestamp(syn)), "actual_lead_h": float((lf.us_mainland_landfall - pd.Timestamp(syn)) / pd.Timedelta(hours=1))}
    for tag, sl in (("real", slice(0, 6)), ("leonida", slice(6, 12))):
        w = W[:, sl]
        k = (w >= 64).sum(1)
        c = np.corrcoef(w.T)
        s[tag] = {
            "deterministic_peak_kt": dict(zip(NAMES, np.round(W0[sl], 1).tolist())),
            "median_peak_kt": dict(zip(NAMES, np.round(np.median(w, 0), 1).tolist())),
            "p_ge64_by_region": dict(zip(NAMES, np.round((w >= 64).mean(0), 3).tolist())),
            "n_regions_ge64_dist": np.round(np.bincount(k, minlength=7) / N, 4).tolist(),
            "p_any": float((k > 0).mean()), "p_all": float((k == 6).mean()),
            "p_partial": float(((k > 0) & (k < 6)).mean()),
            "mean_offdiag_corr": float(c[np.triu_indices(6, 1)].mean()),
            "min_offdiag_corr": float(c[np.triu_indices(6, 1)].min()),
            "median_within_scenario_range_kt": float(np.median(w.max(1) - w.min(1))),
            "corr": np.round(c, 3).tolist(),
        }
    summary[lead] = s
    print(lead, s["advisory"], {t: (round(s[t]["p_any"], 3), round(s[t]["p_all"], 3), round(s[t]["p_partial"], 3),
                                    round(s[t]["mean_offdiag_corr"], 3), s[t]["median_within_scenario_range_kt"]) for t in ("real", "leonida")}, flush=True)

np.savez(OUT / "leonida_wind.npz", **{f"lead{k}": v for k, v in res.items()}, names=np.array(NAMES))
summary["error_sigma_km"] = dict(zip(trk.tau.astype(int).astype(str), trk.sigma_km.round(1)))
json.dump(summary, open(OUT / "leonida_summary.json", "w"), indent=1)
