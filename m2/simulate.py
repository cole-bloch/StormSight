"""Forecast-error generator: turns one NHC advisory into S coherent hazard scenarios.

Error model (fit by maximum likelihood on TRAINING storms only; test-storm errors never enter):
  track:     e(tau) = sigma(tau) * (z1 * along + z2 * cross),  z ~ N(0, I_2)
             The stored errors are distances d = |e|. If e is isotropic Gaussian, d ~ Rayleigh(sigma) and
             the MLE is sigma^2(tau) = mean(d^2) / 2.
  intensity: forecast - truth = b(tau) + s(tau) * z3,  Gaussian MLE (mean, sd) per tau.
  rain:      log((obs + 5) / (qpf + 5)) = b_L + s_L * z4,  Gaussian MLE per lead bucket.
One z = (z1..z4) is drawn per scenario and shared by every advisory and county of the storm, so a
scenario is a single coherent "the storm went 60 km right of forecast and was 10 kt weaker" world.

Output (cached parquet): one row per (storm, fips, lead_bucket_h, scenario) with the hazard features of
m2/data.HAZARD plus arrival_time (first Holland >= 34 kt at the centroid, else closest approach).
scenario = -1 is the unperturbed forecast (used for the "no simulation" ablation).
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import inputs_pipeline as ip          # noqa: E402
import outage_pipeline as op          # noqa: E402
from m2.data import INP, OUT, split   # noqa: E402

STEP_H = 0.5


def fit_error_model(train_storms):
    e = pd.read_parquet(INP / "nhc_forecast_errors.parquet")
    e = e[e.storm_id.isin(train_storms)]
    g = e.groupby("tau")
    trk = pd.DataFrame({"sigma_km": np.sqrt(g.track_err_km.apply(lambda d: np.mean(d ** 2)) / 2),
                        "int_bias_kt": g.int_err_kt.mean(), "int_sd_kt": g.int_err_kt.std(), "n": g.size()})
    L = pd.read_parquet(INP / "forecast_leads.parquet")
    p = pd.read_parquet(INP / "inputs_pairs.parquet", columns=["storm_id", "fips", "rain_obs_mm_max"])
    L = L[L.storm_id.isin(train_storms)].merge(p, on=["storm_id", "fips"])
    L = L[L.qpf72_max_mm.notna() & L.rain_obs_mm_max.notna()]
    r = np.log((L.rain_obs_mm_max + 5) / (L.qpf72_max_mm + 5))
    rain = pd.DataFrame({"bias": r.groupby(L.lead_bucket_h).mean(), "sd": r.groupby(L.lead_bucket_h).std()})
    trk = trk[trk.n >= 50]                  # drop off-cycle taus (4, 5, 6, 7 h) with a handful of errors
    return trk.reset_index(), rain


def _perturb(f, xy, z, trk):
    """Shift forecast positions along/cross the forecast motion and adjust intensity."""
    tau = f.tau.to_numpy(float)
    sig = np.interp(tau, trk.tau, trk.sigma_km) * 1000
    b = np.interp(tau, trk.tau, trk.int_bias_kt)
    s = np.interp(tau, trk.tau, trk.int_sd_kt)
    if len(xy) > 1:
        hx, hy = np.gradient(xy[:, 0]), np.gradient(xy[:, 1])
    else:
        hx, hy = np.array([1.0]), np.array([0.0])
    n = np.maximum(np.hypot(hx, hy), 1e-6)
    ax, ay = hx / n, hy / n                  # along-track unit vector
    cx, cy = ay, -ax                         # right of motion
    xy2 = xy + np.c_[sig * (z[0] * ax + z[1] * cx), sig * (z[0] * ay + z[1] * cy)]
    v2 = np.clip(f.vmax_kt.to_numpy(float) - (b + s * z[2]), 15, 185)
    return xy2, v2


def hazard_for_advisory(f, fips, pts, cent, z, trk):
    """Hazard features for the counties `fips` under one (possibly perturbed) advisory track f."""
    f = f[f.vmax_kt.notna()].sort_values("tau")
    xy = ip._to_xy(f.lon, f.lat)
    if z is not None:
        xy, v = _perturb(f, xy, z, trk)
        f = f.assign(vmax_kt=v)
    f = f.assign(time=f.valid_time, x=xy[:, 0], y=xy[:, 1])
    it = ip.interp_track(f[["time", "x", "y", "vmax_kt", *op.RADII]], STEP_H)
    lat = ip._lat_of(it)
    ws = ip.wind_summary(pts[pts.fips.isin(fips)], it, lat, STEP_H)
    C = cent.loc[fips, ["cx", "cy"]].to_numpy()
    keep = (f.vmax_kt >= 34).to_numpy().copy()
    if not keep.any():
        keep[:] = True
    d, _, _, _, tnear = op._nearest_on_track(C, xy, f[["vmax_kt"]].to_numpy(float), f.time.to_numpy(), keep)
    w = ip.wind_field(C, it, lat)
    hit = (w >= 34).any(1)
    t34 = np.where(hit, it.time.to_numpy()[(w >= 34).argmax(1)], np.datetime64("NaT", "ns"))
    out = pd.DataFrame({"fips": fips, "dist_km": d / 1000,
                        "arrival_time": pd.to_datetime(np.where(hit, t34, tnear))})
    return out.merge(ws.drop(columns="gust_peak_kt"), on="fips", how="left")


def simulate(test_storms, n_scen=50, seed=0):
    train, _ = split()
    trk, rain = fit_error_model(train)
    trk.to_csv(OUT / "error_model_track.csv", index=False)
    rain.to_csv(OUT / "error_model_rain.csv")
    tracks = pd.read_parquet(INP / "nhc_ofcl_tracks.parquet")
    L = pd.read_parquet(INP / "forecast_leads.parquet")
    L = L[L.storm_id.isin(test_storms)]
    pts = pd.read_parquet(INP / "county_points_10km.parquet")
    cent = pd.read_parquet(INP / "inputs_pairs.parquet", columns=["fips", "cx", "cy"]).drop_duplicates("fips").set_index("fips")
    rng = np.random.default_rng(seed)
    out = []
    for sid, Ls in L.groupby("storm_id"):
        t0 = time.time()
        Z = rng.standard_normal((n_scen, 4))
        tr_s = tracks[tracks.storm_id == sid]
        for syn, La in Ls.groupby("synoptic_time"):
            f = tr_s[tr_s.synoptic_time == syn]
            fips = La.fips.unique()
            meta = La[["fips", "lead_bucket_h", "qpf72_max_mm"]]
            for s in range(-1, n_scen):
                z = None if s < 0 else Z[s]
                h = hazard_for_advisory(f, fips, pts, cent, z, trk).merge(meta, on="fips")
                lb = h.lead_bucket_h.to_numpy()
                rb, rs = rain.bias.reindex(lb).to_numpy(), rain.sd.reindex(lb).to_numpy()
                zr = 0.0 if z is None else z[3]
                h["rain_mm"] = np.clip((h.qpf72_max_mm + 5) * np.exp(rb + rs * zr) - 5, 0, None)
                out.append(h.drop(columns="qpf72_max_mm").assign(storm_id=sid, scenario=s, synoptic_time=syn))
        print(f"{sid}: {Ls.synoptic_time.nunique()} advisories, {time.time() - t0:.0f}s", flush=True)
    sim = pd.concat(out, ignore_index=True)
    sim.to_parquet(OUT / "scenarios.parquet", index=False)
    return sim


if __name__ == "__main__":
    _, test = split()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    simulate(sorted(test), n_scen=n)
