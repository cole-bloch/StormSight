"""The home-made pipeline end to end: our own storm forecast instead of NOAA's, then the outage model.

Storm information comes ONLY from the main repository's models (satellite/forecast.py, never NOAA's official
forecast or analysis):
    the satellite network's reading of the storm now (position, peak wind, pressure, wind radii),
    our 12-hour forecast of position, peak wind and wind radii,
    the U-Net's outlines (ring sizes, map value at the county).
Everything from NHC is removed: forecast track and the 200 simulated tracks, wind probabilities, current intensity,
lead-time inputs. Kept: county characteristics, outage history, basic weather forecasts (GEFS gusts, HRRR soil).
The forecast used for a storm is the last one made at least 12 h before landfall, so it is a forecast for about the
time of landfall (the "A 12 h" setting). Landfall time only decides WHEN we forecast; it is not an input.
Our forecast exists for the 38 outage storms of 2018-2025; every model here is trained and scored on those 38.
    .venv/bin/python best_model/own.py     -> results/own.csv, results/pred_own.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as lab  # noqa: E402
from finalists import FINAL  # noqa: E402

sys.path.insert(0, str(lab.ROOT / "unet_features"))
import uf  # noqa: E402

MAIN = lab.ROOT / "data/satellite"
PRED_DIR = lab.ROOT / "data/processed/boundary/pred_v4"
FOUR = FINAL["mean of four"]
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
NM, QUADS = 1.852, ("ne", "se", "sw", "nw")
OWN = ["o_dist12", "o_dist0", "o_dist_min", "o_side", "o_speed", "o_vmax12", "o_vmax0", "o_mslp0", "o_dvmax",
       "o_m34", "o_m50", "o_m64", "o_n34", "o_n50", "o_n64"]


def xy(lat, lon, lat0, lon0):
    """km east / north of (lat0, lon0)."""
    return (lon - lon0) * 111.2 * np.cos(np.radians(lat0)), (lat - lat0) * 111.2


def quad_radius(g, prefix, kt, dx, dy):
    q = np.where(dy >= 0, np.where(dx >= 0, 0, 3), np.where(dx >= 0, 1, 2))
    r = np.stack([g[f"{prefix}r{kt}_{k}"].to_numpy(float) for k in QUADS], axis=1)
    return np.nan_to_num(r[np.arange(len(g)), q]) * NM


def own_features(d, variant):
    """One forecast per storm (the last made >= 12 h before landfall), turned into county inputs."""
    f = pd.read_parquet(MAIN / "forecast_predictions.parquet")
    c = pd.read_parquet(MAIN / "forecast_cases.parquet", columns=["storm_id", "time", "s_lat", "s_lon", "s_vmax", "s_mslp"]
                        + [f"s_r{k}_{q}" for k in (34, 50, 64) for q in QUADS])
    f = f[["storm_id", "time"] + [x for x in f if x.startswith(variant + "__")]].rename(columns=lambda x: x.replace(variant + "__", "f_"))
    f = f.merge(c, on=["storm_id", "time"], validate="one_to_one")
    mt = pd.read_parquet(lab.ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "landfall_time"]).drop_duplicates("storm_id")
    f = f.merge(mt, on="storm_id")
    f = f[f.time <= f.landfall_time - pd.Timedelta(hours=12)].sort_values("time").groupby("storm_id").tail(1)
    f["made_h_before_landfall"] = (f.landfall_time - f.time).dt.total_seconds() / 3600
    g = d[lab.KEY].merge(f, on="storm_id", how="left", validate="many_to_one")
    clat, clon = uf.county_latlon(d.fips.to_numpy())
    dx12, dy12 = xy(clat, clon, g.f_lat.to_numpy(float), g.f_lon.to_numpy(float))
    dx0, dy0 = xy(clat, clon, g.s_lat.to_numpy(float), g.s_lon.to_numpy(float))
    mx, my = xy(g.f_lat.to_numpy(float), g.f_lon.to_numpy(float), g.s_lat.to_numpy(float), g.s_lon.to_numpy(float))  # 12 h motion
    L = np.hypot(mx, my) + 1e-6
    t = np.clip((dx0 * mx + dy0 * my) / L ** 2, 0, 2)               # along the motion: now (0) to 24 h ahead (2)
    o = pd.DataFrame(index=d.index)
    o["o_dist12"], o["o_dist0"] = np.hypot(dx12, dy12), np.hypot(dx0, dy0)
    o["o_dist_min"] = np.hypot(dx0 - t * mx, dy0 - t * my)
    o["o_side"] = (mx * dy0 - my * dx0) / L * -1                    # positive: right of the motion
    o["o_speed"] = L / 12
    o["o_vmax12"], o["o_vmax0"], o["o_mslp0"] = g.f_vmax.to_numpy(float), g.s_vmax.to_numpy(float), g.s_mslp.to_numpy(float)
    o["o_dvmax"] = o.o_vmax12 - o.o_vmax0
    for k in (34, 50, 64):
        o[f"o_m{k}"] = quad_radius(g, "f_", k, dx12, dy12) - o.o_dist12
        o[f"o_n{k}"] = quad_radius(g, "s_", k, dx0, dy0) - o.o_dist0
    o.loc[g.f_lat.isna().to_numpy(), OWN] = np.nan
    return o, g.time.to_numpy(), f


def run(d, Z, tracks, table, extra=(), nhc=False):
    ps = []
    for s in FOUR:
        s = dict(s)
        if not nhc:
            s["drop"], s["no_track"] = [c for c in NHC if c in Z], True
        if extra:
            s["extra"] = list(extra)
        ps.append(lab.bag(lab.loso(d, Z, tracks, s, range(5), table)).pred.to_numpy())
    return np.mean(ps, axis=0)


def main():
    d, tracks, Z = lab.load("L12")
    V = {"full": "pictures_and_weather_models_and_U-Net", "pics": "pictures_only", "nounet": "pictures_and_weather_models"}
    feats = {}
    for k, v in V.items():
        o, made, f = own_features(d, v)
        feats[k] = o.rename(columns=lambda x: f"{x}_{k}")
        d = pd.concat([d, feats[k]], axis=1)
    keep = d[f"o_dist12_full"].notna().to_numpy()
    print(f"storms with our forecast: {d[keep].storm_id.nunique()} of {d.storm_id.nunique()}; forecast made "
          f"{f.made_h_before_landfall.median():.0f} h before landfall (median; {f.made_h_before_landfall.min():.0f} to "
          f"{f.made_h_before_landfall.max():.0f})", flush=True)
    # U-Net inputs at our own forecast time, with the county's distance taken from OUR forecast centre
    du = d.assign(issued=pd.to_datetime(made) + pd.Timedelta(hours=uf.GAP_H), rc_dist_km=d.o_dist12_full)
    u, _ = uf.build(du, PRED_DIR if PRED_DIR.exists() else None)
    maps = [c for c in uf.MAPS if c in u and u[c].notna().any()]
    U = uf.UNET + maps
    d = pd.concat([d.drop(columns=[c for c in U if c in d]), u[U]], axis=1)
    d = d[keep].reset_index(drop=True)
    tracks = {k: v for k, v in tracks.items() if k in set(d.storm_id)}
    sc = lab.Scorer(d)
    col = lambda k: [f"{c}_{k}" for c in OWN]
    T = "L12_own38"
    P = {"weather only (no storm information)": run(d, Z, tracks, T),
         "OURS: our forecast + U-Net outlines": run(d, Z, tracks, T, col("full") + U),
         "ours, forecast from pictures only + U-Net outlines": run(d, Z, tracks, T, col("pics") + U),
         "ours, forecast without the U-Net anywhere": run(d, Z, tracks, T, col("nounet")),
         "U-Net outlines only (no forecast)": run(d, Z, tracks, T, uf.STATE + ["u_dist_now_km"] + maps),
         "NOAA's hurricane forecast (recommended model)": run(d, Z, tracks, T, nhc=True)}
    base, top = P["weather only (no storm information)"], P["NOAA's hurricane forecast (recommended model)"]
    rows = []
    print(f"simple guess MAE {100 * np.average(np.abs(sc.naive - sc.y), weights=sc.w):.2f} (equal {100 * np.abs(sc.naive - sc.y).mean():.2f})")
    for k, p in P.items():
        vb, vt = sc.versus(p, base), sc.versus(p, top)
        r = dict(model=k, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w), mae_u=100 * np.abs(p - sc.y).mean(), **sc.full(p),
                 **{f"vs_weather_{a}": b for a, b in vb.items()}, **{f"vs_noaa_{a}": b for a, b in vt.items()})
        rows.append(r)
        print(f"{k:52s} MAE {r['mae_w']:.2f} (equal {r['mae_u']:.2f})  hit {r['hit_w']:.1f}  removed {r['removed_w']:.2f}  "
              f"vs weather-only {vb['d_removed_w']:+.2f} [{vb['d_removed_w_lo']:+.2f}, {vb['d_removed_w_hi']:+.2f}] hit {vb['d_hit_w']:+.1f} "
              f"better {vb['storms_better']}  vs NOAA {vt['d_removed_w']:+.2f} [{vt['d_removed_w_lo']:+.2f}, {vt['d_removed_w_hi']:+.2f}] "
              f"hit {vt['d_hit_w']:+.1f} better {vt['storms_better']}", flush=True)
    pd.DataFrame(rows).to_csv(lab.RES / "own.csv", index=False)
    pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **P}).to_parquet(lab.RES / "pred_own.parquet", index=False)


if __name__ == "__main__":
    main()
