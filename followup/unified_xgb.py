"""Single-stage ("unified") outage models with boosted trees: satellite reading straight to outage, no path forecast.

The two-stage pipeline first forecasts where the storm will go (step 3: seven weather models' tracks corrected with the
satellite readings, then 200 simulated paths) and gives the outage model five track measures per county. The unified
models skip that step. The outage model sees only what the satellite network reads NOW, at the forecast time, plus the
same weather, county and land inputs as before, and has to learn by itself where the storm is going:
    readings      where the county lies relative to the storm now (distance; km ahead of / to the right of its motion over
                  the last 12 h), the storm's speed over the last 12 h, peak wind, pressure, and how far 39 / 58 / 74 mph
                  winds reach now in the county's direction
    embedding     the same relative position, plus 8 principal components of the satellite network's 256 hidden units
                  (no decoded reading): the "picture itself" in compressed form
    both          readings + embedding
    straight line (reference) the storm's motion over the last 12 h extended in a straight line at constant strength,
                  turned into the five track measures: a path with no forecasting model at all
All are scored leave-one-storm-out exactly like the headline and paired with it. The satellite features come from the
network trained on 2000-2015 only (followup/sat_features.py), which never saw any of the 46 storms.

    .venv/bin/python followup/unified_xgb.py -> followup/results/unified_xgb.csv, pred_unified_xgb.parquet
"""
import sys
import time

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.decomposition import PCA

import fu as C

sys.path.insert(0, str(C.ROOT))
import outage_pipeline as op  # noqa: E402
import build as B  # noqa: E402  (homemade/build.py: geometry())

KM, NM = 111.19, 1.852
d, tracks, Z = C.final()
sf = pd.read_parquet(C.HERE / "data/sat_features.parquet").set_index("storm_id")
mt = pd.read_parquet(C.ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy"])
d = d.merge(mt, on=["storm_id", "fips"], how="left", validate="one_to_one")
TO_LL = Transformer.from_crs(op.CRS_M, 4326, always_xy=True)
TO_M = Transformer.from_crs(4326, op.CRS_M, always_xy=True)
d["clon"], d["clat"] = TO_LL.transform(d.cx.to_numpy(), d.cy.to_numpy())
H = sf[[c for c in sf if c[0] == "h" and c[1:].isdigit()]]
pcs = pd.DataFrame(PCA(8, random_state=0).fit_transform((H - H.mean()) / (H.std() + 1e-9)), index=sf.index, columns=[f"u_pc{i}" for i in range(8)])

geo_line = np.full((len(d), 5), np.nan)
new = {}
for sid, g in d.groupby("storm_id", sort=False):
    s = sf.loc[sid]
    lat0, lon0 = s.r_lat, s.r_lon
    # motion over the last 12 h (6 h if that is all there is; none -> due north at 0 km/h)
    if np.isfinite(s.r_lat_m12):
        la, lo, hrs = s.r_lat_m12, s.r_lon_m12, 12.0
    elif np.isfinite(s.r_lat_m6):
        la, lo, hrs = s.r_lat_m6, s.r_lon_m6, 6.0
    else:
        la, lo, hrs = lat0, lon0, 12.0
    dn, de = (lat0 - la) * KM, (lon0 - lo) * KM * np.cos(np.radians(lat0))
    dist = np.hypot(dn, de)
    hn, he = (dn / dist, de / dist) if dist > 1 else (1.0, 0.0)
    y = (g.clat.to_numpy() - lat0) * KM
    x = (g.clon.to_numpy() - lon0) * KM * np.cos(np.radians(lat0))
    quad = np.where(y >= 0, np.where(x >= 0, "ne", "nw"), np.where(x >= 0, "se", "sw"))
    r = {k: np.array([s[f"n15_r{k}_{q}"] for q in quad]) * NM for k in (34, 50, 64)}
    new[sid] = pd.DataFrame({
        "u_dist_now_km": np.hypot(x, y), "u_ahead_km": y * hn + x * he, "u_right_km": -y * he + x * hn, "u_east_km": x, "u_north_km": y,
        "u_speed_kmh": dist / hrs, "u_vmax_now": s.r_vmax, "u_mslp_now": s.r_mslp, "u_dvmax_12h": s.r_vmax - (s.r_vmax_m12 if np.isfinite(s.r_vmax_m12) else s.r_vmax),
        "u_r34_km": r[34], "u_r50_km": r[50], "u_r64_km": r[64], **{c: pcs.loc[sid, c] for c in pcs}}, index=g.index)
    # straight-line path: last 12 h of readings, then the same motion for 72 h at the present strength
    pts = [(la, lo, -hrs)] if dist > 1 else []
    pts += [(lat0 + k * 6 * dn / hrs / KM, lon0 + k * 6 * de / hrs / (KM * np.cos(np.radians(lat0))), 6.0 * k) for k in range(0, 13)]
    P = np.array(pts)
    if dist <= 1:                                           # no motion known: a stationary storm (two points needed)
        P = np.array([(lat0, lon0, 0.0), (lat0 + 0.01, lon0, 6.0)])
    Tm = (pd.Timestamp(s.time) + pd.to_timedelta(P[:, 2], "h")).to_numpy().astype("datetime64[ns]")
    F = np.c_[TO_M.transform(P[:, 1], P[:, 0])]
    geo_line[g.index] = B.geometry(g[["cx", "cy"]].to_numpy(), F, np.full(len(P), float(s.r_vmax)), Tm)
d = pd.concat([d, pd.concat(new.values()).loc[d.index]], axis=1)
READ = ["u_dist_now_km", "u_ahead_km", "u_right_km", "u_speed_kmh", "u_vmax_now", "u_mslp_now", "u_dvmax_12h", "u_r34_km", "u_r50_km", "u_r64_km"]
POS = ["u_east_km", "u_north_km", "u_dist_now_km"]
PC = list(pcs.columns)
d_line = d.copy()
d_line[C.lab.G_FC] = geo_line

if "--dry" in sys.argv:
    print(d[READ + POS + PC].describe().T.round(2).to_string())
    print(pd.DataFrame(geo_line, columns=C.GEO).describe().T.round(1).to_string())
    print(d[C.GEO].describe().T.round(1).to_string())
    print("corr of straight-line distance with our forecast distance:", np.corrcoef(geo_line[:, 0], d.own_dist_km)[0, 1].round(3),
          " with true-track distance:", np.corrcoef(geo_line[:, 0], d.dist_km)[0, 1].round(3))
    sys.exit()
sc = C.lab.Scorer(d)
Hd = C.headline(d, Z, tracks)
TB = "fu_unified"
runs = {
    "Unified, readings (trees)": lambda: C.run(d, Z, {}, TB, extra=C.LAND + READ, mode="weather"),
    "Unified, embedding (trees)": lambda: C.run(d, Z, {}, TB, extra=C.LAND + POS + PC, mode="weather"),
    "Unified, readings + embedding (trees)": lambda: C.run(d, Z, {}, TB, extra=C.LAND + READ + ["u_east_km", "u_north_km"] + PC, mode="weather"),
    "Unified, readings, no land maps (trees)": lambda: C.run(d, Z, {}, TB, extra=READ, mode="weather"),
    "Straight-line path, no forecast model (reference)": lambda: C.run(d_line, Z, {}, TB + "_line", extra=["u_vmax_now", "u_mslp_now"] + C.LAND),
    "Weather + county + land, no storm input": lambda: C.run(d, Z, {}, TB, extra=C.LAND, mode="weather"),
    "Two-stage, single forecast path + land maps": lambda: C.run(d, Z, {}, C.T + "_single", extra=C.NOW + C.LAND),
}
rows, P = [], {}
for name, fn in runs.items():
    t0 = time.time()
    p = fn()
    P[name] = p
    r = C.score_row(sc, p, Hd["final"], model=name)
    vw = sc.versus(p, Hd["weather"])
    r.update(vs_weather=vw["d_removed_w"], vs_weather_lo=vw["d_removed_w_lo"], vs_weather_hi=vw["d_removed_w_hi"], hit_vs_weather=vw["d_hit_w"],
             hit_vs_weather_lo=vw["d_hit_w_lo"], hit_vs_weather_hi=vw["d_hit_w_hi"])
    rows.append(r)
    pd.DataFrame(rows).to_csv(C.HERE / "results/unified_xgb.csv", index=False)
    print(f"{name:52s} removed {r['removed_w']:.2f} hit {r['hit_w']:.1f}  vs two-stage {r['d_removed_w']:+.2f} [{r['d_removed_w_lo']:+.2f}, {r['d_removed_w_hi']:+.2f}]  "
          f"vs weather {r['vs_weather']:+.2f} [{r['vs_weather_lo']:+.2f}, {r['vs_weather_hi']:+.2f}]  ({time.time() - t0:.0f} s)", flush=True)
for k in ("final", "weather"):
    rows.append(C.score_row(sc, Hd[k], Hd["final"], model={"final": "Two-stage (StormSight, final)", "weather": "Weather and county data only"}[k]))
pd.DataFrame(rows).to_csv(C.HERE / "results/unified_xgb.csv", index=False)
pd.DataFrame({"storm_id": d.storm_id, "fips": d.fips, **P}).to_parquet(C.HERE / "results/pred_unified_xgb.parquet", index=False)
