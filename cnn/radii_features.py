"""Honest storm-size features: NHC's official forecast wind radii (how far 34/50/64 kt winds extend, by quadrant).

The official forecast (OFCL lines of the NHC a-deck, the same forecast as the advisory) gives, at each forecast
hour, the radius of 34, 50 and 64 kt winds in the NE/SE/SW/NW quadrants. With the forecast track this is a
forecast wind field: for each county we interpolate track, intensity and radii hourly and read off the wind
(vmax inside 15 nm; then the 64/50/34 kt radii; outside the 34 kt radius a slow decay).

    rw_peak        peak forecast wind at the county (kt)
    rw_h34/50/64   forecast hours of at least 34 / 50 / 64 kt
    rw_ratio       closest the county gets to the 34 kt radius (distance / radius; < 1 = inside)
    rw_r34_near    34 kt radius in the county's quadrant at closest approach (nm)
    rw_size0       mean 34 kt radius when the advisory was written (nm)
    rw_size_max    largest mean 34 kt radius in the forecast (nm)

    from radii_features import ofcl, wind_field_features
    .venv/bin/python cnn/radii_features.py      -> data/processed/cnn/radii_storm_county.parquet (storm-level advisory)
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

CNN = op.PROC / "cnn"
ADECK = op.RAW / "adeck"
RW = ["rw_peak", "rw_h34", "rw_h50", "rw_h64", "rw_ratio", "rw_r34_near", "rw_size0", "rw_size_max"]
RMW_NM, DECAY = 15.0, 0.6
_cache = {}


def ofcl(sid, tech="OFCL"):
    """All forecasts of one technique: rows (cycle, tau, lat, lon, vmax, r34[4], r50[4], r64[4])."""
    if (sid, tech) in _cache:
        return _cache[sid, tech]
    rec = {}
    for line in gzip.open(ADECK / f"a{sid.lower()}.dat.gz", "rt", errors="ignore"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 17 or p[4] != tech or not p[6] or not p[7]:
            continue
        try:
            key = (pd.Timestamp(p[2][:8] + " " + p[2][8:10] + ":00"), int(p[5]))
            r = rec.setdefault(key, dict(lat=float(p[6][:-1]) / 10 * (1 if p[6][-1] == "N" else -1),
                                         lon=float(p[7][:-1]) / 10 * (-1 if p[7][-1] == "W" else 1),
                                         vmax=float(p[8]) if p[8] else np.nan, r34=[0.0] * 4, r50=[0.0] * 4, r64=[0.0] * 4))
            if p[11] in ("34", "50", "64") and p[12] in ("NEQ", "AAA"):
                q = [float(x) if x else 0.0 for x in p[13:17]]
                r["r" + p[11]] = q if p[12] == "NEQ" else [q[0]] * 4
        except ValueError:
            continue
    rows = [dict(cycle=k[0], tau=k[1], **v) for k, v in sorted(rec.items())]
    _cache[sid, tech] = pd.DataFrame(rows)
    return _cache[sid, tech]


def wind_field_features(fc, clat, clon):
    """fc: one cycle's forecast rows (sorted by tau). Returns (n_county, len(RW))."""
    fc = fc.dropna(subset=["vmax"]).sort_values("tau")
    if len(fc) < 2:
        return np.full((len(clat), len(RW)), np.nan)
    tau = fc.tau.to_numpy(float)
    hrs = np.arange(tau.min(), tau.max() + 1)
    ip = lambda v: np.interp(hrs, tau, v)
    lat, lon, vmax = ip(fc.lat), ip(fc.lon), ip(fc.vmax)
    R = {k: np.stack([ip(np.array(fc[k].tolist())[:, q]) for q in range(4)], 1) for k in ("r34", "r50", "r64")}  # (h,4) nm
    dy = (clat[None] - lat[:, None]) * 60.0                                             # nm north
    dx = (clon[None] - lon[:, None]) * 60.0 * np.cos(np.radians(lat))[:, None]          # nm east
    dist = np.maximum(np.hypot(dx, dy), 0.1)
    quad = np.where(dy >= 0, np.where(dx >= 0, 0, 3), np.where(dx >= 0, 1, 2))          # NE, SE, SW, NW
    h = np.arange(len(hrs))[:, None]
    r34, r50, r64 = (R[k][h, quad] for k in ("r34", "r50", "r64"))
    v = vmax[:, None] * np.ones_like(dist)
    w = np.where(dist <= RMW_NM, v, v * np.minimum(1.0, (RMW_NM * 1.5 / dist) ** DECAY))   # fallback: no radii
    # piecewise wind profile through the radii that exist (outermost first)
    has34 = r34 > 0
    inner_r = np.where(r64 > 0, r64, np.where(r50 > 0, r50, r34))
    inner_v = np.where(r64 > 0, 64.0, np.where(r50 > 0, 50.0, 34.0))
    prof = np.where(dist >= r34, 34.0 * (np.maximum(r34, 1) / dist) ** DECAY, np.nan)
    seg = lambda d, r0, v0, r1, v1: v0 + (v1 - v0) * (d - r0) / np.maximum(r1 - r0, 1e-6)
    in5034 = (dist < r34) & (r50 > 0) & (dist >= r50)
    prof = np.where(in5034, seg(dist, r50, 50.0, r34, 34.0), prof)
    in6450 = (r64 > 0) & (dist < r50) & (dist >= r64)
    prof = np.where(in6450, seg(dist, r64, 64.0, r50, 50.0), prof)
    core = (dist < inner_r) & has34
    vcore = np.maximum(v, inner_v)
    prof = np.where(core, np.where(dist <= RMW_NM, vcore, seg(dist, RMW_NM, vcore, np.maximum(inner_r, RMW_NM + 1), inner_v)), prof)
    w = np.where(has34, prof, w)
    ratio = np.where(has34, dist / np.maximum(r34, 1), np.nan)
    j = dist.argmin(0)
    c = np.arange(len(clat))
    size = R["r34"].mean(1)
    with np.errstate(all="ignore"):
        rr = np.nanmin(ratio, 0)
    return np.c_[w.max(0), (w >= 34).sum(0), (w >= 50).sum(0), (w >= 64).sum(0), np.where(np.isnan(rr), 10, np.minimum(rr, 10)),
                 r34[j, c], np.full(len(clat), size[0]), np.full(len(clat), size.max())]


def features(sid, cycle, clat, clon):
    a = ofcl(sid)
    if a.empty:
        return np.full((len(clat), len(RW)), np.nan)
    cyc = a.cycle[a.cycle <= cycle]
    if cyc.empty:
        return np.full((len(clat), len(RW)), np.nan)
    return wind_field_features(a[a.cycle == cyc.max()], clat, clon)


def county_latlon(fips):
    cty = op.load_counties().to_crs(4326)
    pts = cty.geometry.representative_point()
    c = pd.DataFrame({"lat": pts.y.values, "lon": pts.x.values}, index=cty.fips.values)
    return c.loc[fips].lat.to_numpy(), c.loc[fips].lon.to_numpy()


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    issued = pd.read_parquet(CNN / "forecast_storm_county.parquet").groupby("storm_id").fc_advisory_issued.first()
    parts = []
    for sid, g in d.groupby("storm_id"):
        out = pd.DataFrame({"storm_id": sid, "fips": g.fips.values})
        t = issued.get(sid)
        if t is not None and not pd.isna(t):
            clat, clon = county_latlon(g.fips.values)
            out[RW] = features(sid, (pd.Timestamp(t) - pd.Timedelta(hours=3)).floor("6h"), clat, clon)
        parts.append(out)
    r = pd.concat(parts, ignore_index=True)
    r.to_parquet(CNN / "radii_storm_county.parquet", index=False)
    print(r[RW].describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
