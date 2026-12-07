"""12-hour forecast: where the storm will be, how strong, and how far its winds will reach, 12 hours from now.

Inputs, all available at forecast time t:
    S   our own reading of the storm from satellite pictures (the satellite network in tracking mode): position, peak
        wind, pressure, twelve wind radii, and how position and wind changed over our own last 12 hours of readings
    G   global weather models (GFS, GFS ensemble mean, Canadian, UK, UK ensemble mean, ECMWF, US Navy)
    H   hurricane weather models (HWRF, HMON, COAMPS-TC, HAFS-A, HAFS-B)
    U   the U-Net's 34 / 50 / 64 kt wind areas at t, measured around our own centre (unet_features.py). They exist
        only for the 38 test storms the U-Net was run on, so the U variant is scored against the same forecast
        without U on those storms' cases alone.
For each weather model: where it puts the storm at t and at t + 12 h, how strong at both times, and (GFS and the
hurricane models) its wind radii at t + 12 h. A model run started at c is not finished until about c + 5 h, so only
runs started at least LAG_H hours before t are used.

Never read as an input: NOAA's hurricane forecast (OFCL) or anything derived from it, and NOAA's analysis of the
present (CARQ). The weather models' raw output comes from the same public guidance files (a-deck), so the file is
parsed one technique at a time. NOAA's official 12-hour forecast issued for time t is read only as the benchmark.

Method: a first guess of the position at t + 12 h (mean of the weather models; without them, our position moved on
as over the last 12 h), then gradient-boosted trees predict what is left of the position, the peak wind and the
radii. The trees are fitted on the 2018-2025 storms in 10 folds by storm: a storm is never forecast by trees that
saw it, and the satellite network itself never saw any of these storms.

    .venv/bin/python satellite/forecast.py   -> data/satellite/forecast_predictions.parquet, forecast_scores.csv
"""
import gzip

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from joblib import Parallel, delayed

from common import DATA, QUADS, RADII, WINDS, samples

LEAD, LAG_H, MAX_AGE_H = 12, 6, 18
GLOBAL = ("AVNO", "AEMN", "CMC", "EGRR", "UEMN", "EMX", "NVGM")
HURR = ("HWRF", "HMON", "CTCX", "HAFA", "HAFB")
WITH_RADII = ("AVNO",) + HURR
ADECK = DATA / "adeck"
KM_DEG = 111.19
FOLDS = 10
XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=3, n_jobs=1)
VARIANTS = {"pictures only": "S", "weather models only": "GH", "pictures + weather models": "SGH", "pictures + weather models + U-Net": "SGHU"}


def adeck(sid):
    """Path of one storm's guidance file, downloaded once from NOAA's public archive; None if there is none."""
    f = ADECK / f"a{sid.lower()}.dat.gz"
    if f.exists():
        return f if f.stat().st_size else None
    ADECK.mkdir(parents=True, exist_ok=True)
    for url in (f"https://ftp.nhc.noaa.gov/atcf/archive/{sid[4:]}/a{sid.lower()}.dat.gz", f"https://ftp.nhc.noaa.gov/atcf/aid_public/a{sid.lower()}.dat.gz"):
        r = requests.get(url, timeout=120)
        if r.ok:
            f.write_bytes(r.content)
            return f
    f.write_bytes(b"")
    return None


def technique(sid, tech):
    """Every forecast of one technique for one storm: rows (cycle, tau, lat, lon, vmax, r34[4], r50[4], r64[4])."""
    f, rec = adeck(sid), {}
    if f is None:
        return pd.DataFrame()
    for line in gzip.open(f, "rt", errors="ignore"):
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
    return pd.DataFrame([dict(cycle=k[0], tau=k[1], **v) for k, v in sorted(rec.items())])


def at(g, tau):
    """One model run (rows sorted by tau) read at `tau` hours by linear interpolation; None if not covered."""
    if g.empty or not (g.tau.min() <= tau <= g.tau.max()):
        return None
    lo, hi = g[g.tau <= tau].iloc[-1], g[g.tau >= tau].iloc[0]
    if hi.tau - lo.tau > 12:
        return None
    w = 0.0 if hi.tau == lo.tau else (tau - lo.tau) / (hi.tau - lo.tau)
    out = {"lat": lo.lat + w * (hi.lat - lo.lat), "lon": lo.lon + w * (hi.lon - lo.lon), "vmax": lo.vmax + w * (hi.vmax - lo.vmax)}
    for kt in WINDS:
        a, b = np.array(lo[f"r{kt}"], float), np.array(hi[f"r{kt}"], float)
        out.update({f"r{kt}_{q}": v for q, v in zip(QUADS, a + w * (b - a))})
    return out


def model_view(fc, t):
    """Newest run of one model started at least LAG_H before t: (state at t, state at t + LEAD) or None."""
    if fc.empty:
        return None
    for c in sorted(fc.cycle[(fc.cycle <= t - pd.Timedelta(hours=LAG_H)) & (fc.cycle >= t - pd.Timedelta(hours=MAX_AGE_H))].unique())[::-1]:
        g = fc[fc.cycle == c].sort_values("tau")
        age = (t - c) / pd.Timedelta(hours=1)
        a, b = at(g, age), at(g, age + LEAD)
        if a and b:
            return a, b
    return None


def storm_cases(sid, truth, ours):
    """One row per forecast time of one storm: our reading at t, the weather models, the truth and NOAA's forecast at t + LEAD."""
    fcs = {m: technique(sid, m) for m in GLOBAL + HURR}
    noaa = technique(sid, "OFCL")                                    # benchmark only
    truth, ours = truth.set_index("time"), ours.set_index("time")
    rows = []
    for t in ours.index:
        if t + pd.Timedelta(hours=LEAD) not in truth.index or t not in truth.index:
            continue
        y, o = truth.loc[t + pd.Timedelta(hours=LEAD)], ours.loc[t]
        r = {"storm_id": sid, "time": t, "doy": t.dayofyear, "s_lat": o.lat, "s_lon": o.lon, "s_vmax": o.vmax_kt, "s_mslp": o.mslp_mb,
             **{f"s_{c}": o[c] for c in RADII}, "y_lat": y.lat, "y_lon": y.lon, "y_vmax": y.vmax_kt, **{f"y_{c}": y[c] for c in RADII},
             "now_lat": truth.lat[t], "now_lon": truth.lon[t], "now_vmax": truth.vmax_kt[t], **{f"now_{c}": truth[c][t] for c in RADII}}
        for back in (6, 12):                                         # our own earlier readings: motion and strengthening
            tb = t - pd.Timedelta(hours=back)
            if tb in ours.index:
                r[f"s_dn{back}"] = (o.lat - ours.lat[tb]) * KM_DEG
                r[f"s_de{back}"] = (o.lon - ours.lon[tb]) * KM_DEG * np.cos(np.radians(o.lat))
                r[f"s_dv{back}"] = o.vmax_kt - ours.vmax_kt[tb]
        for m in GLOBAL + HURR:
            v = model_view(fcs[m], t)
            if v is None:
                continue
            a, b = v
            r[f"{m}_lat0"], r[f"{m}_lon0"], r[f"{m}_lat1"], r[f"{m}_lon1"] = a["lat"], a["lon"], b["lat"], b["lon"]
            r[f"{m}_dn"] = (b["lat"] - a["lat"]) * KM_DEG
            r[f"{m}_de"] = (b["lon"] - a["lon"]) * KM_DEG * np.cos(np.radians(a["lat"]))
            r[f"{m}_v0"], r[f"{m}_v1"] = a["vmax"], b["vmax"]
            if m in WITH_RADII:
                r.update({f"{m}_{c}": b[c] for c in RADII})
        if not noaa.empty:
            g = noaa[(noaa.cycle == t) & (noaa.tau == LEAD)]
            if len(g):
                g = g.iloc[0]
                r.update(noaa_lat=g.lat, noaa_lon=g.lon, noaa_vmax=g.vmax, **{f"noaa_r{kt}_{q}": g[f"r{kt}"][i] for kt in WINDS for i, q in enumerate(QUADS)})
        rows.append(r)
    return rows


def cases():
    f = DATA / "forecast_cases.parquet"
    if f.exists():
        return pd.read_parquet(f)
    s = samples()
    ours = pd.read_parquet(DATA / "test_predictions.parquet")
    for sid in ours.storm_id.unique():                               # downloads first, one at a time
        adeck(sid)
    rows = Parallel(n_jobs=8)(delayed(storm_cases)(sid, s[s.storm_id == sid], g) for sid, g in ours.groupby("storm_id"))
    d = pd.DataFrame([r for part in rows for r in part])
    d.to_parquet(f, index=False)
    return d


def shift(lat, lon, dn, de):
    return lat + dn / KM_DEG, lon + de / (KM_DEG * np.cos(np.radians(lat)))


def km(d, la, lo):
    return np.hypot((d.y_lat - la) * KM_DEG, (d.y_lon - lo) * KM_DEG * np.cos(np.radians(d.y_lat)))


def features(d, S):
    """First-guess position at t + LEAD and the input columns for the groups in S."""
    ms = [m for g, grp in (("G", GLOBAL), ("H", HURR)) if g in S for m in grp if f"{m}_lat1" in d]
    mean = lambda sfx: d[[f"{m}_{sfx}" for m in ms]].mean(axis=1) if ms else pd.Series(np.nan, d.index)
    g_lat, g_lon = mean("lat1"), mean("lon1")
    cols = ["doy"] + [c for c in d.columns if c.split("_")[0] in ms]
    if "S" in S:
        dn = d.s_dn12.fillna(2 * d.s_dn6).fillna(0.0) * LEAD / 12
        de = d.s_de12.fillna(2 * d.s_de6).fillna(0.0) * LEAD / 12
        m_lat, m_lon = shift(d.s_lat, d.s_lon, dn, de)
        g_lat, g_lon = g_lat.fillna(m_lat), g_lon.fillna(m_lon)
        cols += [c for c in d.columns if c.startswith("s_")]
    if "U" in S:
        cols += [c for c in d.columns if c.startswith("u_")]
    else:                                                            # weather models only and none ran: nothing to go on
        g_lat, g_lon = g_lat.fillna(g_lat.mean()), g_lon.fillna(g_lon.mean())
    return g_lat, g_lon, cols


def fit_fold(d, feats, targets, fold, k):
    tr, te = fold != k, fold == k
    out = {}
    for y in targets:
        ok = tr & d[y].notna().to_numpy()
        out[y] = xgb.XGBRegressor(**XGB, random_state=0).fit(d.loc[ok, feats], d.loc[ok, y]).predict(d.loc[te, feats])
    return pd.DataFrame(out, index=d.index[te])


def forecast(d, S, fold):
    d = d.copy()
    d["g_lat"], d["g_lon"], feats = features(d, S)
    d["t_dn"] = (d.y_lat - d.g_lat) * KM_DEG
    d["t_de"] = (d.y_lon - d.g_lon) * KM_DEG * np.cos(np.radians(d.g_lat))
    feats = feats + ["g_lat", "g_lon"]
    targets = ["t_dn", "t_de", "y_vmax"] + [f"y_{c}" for c in RADII]
    p = pd.concat(Parallel(n_jobs=8)(delayed(fit_fold)(d, feats, targets, fold, k) for k in range(FOLDS))).loc[d.index]
    out = pd.DataFrame(index=d.index)
    out["lat"], out["lon"] = shift(d.g_lat, d.g_lon, p.t_dn, p.t_de)
    out["vmax"] = p.y_vmax
    for c in RADII:
        out[c] = p[f"y_{c}"].clip(lower=0)
    return out


def errors(d, f):
    """Per-case errors of a forecast table with lat, lon, vmax and the twelve radii."""
    e = pd.DataFrame({"storm_id": d.storm_id, "position_km": km(d, f.lat, f.lon), "wind_kt": (f.vmax - d.y_vmax).abs()})
    for kt in WINDS:
        cols = [f"r{kt}_{q}" for q in QUADS]
        e[f"r{kt}_nm"] = np.abs(f[cols].to_numpy(float) - d[[f"y_{c}" for c in cols]].to_numpy(float)).mean(1)
    return e


def main():
    d = cases()
    uf = DATA / "unet_features.parquet"
    if uf.exists():
        d = d.merge(pd.read_parquet(uf), on=["storm_id", "time"], how="left")
    else:
        VARIANTS.pop("pictures + weather models + U-Net")
    storms = d.storm_id.unique()
    fold = pd.Series(np.random.default_rng(0).permutation(len(storms)) % FOLDS, storms)[d.storm_id].to_numpy()
    fcst = {name: forecast(d, S, fold) for name, S in VARIANTS.items()}
    pd.concat([d[["storm_id", "time"]]] + [f.add_prefix(name.replace(" ", "_").replace("+", "and") + "__") for name, f in fcst.items()], axis=1).to_parquet(
        DATA / "forecast_predictions.parquet", index=False)
    fcst["no change (true present state)"] = d[["now_lat", "now_lon", "now_vmax"] + [f"now_{c}" for c in RADII]].set_axis(["lat", "lon", "vmax"] + RADII, axis=1)
    if "AVNO_lat1" in d:
        fcst["GFS alone"] = d[["AVNO_lat1", "AVNO_lon1", "AVNO_v1"] + [f"AVNO_{c}" for c in RADII]].set_axis(["lat", "lon", "vmax"] + RADII, axis=1)
    noaa = d[["noaa_lat", "noaa_lon", "noaa_vmax"] + [f"noaa_{c}" for c in RADII]].set_axis(["lat", "lon", "vmax"] + RADII, axis=1)
    has = noaa.lat.notna().to_numpy()
    e_noaa = errors(d, noaa)
    rng, rows = np.random.default_rng(0), []
    measures = ["position_km", "wind_kt", "r34_nm", "r50_nm", "r64_nm"]
    for name, f in {**fcst, "NOAA official forecast": noaa}.items():
        e = errors(d, f)
        ok = has & f.lat.notna().to_numpy()
        row = {"forecast": name, "cases": int(ok.sum()), "storms": d.storm_id[ok].nunique(), "position_median_km": e.position_km[ok].median()}
        for m in measures:
            a, b = e[ok].groupby("storm_id")[m].mean(), e_noaa[ok].groupby("storm_id")[m].mean()
            diff = (a - b).dropna().to_numpy()
            boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(3000)]
            row[m] = a.mean()
            row[m + "_vs_noaa"] = f"{diff.mean():+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}]"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "forecast_scores.csv", index=False)
    if "u_a34" in d:                                                 # does the U-Net add anything, on the cases that have it
        ok = d.u_a34.notna().to_numpy()
        ea, eb = errors(d, fcst["pictures + weather models + U-Net"])[ok], errors(d, fcst["pictures + weather models"])[ok]
        urows = []
        for m in measures:
            a, b = ea.groupby("storm_id")[m].mean(), eb.groupby("storm_id")[m].mean()
            diff = (a - b).dropna().to_numpy()
            boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(3000)]
            urows.append({"measure": m, "cases": int(ok.sum()), "storms": len(diff), "with_unet": a.mean(), "without_unet": b.mean(),
                          "difference": diff.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
        u = pd.DataFrame(urows)
        u.to_csv(DATA / "forecast_unet.csv", index=False)
        print("U-Net wind areas added, on the cases that have them:")
        print(u.round(2).to_string(index=False))
    print(f"{len(d)} forecast cases of {d.storm_id.nunique()} storms; NOAA's official {LEAD}-h forecast exists for {has.sum()}; "
          f"a weather model was available in {d[[c for c in d.columns if c.endswith('_lat1')]].notna().any(axis=1).mean():.0%}")
    with pd.option_context("display.width", 250):
        print(out[["forecast", "cases", "storms", "position_median_km"] + measures].round(2).to_string(index=False))
        print(out[["forecast"] + [m + "_vs_noaa" for m in measures]].to_string(index=False))


if __name__ == "__main__":
    main()
