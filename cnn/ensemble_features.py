"""Honest ensemble forecasts: many alternative storm tracks, as they were available at advisory time.

The single honest forecast (cnn/forecast_features.py) gives one predicted track. Weather centres
also run ensembles: the same model started many times from slightly different conditions, which
gives a spread of possible tracks. When the members agree, the forecast is reliable; when they fan
out, the storm could go many ways. NHC's archive of forecast aids (the "a-decks") keeps every
member's track exactly as it was produced:

    AP01-AP30  NOAA GEFS (20 members before late 2020, 30 after)
    UE00-UE35  UK Met Office ensemble
    CP01-CP20  Canadian ensemble (earlier years)
    EE01-EE50  ECMWF ensemble (recent years)
    HWRF / HMON / HAFS   high-resolution hurricane models, with their own intensity

Honesty: for each storm we use the same advisory as the main honest model (issued at least 36 h
before landfall). The official forecast (OFCL) comes from that advisory's synoptic cycle, and the
ensemble and hurricane models come from the latest run that started at least 6 hours earlier,
because those "late" models take hours to arrive and forecasters only had the previous run.

Wind at each county: every member's track is interpolated hourly and combined with the official
intensity forecast at that time (global ensembles are too coarse to get hurricane strength right),
using a simple wind profile: full strength within 40 km of the centre, then falling off as
(40 km / distance)^0.6. The hurricane models use their own intensity. For each county we keep the
share of members bringing at least 34 / 50 / 64 kt, the median and 90th-percentile member wind, and
how far the members' closest approaches are spread.

    .venv/bin/python cnn/ensemble_features.py
Outputs in data/processed/cnn/: ensemble_storm_county.parquet, ensemble_eval_summary.csv,
ensemble_eval_per_storm.parquet
"""
import gzip
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

CNN = op.PROC / "cnn"
ADECK = op.RAW / "adeck"
URL = "https://ftp.nhc.noaa.gov/atcf/archive/{y}/a{sid}.dat.gz"
MEMBER_PREFIX = ("AP", "UE", "CP", "EE")
HIRES = ("HWRF", "HMON", "HFSA", "HFSB")
RMAX_KM, DECAY = 40.0, 0.6
HORIZON_H = 120
ENS = ["ens_p34", "ens_p50", "ens_p64", "ens_wind_med", "ens_wind_p90", "ens_dist_med", "ens_dist_iqr", "ens_n",
       "hr_wind"]


def adeck(sid):
    ADECK.mkdir(parents=True, exist_ok=True)
    f = ADECK / f"a{sid.lower()}.dat.gz"
    if not f.exists():
        r = requests.get(URL.format(y=sid[-4:], sid=sid.lower()), timeout=120)
        r.raise_for_status()
        f.write_bytes(r.content)
    rows = []
    for line in gzip.open(f, "rt", errors="ignore"):
        p = [x.strip() for x in line.split(",")]
        if len(p) < 9 or not p[6] or not p[7]:
            continue
        try:
            lat = float(p[6][:-1]) / 10 * (1 if p[6][-1] == "N" else -1)
            lon = float(p[7][:-1]) / 10 * (-1 if p[7][-1] == "W" else 1)
            rows.append((p[4], pd.Timestamp(p[2][:8] + " " + p[2][8:10] + ":00"), int(p[5]), lat, lon,
                         float(p[8]) if p[8] else np.nan))
        except ValueError:
            continue
    a = pd.DataFrame(rows, columns=["tech", "cycle", "tau", "lat", "lon", "vmax"])
    return a.drop_duplicates(["tech", "cycle", "tau"]).sort_values(["tech", "cycle", "tau"])


def hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def hourly(track, t0, t1):
    """Interpolate a track (one tech, one cycle) to hourly valid times between t0 and t1."""
    v = track.cycle.iloc[0] + pd.to_timedelta(track.tau, "h")
    hrs = pd.date_range(max(t0, v.min()), min(t1, v.max()), freq="h")
    if len(hrs) == 0:
        return None
    x = (v - v.min()).dt.total_seconds().to_numpy()
    xi = (hrs - v.min()).total_seconds().to_numpy()
    return hrs, np.interp(xi, x, track.lat), np.interp(xi, x, track.lon), np.interp(xi, x, track.vmax.ffill().bfill().fillna(0))


def peak_wind(lat, lon, vmax, clat, clon):
    """lat/lon/vmax: (hours,), clat/clon: (counties,) -> peak wind (kt) and closest distance (km)."""
    d = hav_km(lat[:, None], lon[:, None], clat[None], clon[None])
    v = vmax[:, None] * np.minimum(1.0, (RMAX_KM / np.maximum(d, 1.0)) ** DECAY)
    return v.max(0), d.min(0)


def storm_features(sid, issued, cents):
    a = adeck(sid)
    c0 = (issued - pd.Timedelta(hours=2)).floor("6h")
    t1 = c0 + pd.Timedelta(hours=HORIZON_H)
    of = a[(a.tech == "OFCL") & (a.cycle <= c0)]
    if of.empty:
        return None
    of = of[of.cycle == of.cycle.max()]
    vt = of.cycle + pd.to_timedelta(of.tau, "h")
    ofx = (vt - vt.min()).dt.total_seconds().to_numpy()
    official_vmax = lambda hrs: np.interp((hrs - vt.min()).total_seconds().to_numpy(), ofx, of.vmax.ffill().fillna(0))
    late = a[a.cycle <= c0 - pd.Timedelta(hours=6)]
    clat, clon = cents.lat.to_numpy(), cents.lon.to_numpy()
    winds, dists = [], []
    for tech, g in late[late.tech.str[:2].isin(MEMBER_PREFIX) & late.tech.str[2:].str.isdigit()].groupby("tech"):
        g = g[g.cycle == g.cycle.max()]
        if g.cycle.iloc[0] < c0 - pd.Timedelta(hours=24):        # stale run: not a current forecast
            continue
        h = hourly(g, c0, t1)
        if h is None or len(h[0]) < 12:
            continue
        hrs, la, lo, _ = h
        w, dmin = peak_wind(la, lo, official_vmax(hrs), clat, clon)
        winds.append(w)
        dists.append(dmin)
    hr = []
    for tech in HIRES:
        g = late[late.tech == tech]
        if g.empty:
            continue
        g = g[g.cycle == g.cycle.max()]
        h = hourly(g, c0, t1)
        if h is not None and len(h[0]) >= 12:
            hr.append(peak_wind(h[1], h[2], h[3], clat, clon)[0])
    out = pd.DataFrame({"storm_id": sid, "fips": cents.fips.values})
    if winds:
        W, D = np.array(winds), np.array(dists)
        out = out.assign(ens_p34=(W >= 34).mean(0), ens_p50=(W >= 50).mean(0), ens_p64=(W >= 64).mean(0),
                         ens_wind_med=np.median(W, 0), ens_wind_p90=np.percentile(W, 90, 0),
                         ens_dist_med=np.median(D, 0),
                         ens_dist_iqr=np.percentile(D, 75, 0) - np.percentile(D, 25, 0), ens_n=len(W))
    out["hr_wind"] = np.mean(hr, 0) if hr else np.nan
    return out


def main():
    from joblib import Parallel, delayed
    from evaluate import boot_diff, feature_sets, load_extras, run_fold
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    out = CNN / "ensemble_storm_county.parquet"
    if not out.exists():
        issued = pd.read_parquet(CNN / "forecast_storm_county.parquet").groupby("storm_id").fc_advisory_issued.first()
        cty = op.load_counties().to_crs(4326)
        pts = cty.geometry.representative_point()
        cty = pd.DataFrame({"fips": cty.fips, "lat": pts.y, "lon": pts.x}).set_index("fips")
        parts = []
        for sid, g in d.groupby("storm_id"):
            t = issued.get(sid)
            if t is None or pd.isna(t):
                print(f"{sid}: no honest advisory; skipped", flush=True)
                continue
            f = storm_features(sid, pd.Timestamp(t), cty.loc[g.fips.unique()].reset_index())
            if f is None:
                print(f"{sid}: no official forecast in the a-deck; skipped", flush=True)
                continue
            parts.append(f)
            print(f"{sid}: {int(f.ens_n.max()) if 'ens_n' in f else 0} members, "
                  f"hurricane models {'yes' if f.hr_wind.notna().any() else 'no'}", flush=True)
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    e = pd.read_parquet(out)
    d, extra = load_extras(d)
    d = d.merge(e, on=["storm_id", "fips"], how="left")
    F = feature_sets(extra, {})["F"]["feats"]
    sets = {"F": F, "F+ENSEMBLE": F + ENS}
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=8)(delayed(run_fold)(d, s, n, {"feats": f}, {}) for n, f in sets.items() for s in storms)
    per = pd.DataFrame([r[0] for r in res])
    per.to_parquet(CNN / "ensemble_eval_per_storm.parquet", index=False)
    pd.concat([r[1] for r in res]).to_parquet(CNN / "ensemble_eval_predictions.parquet", index=False)
    rows = []
    for n in sets:
        g = per[per.features == n]
        row = {"features": n, "spearman": g.spearman.mean(), "mae": g.mae.mean(),
               "severe_pred_over_actual": (g.mean_pred_severe / g.mean_y_severe).mean()}
        if n != "F":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, n, "F", m)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(CNN / "ensemble_eval_summary.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
