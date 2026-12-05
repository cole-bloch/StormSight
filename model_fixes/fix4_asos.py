"""Fix 4: measured winds at airport weather stations (ASOS) as the storm arrives (PLAN.md section 6, fix 4).

Source: Iowa Environmental Mesonet ASOS archive (no key). Polite: one request at a time, ~1 s apart, cached in
model_fixes/data/cache/asos/, generic User-Agent. Units: knots.

Stations: every ASOS station within 100 km of any county of the storm (the largest feature radius below), from the
IEM station lists of the states in the data and their neighbours. Window: landfall - 48 h to landfall + 96 h.

Features per county at its issue time t_c (version B/C per-county lead), fixed in advance; only observations with
valid <= t_c - 1 h are used (asserted); the peak wind of a report is max(gust, sustained):
    as_gmax50      max wind so far (window start .. t_c - 1 h) at stations within 50 km of the county centroid (NaN if none)
    as_gmax100     the same within 100 km
    as_h34         hours in (t_c - 13 h, t_c - 1 h] in which some station within 100 km reported >= 34 kt
    as_surprise    storm-wide wind surprise: median over stations the storm has PASSED (station's nearest storm county
                   passed by version C's rule: closest approach of the operational track >= 12 h before t_c) of
                   log10(observed max so far, m/s / GEFS forecast max gust of that county, m/s); NaN if none
Training storms get the same replay at the same lead.

    .venv/bin/python model_fixes/fix4_asos.py stations | download | features | run
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import (HERE, KEY, ROOT, SL, evaluate, features, load, loso_nested_from_short_lead, loso_splits, obs_table,
                    ref, run_C, run_split, save_rows, show, _signals)

sys.path.insert(0, str(ROOT / "cnn"))
from radii_features import county_latlon  # noqa: E402

CA = HERE / "data/cache/asos"
CA.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "research-client"}
IEM = "https://mesonet.agron.iastate.edu"
NEIGH = {"AL", "AR", "CT", "DC", "DE", "FL", "GA", "IL", "IN", "KY", "LA", "MA", "MD", "ME", "MO", "MS", "NC", "NH",
         "NJ", "NY", "OH", "OK", "PA", "RI", "SC", "TN", "TX", "VA", "VT", "WV"}
WIND = ["as_gmax50", "as_gmax100", "as_h34", "as_surprise"]
LEADS_C = [24, 12, 6, 3]
KT = 0.514444


def _get(url, params=None, tries=5):
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=300)
            if r.status_code == 200:
                time.sleep(1.0)
                return r
        except requests.exceptions.RequestException:
            pass
        time.sleep(10 * (i + 1))
    raise RuntimeError(f"failed {url} {params}")


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def stations():
    f = CA / "stations.parquet"
    if f.exists():
        return pd.read_parquet(f)
    st = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=["state"]).state.unique()
    rows = []
    for s in sorted(NEIGH | set(st)):
        r = _get(f"{IEM}/geojson/network/{s}_ASOS.geojson")
        for ft in r.json()["features"]:
            p, g = ft["properties"], ft["geometry"]["coordinates"]
            rows.append(dict(station=ft.get("id") or p.get("sid"), name=p.get("sname"), state=s, lon=g[0], lat=g[1]))
        print(f"{s}: {len(r.json()['features'])} stations", flush=True)
    d = pd.DataFrame(rows).drop_duplicates("station")
    d.to_parquet(f, index=False)
    return d


def storm_info():
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["landfall_time"])
    return mt


def storm_stations(sid, mt, st):
    g = mt[mt.storm_id == sid]
    clat, clon = county_latlon(g.fips.to_numpy())
    D = hav(st.lat.to_numpy()[:, None], st.lon.to_numpy()[:, None], clat[None, :], clon[None, :])
    return st[(D <= 100).any(1)].station.tolist()


def download():
    st = stations()
    mt = storm_info()
    t0 = time.time()
    storms = sorted(mt.storm_id.unique())
    for i, sid in enumerate(storms):
        f = CA / f"{sid}.parquet"
        if f.exists():
            continue
        lf = pd.Timestamp(mt[mt.storm_id == sid].landfall_time.iloc[0])
        a, b = lf - pd.Timedelta(hours=48), lf + pd.Timedelta(hours=96)
        sts = storm_stations(sid, mt, st)
        parts = []
        for j in range(0, len(sts), 25):
            params = [("station", s) for s in sts[j:j + 25]] + [("data", "gust"), ("data", "sknt")] + [
                ("year1", a.year), ("month1", a.month), ("day1", a.day), ("hour1", a.hour),
                ("year2", b.year), ("month2", b.month), ("day2", b.day), ("hour2", b.hour),
                ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("missing", "M"),
                ("report_type", 3), ("report_type", 4)]
            r = _get(f"{IEM}/cgi-bin/request/asos.py", params)
            x = pd.read_csv(io.StringIO(r.text), na_values=["M"], low_memory=False)
            parts.append(x)
        x = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        x.to_parquet(f, index=False)
        print(f"[{i + 1}/{len(storms)}] {sid}: {len(sts)} stations, {len(x)} reports ({time.time() - t0:.0f} s)",
              flush=True)


def _storm_obs(sid, lf):
    x = pd.read_parquet(CA / f"{sid}.parquet")
    if x.empty:
        return x
    x["valid"] = pd.to_datetime(x.valid)
    x["peak"] = x[["gust", "sknt"]].astype(float).max(axis=1)
    x = x[x.peak.notna() & (x.valid >= lf - pd.Timedelta(hours=48))]
    return x[["station", "valid", "lon", "lat", "peak"]]


def wind_features(L):
    """WIND columns for table_L{L}_pc, replayed at each county's issue time."""
    d = pd.read_parquet(SL / f"data/table_L{L}_pc.parquet")
    s, rep = _signals(L)
    s = s.set_index(KEY)
    mt = storm_info()
    out = pd.DataFrame(np.nan, index=d.index, columns=WIND)
    for sid, g in d.groupby("storm_id"):
        lf = pd.Timestamp(mt[mt.storm_id == sid].landfall_time.iloc[0])
        x = _storm_obs(sid, lf)
        if x.empty:
            continue
        sta = x.groupby("station")[["lat", "lon"]].first()
        clat, clon = county_latlon(g.fips.to_numpy())
        D = hav(sta.lat.to_numpy()[:, None], sta.lon.to_numpy()[:, None], clat[None, :], clon[None, :])  # (sta, cty)
        near_cty = D.argmin(1)
        ge = g.ge_gust_max.to_numpy(float)
        sidx = {st: i for i, st in enumerate(sta.index)}
        x["si"] = x.station.map(sidx)
        for k, gg in g.groupby(g.adv_k.fillna(-1).astype(int)):
            if k < 0:
                continue
            t = pd.Timestamp(gg.issued.iloc[0])
            assert (gg.issued == gg.issued.iloc[0]).all()
            cut = t - pd.Timedelta(hours=1)
            xo = x[x.valid <= cut]
            assert (xo.valid <= t - pd.Timedelta(hours=1)).all()
            smax = np.full(len(sta), np.nan)
            if len(xo):
                m = xo.groupby("si").peak.max()
                smax[m.index.to_numpy()] = m.to_numpy()
            # hours >= 34 kt in the last 12 h (before the 1 h delay)
            rec = xo[(xo.valid > cut - pd.Timedelta(hours=12)) & (xo.peak >= 34)]
            hrs = rec.assign(h=rec.valid.dt.floor("h")).groupby("si").h.apply(set) if len(rec) else pd.Series(dtype=object)
            R = rep[(sid, k)]
            passed = R["passed"]
            ps = passed[near_cty] & np.isfinite(smax) & np.isfinite(ge[near_cty]) & (ge[near_cty] > 0)
            sur = np.nan
            if ps.any():
                sur = float(np.median(np.log10(np.maximum(smax[ps] * KT, 0.1) / ge[near_cty][ps])))
            pos = np.flatnonzero(g.index.isin(gg.index))
            for j, row in zip(pos, gg.index):
                d50, d100 = D[:, j] <= 50, D[:, j] <= 100
                v50, v100 = smax[d50], smax[d100]
                out.loc[row, "as_gmax50"] = np.nanmax(v50) if np.isfinite(v50).any() else np.nan
                out.loc[row, "as_gmax100"] = np.nanmax(v100) if np.isfinite(v100).any() else np.nan
                hs = set()
                for si in np.flatnonzero(d100):
                    if si in hrs.index:
                        hs |= hrs[si]
                out.loc[row, "as_h34"] = len(hs) if d100.any() else np.nan
                out.loc[row, "as_surprise"] = sur
    return d.assign(**{c: out[c] for c in WIND})


def build_features():
    rng = np.random.default_rng(0)
    rows = []
    for L in LEADS_C:
        t0 = time.time()
        d = wind_features(L)
        d.to_parquet(HERE / f"data/table_L{L}_pc_asos.parquet", index=False)
        dp = d.copy()
        for sid, ii in dp.groupby("storm_id").indices.items():
            dp.loc[dp.index[ii], WIND] = dp.loc[dp.index[ii[rng.permutation(len(ii))]], WIND].to_numpy()
        dp.to_parquet(HERE / f"data/table_L{L}_pc_asos_placebo.parquet", index=False)
        cov = {c: round(float(d[c].notna().mean()), 3) for c in WIND}
        rows.append(dict(lead=L, **cov))
        print(f"L{L}: coverage {cov}, {time.time() - t0:.0f} s", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results/fix4_coverage.csv", index=False)


def run():
    rows = []
    for L in LEADS_C:
        preds = {}
        for kind in ("", "_placebo"):
            d, tracks = load(f"L{L}_pc", table_dir=HERE / "data", suffix="_asos" + kind)
            splits = loso_splits(d.storm_id.unique())
            preds[("B", kind)] = run_split(d, features(True) + WIND, tracks, splits)
            preds[("C", kind)], _ = run_C(L, splits, B_pred=ref("B", L), nested=loso_nested_from_short_lead(L),
                                          table=(d, tracks), extra=WIND, tag=f" +winds{kind}")
            for v in ("B", "C"):
                preds[(v, kind)].to_parquet(HERE / f"results/pred_fix4_{v}{L}{kind}.parquet", index=False)
        for v in ("B", "C"):
            r = evaluate(preds[(v, "")], ref(v, L), f"fix4 {v} {L} h + station winds", placebo=preds[(v, "_placebo")])
            r.update(version=v, lead=L)
            rows.append(r)
            print(show(r), flush=True)
            save_rows(rows, "fix4")


if __name__ == "__main__":
    {"stations": stations, "download": download, "features": build_features, "run": run}[sys.argv[1]]()
