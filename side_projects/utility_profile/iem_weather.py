"""Step 4: measured daily weather per county-day from IEM daily ASOS summaries (PLAN.md sections 3-4).

Stations: model_fixes/data/cache/asos/stations.parquet (read-only), those within 100 km of any county centroid.
Download: per state network, one station per request, 2014-01-01 .. 2025-12-31, variables max_wind_speed_kts,
max_wind_gust_kts, precip_in. One request at a time, 3 s apart (60 s after an HTTP 429), User-Agent research-client. Raw CSVs cached in
utility_profile/data/iem/.

County-day weather (fixed in PLAN.md section 4):
    stations  within 50 km of the county centroid, else the nearest within 100 km, else missing
    gust_d    max over those stations of the daily max gust on day d and d-1 (blank gust -> max sustained wind), kt
    rain_d    mean over those stations of (precip on d + precip on d-1), inches
    n_st      stations with a gust value on d or d-1
    QC        a station's daily gust > 100 kt or daily rain > 15 in is treated as missing (sensor errors)

    .venv/bin/python utility_profile/iem_weather.py download
    .venv/bin/python utility_profile/iem_weather.py county     -> utility_profile/data/county_weather.parquet
"""
import io
import sys
import time
import warnings

import numpy as np
import pandas as pd
import requests

from harness import HERE, MF, ROOT

sys.path.insert(0, str(ROOT / "cnn"))
from radii_features import county_latlon  # noqa: E402

CA = HERE / "data/iem"
CA.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "research-client"}
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/daily.py"
VARS = ["max_wind_speed_kts", "max_wind_gust_kts", "precip_in"]
BATCH = 1                       # multi-station requests were ~100x slower per station


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def counties():
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["fips"])
    f = np.array(sorted(mt.fips.unique()))
    lat, lon = county_latlon(f)
    return pd.DataFrame({"fips": f, "lat": lat, "lon": lon})


def stations():
    """Only the stations the county rule can use: within 50 km of a county, or a county's nearest within 100 km."""
    st = pd.read_parquet(MF / "data/cache/asos/stations.parquet")
    c = counties()
    D = hav(st.lat.to_numpy()[:, None], st.lon.to_numpy()[:, None], c.lat.to_numpy()[None], c.lon.to_numpy()[None])
    use = (D <= 50).any(1)
    near = D.argmin(0)
    use[near[D.min(0) <= 100]] = True
    return st[use].reset_index(drop=True), c, D[use]


def _get(params, tries=8):
    """IEM rate-limits (HTTP 429): 3 s between requests, 60 s pause after a 429."""
    for i in range(tries):
        try:
            r = requests.get(URL, params=params, headers=UA, timeout=120)
            if r.status_code == 200 and r.text.startswith("station,"):
                time.sleep(3.0)
                return r.text
            time.sleep(60 if r.status_code == 429 else 10 * (i + 1))
        except requests.exceptions.RequestException:
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"IEM failed: {params[:3]}")


def download():
    st, _, _ = stations()
    t0 = time.time()
    jobs = []
    for net, g in st.groupby("state"):
        ids = sorted(g.station)
        for j in range(0, len(ids), BATCH):
            jobs.append((net, j // BATCH, ids[j:j + BATCH]))
    print(f"{len(st)} stations within 100 km of a county, {len(jobs)} requests", flush=True)
    for i, (net, j, ids) in enumerate(jobs):
        f = CA / f"{net}_{ids[0]}.csv"
        if f.exists():
            continue
        params = [("network", f"{net}_ASOS")] + [("stations", s) for s in ids] + [("var", v) for v in VARS] + [
            ("year1", 2014), ("month1", 1), ("day1", 1), ("year2", 2025), ("month2", 12), ("day2", 31),
            ("format", "csv"), ("na", "blank")]
        try:
            f.write_text(_get(params))
        except RuntimeError as e:                      # skip (no file written, so a rerun retries it)
            print(f"skipped {net} {ids[0]}: {e}", flush=True)
            continue
        if (i + 1) % 100 == 0 or i + 1 == len(jobs):
            print(f"[{i + 1}/{len(jobs)}] {net} ({time.time() - t0:.0f} s)", flush=True)


def county_weather():
    st, c, D = stations()
    raw = pd.concat([pd.read_csv(f, dtype={"station": str}) for f in sorted(CA.glob("*.csv"))], ignore_index=True)
    raw["day"] = pd.to_datetime(raw.day)
    raw["gust"] = raw.max_wind_gust_kts.fillna(raw.max_wind_speed_kts)
    # quality control (added after a first look at the data: 250 kt gusts / 88 in of rain on ordinary days are
    # sensor errors; the 46 storm windows are excluded later anyway)
    raw.loc[raw.gust > 100, "gust"] = np.nan
    raw.loc[raw.precip_in > 15, "precip_in"] = np.nan
    days = pd.date_range("2014-01-01", "2025-12-31", freq="D")
    sidx = {s: i for i, s in enumerate(st.station)}
    raw = raw[raw.station.isin(sidx)]
    G = np.full((len(st), len(days)), np.nan)
    P = np.full((len(st), len(days)), np.nan)
    ri, di = raw.station.map(sidx).to_numpy(), ((raw.day - days[0]).dt.days).to_numpy()
    ok = (di >= 0) & (di < len(days))
    G[ri[ok], di[ok]] = raw.gust.to_numpy()[ok]
    P[ri[ok], di[ok]] = raw.precip_in.to_numpy()[ok]
    # day d and d-1
    G2 = np.fmax(G, np.c_[np.full(len(st), np.nan), G[:, :-1]])
    Pp = np.c_[np.full(len(st), np.nan), P[:, :-1]]
    P2 = np.where(np.isnan(P) & np.isnan(Pp), np.nan, np.nan_to_num(P) + np.nan_to_num(Pp))
    out = []
    for j, f in enumerate(c.fips):
        dj = D[:, j]
        use = np.flatnonzero(dj <= 50)
        if not len(use) and dj.min() <= 100:
            use = np.array([dj.argmin()])
        if not len(use):
            continue
        g, p = G2[use], P2[use]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out.append(pd.DataFrame({"fips": f, "day": days, "gust": np.nanmax(g, 0), "rain": np.nanmean(p, 0),
                                     "n_st": np.isfinite(g).sum(0).astype(np.int16),
                                     "st_km": float(dj[use].min())}))
    w = pd.concat(out, ignore_index=True)
    w = w[w.n_st > 0]
    w.to_parquet(HERE / "data/county_weather.parquet", index=False)
    print(f"{len(w):,} county-days with weather, {w.fips.nunique()} of {len(c)} counties; "
          f"gust >= 40 kt on {(w.gust >= 40).mean():.2%} of county-days", flush=True)


if __name__ == "__main__":
    {"download": download, "county": county_weather}[sys.argv[1]]()
