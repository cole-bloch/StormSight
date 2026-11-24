"""Fill the eight storms of January-September 2020 that have no GEFSv12 gust forecast.

cnn/gefs_features.py covers 2016-2019 (GEFSv12 reforecast) and 23 Sep 2020 onward (operational GEFSv12). In
between, the only public gust forecast is the OLD operational GEFS (version 11): its control run on a 1-degree grid
every 6 hours (s3://noaa-gefs-pds, gefs.YYYYMMDD/00/pgrb2b), available from 2017. A 1-degree gust is smoother and
weaker than a 0.25-degree one, so it cannot simply be put in the same columns. But the old model also covers
2017-2019, where the reforecast exists, so we can learn the conversion:

    1. compute the old model's county gust summaries for the 2017-2019 storms and for the eight 2020 storms;
    2. on the 2017-2019 storms, fit a small XGBoost per GEFSv12 feature that predicts it from the old model's
       summaries (and the county's latitude and longitude);
    3. apply it to the eight 2020 storms and write the result into the same ge_* columns, flagged ge_filled = 1.

Only forecasts go in, so this is as honest as the features it fills. How well the conversion works is printed
(held-out storms within 2017-2019).

    .venv/bin/python cnn/gefs_fill2020.py [rolling]   -> data/processed/cnn/gefs[_rolling]_filled_storm_county.parquet
"""
import pickle
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
import gefs_features as GF
from gefs_features import GE
from radii_features import county_latlon

warnings.filterwarnings("ignore")
CNN = op.PROC / "cnn"
V11 = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/pgrb2b/gec00.t00z.pgrb2bf{h}"
OLD = ["o_gust_max", "o_gust_max4", "o_h15", "o_h20", "o_h25", "o_t_max", "o_gust_mean"]
HOURS = list(range(6, 121, 6))


def _hour(day, h):
    url = V11.format(d=day, h=f"{h:02d}" if h < 100 else f"{h:03d}")
    try:
        idx = requests.get(url + ".idx", timeout=60)
        if idx.status_code != 200:
            return None
        lines = idx.text.strip().split("\n")
        for i, ln in enumerate(lines):
            if ":GUST:surface:" in ln:
                a = int(ln.split(":")[1])
                b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                p = GF.TMP / f"v11_{day}_{h:03d}.grib2"
                if not GF._get(url, p, (a, b)):
                    return None
                s, v, la, lo = GF._box(p)
                p.unlink()
                return float(h), v[0], la, lo
    except Exception:
        return None
    return None


def run_maps(init):
    GF.CACHE.mkdir(exist_ok=True)
    GF.TMP.mkdir(parents=True, exist_ok=True)
    day = f"{init:%Y%m%d}"
    f = GF.CACHE / f"v11_{day}.npz"
    if f.exists():
        z = np.load(f)
        return z["gust"], z["hours"], z["lat"], z["lon"]
    if (GF.CACHE / f"v11_{day}.none").exists():
        return None
    with ThreadPoolExecutor(8) as ex:
        res = [r for r in ex.map(lambda h: _hour(day, h), HOURS) if r is not None]
    if len(res) < 15:
        (GF.CACHE / f"v11_{day}.none").write_text("")
        return None
    out = (np.stack([r[1] for r in res]), np.array([r[0] for r in res]), res[0][2], res[0][3])
    np.savez_compressed(f, gust=out[0], hours=out[1], lat=out[2], lon=out[3])
    return out


def old_features(m, clat, clon):
    gust, hours, la, lo = m                                  # la descending, lo ascending, 1 degree
    y = np.clip((la[0] - clat) / (la[0] - la[1]), 0, len(la) - 1.001)
    x = np.clip((np.mod(clon, 360) - lo[0]) / (lo[1] - lo[0]), 0, len(lo) - 1.001)
    i, j = y.astype(int), x.astype(int)
    fy, fx = y - i, x - j
    c = [gust[:, i, j], gust[:, i, j + 1], gust[:, i + 1, j], gust[:, i + 1, j + 1]]
    g = c[0] * (1 - fy) * (1 - fx) + c[1] * (1 - fy) * fx + c[2] * fy * (1 - fx) + c[3] * fy * fx
    return np.c_[g.max(0), np.max(c, 0).max(0), 6 * (g >= 15).sum(0), 6 * (g >= 20).sum(0), 6 * (g >= 25).sum(0),
                 hours[g.argmax(0)], g.mean(0)]


def main(rolling):
    import xgboost as xgb
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    name = "gefs_rolling" if rolling else "gefs"
    ge = pd.read_parquet(CNN / f"{name}_storm_county.parquet")
    if rolling:
        tr = pickle.loads((CNN / "rolling_tracks.pkl").read_bytes())
    else:
        issued = pd.read_parquet(CNN / "forecast_storm_county.parquet").groupby("storm_id").fc_advisory_issued.first()
    parts = []
    for sid, g in d.groupby("storm_id"):
        y = int(sid[-4:])
        if y < 2017 or y > 2020:
            continue
        clat, clon = county_latlon(g.fips.values)
        vals = np.full((len(g), len(OLD)), np.nan)
        if rolling and sid in tr:
            groups = [(tr[sid]["adv"][k]["syn"], tr[sid]["pick"] == k) for k in np.unique(tr[sid]["pick"])]
        elif not rolling and not pd.isna(issued.get(sid, pd.NaT)):
            groups = [((pd.Timestamp(issued[sid]) - pd.Timedelta(hours=3)).floor("6h"), np.ones(len(g), bool))]
        else:
            groups = []
        for syn, sel in groups:
            m = run_maps(GF.init_for(syn))
            if m is not None:
                vals[sel] = old_features(m, clat[sel], clon[sel])
        o = pd.DataFrame(vals, columns=OLD).assign(storm_id=sid, fips=g.fips.values, lat=clat, lon=clon)
        parts.append(o)
        print(f"{sid} {g.name.iloc[0]}: old GEFS for {np.isfinite(vals[:, 0]).mean():.0%} of counties", flush=True)
    o = pd.concat(parts, ignore_index=True).merge(ge, on=["storm_id", "fips"], how="left")
    X = OLD + ["lat", "lon"]
    both = o[o.o_gust_max.notna() & o.ge_gust_max.notna()]
    fill = o[o.o_gust_max.notna() & o.ge_gust_max.isna()]
    print(f"conversion fitted on {both.storm_id.nunique()} storms ({len(both):,} rows), applied to "
          f"{fill.storm_id.nunique()} storms ({len(fill):,} rows)")
    P = dict(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, n_jobs=4, random_state=0)
    storms = np.array(sorted(both.storm_id.unique()))
    for t in GE:                                              # how good is the conversion on storms it has not seen?
        pr = np.zeros(len(both))
        for grp in np.array_split(storms, 5):
            te = both.storm_id.isin(grp).to_numpy()
            pr[te] = xgb.XGBRegressor(**P).fit(both.loc[~te, X], both.loc[~te, t]).predict(both.loc[te, X])
        print(f"  {t}: held-out correlation {np.corrcoef(pr, both[t])[0, 1]:.3f}, mean abs error {np.abs(pr - both[t]).mean():.2f} "
              f"(feature sd {both[t].std():.2f})")
    out = ge.copy()
    out["ge_filled"] = 0
    out = out.set_index(["storm_id", "fips"])
    idx = pd.MultiIndex.from_frame(fill[["storm_id", "fips"]])
    for t in GE:
        out.loc[idx, t] = np.maximum(xgb.XGBRegressor(**P).fit(both[X], both[t]).predict(fill[X]), 0)
    out.loc[idx, "ge_filled"] = 1
    out.reset_index().to_parquet(CNN / f"{name}_filled_storm_county.parquet", index=False)


if __name__ == "__main__":
    main("rolling" in sys.argv)
