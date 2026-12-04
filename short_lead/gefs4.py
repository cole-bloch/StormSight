"""Sensitivity check (PLAN.md 4.4): GEFS from all four daily cycles instead of 00 UTC only, for 2021+ storms.

The main version keeps Anthony's rule (latest 00 UTC run started >= 6 h before the advisory's synoptic time) so the
2016-2019 reforecast (00 UTC only) and the operational years are treated alike. At short leads that run is 6-30 h old.
Here, for storms from 2021 on (operational GEFS), the run is the latest 00/06/12/18 UTC cycle started >= 6 h before the
synoptic time; same ge_* features (gefs_features.county_features), same control member. Copy of Anthony's
cnn/gefs_features.py _oper_hour()/run_maps() with the cycle hour as a parameter (his code hard-codes 00 UTC).

    .venv/bin/python short_lead/gefs4.py --leads 18,12,9,6,3      -> results/gefs4.csv
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "cnn")]
import gefs_features as GF  # noqa: E402
from radii_features import county_latlon  # noqa: E402
import score as S  # noqa: E402
from run_model import run  # noqa: E402

CACHE = HERE / "data/cache/gefs4"
CACHE.mkdir(parents=True, exist_ok=True)
URL = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/{c:02d}/atmos/pgrb2sp25/gec00.t{c:02d}z.pgrb2s.0p25.f{h:03d}"


def _hour(init, h):
    url = URL.format(d=f"{init:%Y%m%d}", c=init.hour, h=h)
    try:
        idx = requests.get(url + ".idx", timeout=60)
        if idx.status_code != 200:
            return None
        lines = idx.text.strip().split("\n")
        for i, ln in enumerate(lines):
            if ":GUST:surface:" in ln:
                a = int(ln.split(":")[1])
                b = int(lines[i + 1].split(":")[1]) - 1 if i + 1 < len(lines) else ""
                p = GF.TMP / f"g4_{init:%Y%m%d%H}_{h:03d}.grib2"
                if not GF._get(url, p, (a, b)):
                    return None
                s, v, la, lo = GF._box(p)
                p.unlink()
                return float(h), v[0], la, lo
    except Exception:
        return None
    return None


def run_maps(init):
    f = CACHE / f"{init:%Y%m%d%H}.npz"
    if f.exists():
        z = np.load(f)
        return (z["gust"], z["hours"], z["lat"], z["lon"]) if z["gust"].size else None
    GF.TMP.mkdir(parents=True, exist_ok=True)
    hours = range(3, 121, 3)
    with ThreadPoolExecutor(8) as ex:
        res = [r for r in ex.map(lambda h: _hour(init, h), hours) if r is not None]
    if len(res) < 0.75 * len(hours):
        np.savez_compressed(f, gust=np.array([]), hours=np.array([]), lat=np.array([]), lon=np.array([]))
        return None
    out = (np.stack([r[1] for r in res]), np.array([r[0] for r in res]), res[0][2], res[0][3])
    np.savez_compressed(f, gust=out[0], hours=out[1], lat=out[2], lon=out[3])
    return out


def init4(syn):
    init = (pd.Timestamp(syn) - pd.Timedelta(hours=6)).floor("6h")
    assert init <= pd.Timestamp(syn) - pd.Timedelta(hours=6)
    return init


def table(L):
    d = pd.read_parquet(HERE / f"data/table_L{L}.parquet")
    new = d.year >= 2021
    for (sid, syn), g in d[new & d.syn.notna()].groupby(["storm_id", "syn"]):
        m = run_maps(init4(syn))
        if m is not None:
            d.loc[g.index, GF.GE] = GF.county_features(m, *county_latlon(g.fips.values))
            d.loc[g.index, "ge_run_age_h"] = (pd.Timestamp(syn) - init4(syn)).total_seconds() / 3600
    d.to_parquet(HERE / f"data/table_L{L}_gefs4.parquet", index=False)
    return d


def main(leads):
    rows = []
    for L in leads:
        old = pd.read_parquet(HERE / f"data/table_L{L}.parquet", columns=["year", "ge_run_age_h"])
        d = table(L)
        p = S.attach(run(f"L{L}_gefs4", tracks=f"L{L}", out=f"A_L{L}_gefs4"))
        ref = S.attach(pd.read_parquet(HERE / f"results/pred_A_L{L}.parquet"))
        recent = (ref.year >= 2021).to_numpy()
        for lab, mask in (("all storms", None), ("2021+ storms", recent)):
            c, m, mr = S.compare(p, ref, mask=mask)
            rows.append(dict(lead=L, subset=lab, gefs_age_00z=old.ge_run_age_h[old.year >= 2021].median(),
                             gefs_age_4cyc=d.ge_run_age_h[d.year >= 2021].median(), hit_w_00z=mr["hit_w"],
                             hit_w_4cyc=m["hit_w"], removed_w_00z=mr["removed_w"], removed_w_4cyc=m["removed_w"], **c))
        r = rows[-1]
        print(f"L{L}: GEFS age {r['gefs_age_00z']:.0f} h -> {r['gefs_age_4cyc']:.0f} h; 2021+ storms hit_w "
              f"{r['hit_w_00z']:.1f} -> {r['hit_w_4cyc']:.1f} ({r['d_hit_w']:+.1f} [{r['d_hit_w_lo']:+.1f},{r['d_hit_w_hi']:+.1f}]), "
              f"error removed {r['d_removed_w']:+.2f}", flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results/gefs4.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", default="18,12,9,6,3")
    main([int(x) for x in ap.parse_args().leads.split(",")])
