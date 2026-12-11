"""Part C (PLAN.md section 9): where the accuracy goes at 12 h and 36 h. NOT HONEST ceilings, reference only.

    honest        the reference forecast (simulated tracks)
    real track    the same model predicted with the storm's real track (truetrack=True)
    R1            real track + real-weather columns already in inputs_pairs (era5_gust_kt_max/mean,
                  rain_obs_mm_max/mean), as model inputs
    R2            real track + HRRR real weather (hrrr_real.py: rw_gust_max ... rw_rain); storms with < 80% of the
                  121 hours readable fall back to their R1 prediction

    .venv/bin/python utility_profile/ceiling.py [--r2]     -> results/ceiling_weather.csv
"""
import argparse

import numpy as np
import pandas as pd

from harness import HERE, KEY, LEADS, ROOT, S, load_lead, reference, run

R1 = ["era5_gust_kt_max", "era5_gust_kt_mean", "rain_obs_mm_max", "rain_obs_mm_mean"]
RW = ["rw_gust_max", "rw_gust_mean", "rw_wind10_max", "rw_h20", "rw_h25", "rw_h30", "rw_rain"]


def rw_table():
    fs = sorted((HERE / "data/hrrr_real").glob("*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    ok = d.groupby("storm_id").rw_ok.max() >= 0.8 * 121
    return d[d.storm_id.isin(ok[ok].index)][KEY + RW], sorted(ok[ok].index)


def row(lead, kind, p, note=""):
    m = S.metrics(S.attach(p[KEY + ["y", "pred"]]))
    r = dict(lead=lead, kind=kind, hit_w=m["hit_w"], rand_w=m["rand_w"], removed_w=m["removed_w"], hit_u=m["hit_u"],
             rand_u=m["rand_u"], removed_u=m["removed_u"], rho=m["rho"], auc=m["auc"], note=note)
    print(f"{lead} {kind:<22} hit {r['hit_w']:.1f}% (random {r['rand_w']:.1f}%), err removed {r['removed_w']:.1f} | "
          f"unweighted hit {r['hit_u']:.1f}%, err removed {r['removed_u']:.1f} {note}", flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--r2", action="store_true")
    a = ap.parse_args()
    ip = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + R1)
    rows = []
    rw, rw_storms = rw_table() if a.r2 else (None, [])
    for lead in LEADS:
        d, tracks = load_lead(lead)
        rows.append(row(lead, "honest", reference(lead)))
        rows.append(row(lead, "real track", run(lead, d=d, tracks=tracks, truetrack=True)))
        d1 = d.merge(ip, on=KEY, how="left", validate="one_to_one")
        p1 = run(lead, extra=R1, d=d1, tracks=tracks, truetrack=True)
        p1.to_parquet(HERE / f"results/pred_ceiling_R1_{lead}.parquet", index=False)
        rows.append(row(lead, "real track + R1", p1))
        if a.r2:
            d2 = d.merge(rw, on=KEY, how="left", validate="one_to_one")
            p2 = run(lead, extra=RW, d=d2, tracks=tracks, truetrack=True)
            fb = ~p2.storm_id.isin(rw_storms)
            p2 = p2.merge(p1[KEY + ["pred"]].rename(columns={"pred": "p1"}), on=KEY)
            p2.loc[fb, "pred"] = p2.loc[fb, "p1"]
            p2.drop(columns="p1").to_parquet(HERE / f"results/pred_ceiling_R2_{lead}.parquet", index=False)
            rows.append(row(lead, "real track + R2 (HRRR)", p2,
                            f"[{len(rw_storms)} storms with HRRR, {46 - len(rw_storms)} fall back to R1]"))
    out = HERE / "results/ceiling_weather.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
