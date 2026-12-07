"""The U-Net model WITHOUT NOAA's hurricane forecasts.

Inputs: the county's own characteristics and outage history, basic weather forecasts (GEFS gusts, HRRR soil moisture)
and the U-Net's outlines. Removed: everything from NHC's hurricane advisories - the forecast track (the five track
inputs and the 200 simulated tracks), the 34 / 50 / 64 kt wind probabilities, current maximum wind and pressure, and
the two lead-time inputs. Of the U-Net inputs, the three that are measured along NHC's forecast track (u_m34/50/64)
are left out; the map value at the county's own pixel replaces them.
Same recipe as the recommended model (average of four, 5 seeds each).
    .venv/bin/python best_model/unet_only.py [tables]   -> results/unet_only.csv, results/pred_unet_only_<table>.parquet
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

PRED_DIR = lab.ROOT / "data/processed/boundary/pred_v4"
FOUR = FINAL["mean of four"]
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
U8 = uf.STATE + ["u_dist_now_km"]                      # no input that uses NHC's track


def run(d, Z, tracks, table, extra=(), nhc=False, tag=""):
    ps = []
    for s in FOUR:
        s = dict(s)
        if not nhc:
            s["drop"], s["no_track"] = [c for c in NHC if c in Z], True
        if extra:
            s["extra"] = list(extra)
        ps.append(lab.bag(lab.loso(d, Z, tracks, s, range(5), table, None, tag)).pred.to_numpy())
    return np.mean(ps, axis=0)


def main(tables=("L12_pc", "L6_pc", "L12")):
    rows = []
    for table in tables:
        d, tracks, Z = lab.load(table)
        d = d.reset_index(drop=True)
        o, _ = uf.build(d, PRED_DIR if PRED_DIR.exists() else None)
        d = pd.concat([d, o[[c for c in o if c not in d]]], axis=1)
        maps = [c for c in uf.MAPS if c in d and d[c].notna().any()]
        dp = d.copy()
        dp[U8] = d[[c + "_pl" for c in U8]].to_numpy()
        sc = lab.Scorer(d)
        P = {"weather only (no hurricane information)": run(d, Z, tracks, table),
             "weather + U-Net (outlines + maps)": run(d, Z, tracks, table, U8 + maps),
             "weather + U-Net outlines (8, no maps)": run(d, Z, tracks, table, U8),
             "placebo: weather + another storm's outlines": run(dp, Z, tracks, table, U8, tag="_pl"),
             "weather + NOAA hurricane forecasts (recommended)": run(d, Z, tracks, table, nhc=True)}
        base, top = P["weather only (no hurricane information)"], P["weather + NOAA hurricane forecasts (recommended)"]
        naive = 100 * np.average(np.abs(sc.naive - sc.y), weights=sc.w)
        print(f"{table}: simple guess MAE {naive:.2f}", flush=True)
        for k, p in P.items():
            vb, vt = sc.versus(p, base), sc.versus(p, top)
            r = dict(table=table, model=k, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w),
                     mae_u=100 * np.abs(p - sc.y).mean(), **sc.full(p),
                     **{f"vs_weather_{a}": b for a, b in vb.items()}, **{f"vs_noaa_{a}": b for a, b in vt.items()})
            rows.append(r)
            print(f"{table:7s} {k:50s} MAE {r['mae_w']:.2f} (equal {r['mae_u']:.2f})  hit {r['hit_w']:.1f}  removed {r['removed_w']:.2f}  "
                  f"vs weather-only {vb['d_removed_w']:+.2f} [{vb['d_removed_w_lo']:+.2f}, {vb['d_removed_w_hi']:+.2f}] hit {vb['d_hit_w']:+.1f} "
                  f"better {vb['storms_better']}  vs NOAA {vt['d_removed_w']:+.2f} [{vt['d_removed_w_lo']:+.2f}, {vt['d_removed_w_hi']:+.2f}] "
                  f"hit {vt['d_hit_w']:+.1f}", flush=True)
            pd.DataFrame(rows).to_csv(lab.RES / "unet_only.csv", index=False)
        pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **P}).to_parquet(lab.RES / f"pred_unet_only_{table}.parquet", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ("L12_pc", "L6_pc", "L12"))
