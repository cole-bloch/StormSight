"""Real-time check of the final pipeline: each storm's outage model is trained without the same-year storms that came
after it (model_fixes/overfit_12h.py rule), for ours and for the NOAA version.
    .venv/bin/python homemade/realtime.py [variant]   -> homemade/results/realtime_<variant>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

lab = R.lab
sys.path.insert(0, str(HERE.parent / "best_model"))
from confirm import realtime  # noqa: E402


def go(d, Z, tracks, table, extra, mode, splits):
    ps = []
    for s in R.FOUR:
        s = dict(s)
        if mode != "noaa":
            s["drop"] = [c for c in R.NHC if c in Z]
        if mode == "weather":
            s["no_track"] = True
        if extra:
            s["extra"] = list(extra)
        ps.append(lab.bag(lab.loso(d, Z, tracks, s, range(5), table, splits, "_rt")).pred.to_numpy())
    return np.mean(ps, axis=0)


def main(variant="pictures_global_unet"):
    d, tracks_noaa, Z = lab.load("L12")
    own = pd.read_parquet(HERE / f"data/own_{variant}.parquet")
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    z = np.load(HERE / f"data/tracks_{variant}.npz")
    tracks_own = {k: z[k] for k in z.files}
    d = d[d.own_dist_km.notna()].reset_index(drop=True)
    d = d.merge(R.county_land(), on="fips", how="left", validate="many_to_one")
    d_noaa = d.copy()
    d[lab.G_FC] = d[R.GEO].to_numpy()
    sp, n = realtime(d), d.storm_id.nunique()
    sc = lab.Scorer(d)
    tn = {k: v for k, v in tracks_noaa.items() if k in set(d.storm_id)}
    P = {"weather only": go(d, Z, {}, f"hm2_all{n}", (), "weather", sp),
         "ours (Monte Carlo + wind chances)": go(d, Z, tracks_own, f"hm2_{variant}_mc", R.NOW + R.CHANCE, "own", sp),
         "ours + county U-Net land measures (final)": go(d, Z, tracks_own, f"hm2_{variant}_mc", R.NOW + R.CHANCE + R.LAND, "own", sp),
         "NOAA's hurricane forecast": go(d_noaa, Z, tn, f"hm2_all{n}_noaa", (), "noaa", sp),
         "NOAA's hurricane forecast + county U-Net land measures": go(d_noaa, Z, tn, f"hm2_all{n}_noaa", R.LAND, "noaa", sp)}
    rows = []
    for k, p in P.items():
        vb, vt = sc.versus(p, P["weather only"]), sc.versus(p, P["NOAA's hurricane forecast"])
        rows.append(dict(model=k, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w), **sc.full(p),
                         **{f"vs_weather_{a}": b for a, b in vb.items()}, **{f"vs_noaa_{a}": b for a, b in vt.items()},
                         **{f"vs_noaa_land_{a}": b for a, b in sc.versus(p, P["NOAA's hurricane forecast + county U-Net land measures"]).items()}))
        print(f"{k:56s} MAE {rows[-1]['mae_w']:.2f}  hit {rows[-1]['hit_w']:.1f}  removed {rows[-1]['removed_w']:.2f}  vs weather "
              f"{vb['d_removed_w']:+.2f} [{vb['d_removed_w_lo']:+.2f}, {vb['d_removed_w_hi']:+.2f}]  vs NOAA {vt['d_removed_w']:+.2f} "
              f"[{vt['d_removed_w_lo']:+.2f}, {vt['d_removed_w_hi']:+.2f}] hit {vt['d_hit_w']:+.1f} [{vt['d_hit_w_lo']:+.1f}, {vt['d_hit_w_hi']:+.1f}]", flush=True)
    pd.DataFrame(rows).to_csv(HERE / f"results/realtime_{variant}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
