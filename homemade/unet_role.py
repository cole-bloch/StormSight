"""Does the U-Net's wind zone, carried along our forecast path, help the outage model?
Rows (all Monte Carlo, our storm-now inputs, nothing from NHC):
    forecast-radius wind chances      the pipeline as fixed (radii from our forecast trees)
    U-Net wind chances                the same chances computed with the U-Net's 34 / 50 / 64 kt zones instead
    both
    .venv/bin/python homemade/unet_role.py [variant]   -> homemade/results/unet_role_<variant>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

lab = R.lab
UCH = ["o_u34", "o_u50", "o_u64"]


def main(variant="pictures_global_unet"):
    d, tracks_noaa, Z = lab.load("L12")
    own = pd.read_parquet(HERE / f"data/own_{variant}.parquet")
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    z = np.load(HERE / f"data/tracks_{variant}.npz")
    tracks_own = {k: z[k] for k in z.files}
    d = d[d.own_dist_km.notna()].reset_index(drop=True)
    d_noaa = d.copy()
    d[lab.G_FC] = d[R.GEO].to_numpy()
    n, T = d.storm_id.nunique(), f"hm2_{variant}_mc"
    sc = lab.Scorer(d)
    P = {"no wind chances": R.run(d, Z, tracks_own, T, R.NOW),
         "forecast-radius wind chances (pipeline as fixed)": R.run(d, Z, tracks_own, T, R.NOW + R.CHANCE),
         "U-Net wind chances": R.run(d, Z, tracks_own, T, R.NOW + ["o_spread_km"] + UCH),
         "both": R.run(d, Z, tracks_own, T, R.NOW + R.CHANCE + UCH),
         "NOAA's hurricane forecast": R.run(d_noaa, Z, {k: v for k, v in tracks_noaa.items() if k in set(d.storm_id)}, f"hm2_all{n}_noaa", mode="noaa")}
    rows = []
    for k, p in P.items():
        vb, vt = sc.versus(p, P["no wind chances"]), sc.versus(p, P["NOAA's hurricane forecast"])
        rows.append(dict(model=k, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w), mae_u=100 * np.abs(p - sc.y).mean(), **sc.full(p),
                         **{f"vs_none_{a}": b for a, b in vb.items()}, **{f"vs_noaa_{a}": b for a, b in vt.items()}))
        print(f"{k:50s} MAE {rows[-1]['mae_w']:.2f} (equal {rows[-1]['mae_u']:.2f})  hit {rows[-1]['hit_w']:.1f}  removed {rows[-1]['removed_w']:.2f}  "
              f"vs none {vb['d_removed_w']:+.2f} [{vb['d_removed_w_lo']:+.2f}, {vb['d_removed_w_hi']:+.2f}] hit {vb['d_hit_w']:+.1f}  "
              f"vs NOAA {vt['d_removed_w']:+.2f} [{vt['d_removed_w_lo']:+.2f}, {vt['d_removed_w_hi']:+.2f}] hit {vt['d_hit_w']:+.1f} "
              f"[{vt['d_hit_w_lo']:+.1f}, {vt['d_hit_w_hi']:+.1f}] better {vt['storms_better']}", flush=True)
    pd.DataFrame(rows).to_csv(HERE / f"results/unet_role_{variant}.csv", index=False)
    pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **P}).to_parquet(HERE / f"results/pred_unet_role_{variant}.parquet", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
