"""Does the county U-Net help the home-made pipeline?

The county U-Net (cnn/train_pretext.py) reads Sentinel-2 tiles photographed before each county's first storm and maps
land cover and tree height. cnn/land_features.py --stage tiles turns the maps into nine numbers per county (share of
trees, tree height, share of tall trees, share of buildings, built-up land near trees, ...). Here those nine numbers are
added to the outage model's inputs, in the final home-made form and in the NOAA-fed model, and scored the same way.

    .venv/bin/python homemade/land.py [variant]   -> homemade/results/land_<variant>.csv, pred_land_<variant>.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

lab = R.lab
LAND = ["tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall", "trees_near_built",
        "water_frac", "crop_frac"]
U = [f"u_{c}" for c in LAND]
TILES = ROOT / "data/processed/cnn/land_tiles.parquet"


def county_land():
    t = pd.read_parquet(TILES)
    return t[t.u_valid > 0.5].groupby("fips")[U].mean().add_prefix("land_").reset_index()


def main(variant="pictures_global_unet"):
    d, tracks_noaa, Z = lab.load("L12")
    own = pd.read_parquet(HERE / f"data/own_{variant}.parquet")
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    assert d.own_dist_km.notna().all()
    n = len(d)
    d = d.merge(county_land(), on="fips", how="left", validate="many_to_one")
    assert len(d) == n
    L = [f"land_{c}" for c in U]
    print(f"{d.storm_id.nunique()} storms, {n} pairs; pairs with land measures: {d[L[0]].notna().mean():.1%}", flush=True)
    z = np.load(HERE / f"data/tracks_{variant}.npz")
    tracks_own = {k: z[k] for k in z.files}
    d_noaa = d.copy()
    d[lab.G_FC] = d[R.GEO].to_numpy()
    sc = lab.Scorer(d)
    T, A = f"hm2_{variant}", f"hm2_all{d.storm_id.nunique()}"
    P = {"weather only": R.run(d, Z, {}, A, mode="weather"),
         "weather only + county U-Net land measures": R.run(d, Z, {}, A, L, mode="weather"),
         "ours (final)": R.run(d, Z, tracks_own, T + "_mc", R.NOW + R.CHANCE),
         "ours (final) + county U-Net land measures": R.run(d, Z, tracks_own, T + "_mc", R.NOW + R.CHANCE + L),
         "NOAA's hurricane forecast": R.run(d_noaa, Z, tracks_noaa, A + "_noaa", mode="noaa"),
         "NOAA's hurricane forecast + county U-Net land measures": R.run(d_noaa, Z, tracks_noaa, A + "_noaa", L, mode="noaa")}
    rows = []
    for k, p in P.items():
        base = P[k.split(" + county")[0]]
        vb, vt = sc.versus(p, base), sc.versus(p, P["NOAA's hurricane forecast"])
        r = dict(variant=variant, model=k, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w), **sc.full(p),
                 **{f"vs_same_without_land_{a}": b for a, b in vb.items()}, **{f"vs_noaa_{a}": b for a, b in vt.items()})
        rows.append(r)
        print(f"{k:56s} MAE {r['mae_w']:.2f}  hit {r['hit_w']:.1f}  removed {r['removed_w']:.2f}  vs same without land "
              f"{vb['d_removed_w']:+.2f} [{vb['d_removed_w_lo']:+.2f}, {vb['d_removed_w_hi']:+.2f}] hit {vb['d_hit_w']:+.1f}  "
              f"vs NOAA {vt['d_removed_w']:+.2f} [{vt['d_removed_w_lo']:+.2f}, {vt['d_removed_w_hi']:+.2f}] hit {vt['d_hit_w']:+.1f}", flush=True)
        pd.DataFrame(rows).to_csv(HERE / f"results/land_{variant}.csv", index=False)
    pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **P}).to_parquet(HERE / f"results/pred_land_{variant}.parquet", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
