"""Leak checks for the home-made pipeline (homemade/run.py, "our path, single forecast").

    1. another storm's path   each storm is forecast with the path of a different storm (fixed shuffle). If the score
                              stays high, the gain does not come from the path and something is leaking.
    2. shuffled counties      our own path inputs, shuffled among the counties of the same storm. Keeps storm-level
                              information, destroys where the storm goes.
    3. true track (not a forecast)   the held-out storm's real track: an upper bound. Ours should not beat it clearly.
    4. inputs listed          every input column of the "ours" model, to read by eye.
    .venv/bin/python homemade/leakcheck.py [variant]   -> homemade/results/leakcheck_<variant>.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build as B  # noqa: E402
import run as R  # noqa: E402

lab = R.lab


def main(variant="pictures_global_unet"):
    d, _, Z = lab.load("L12")
    own = pd.read_parquet(HERE / f"data/own_{variant}.parquet")
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    d = d[d.own_dist_km.notna()].reset_index(drop=True)
    mt = pd.read_parquet(B.op.PROC / "modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy"])
    d = d.merge(mt, on=["storm_id", "fips"], how="left", validate="one_to_one")
    pts = pd.read_pickle(HERE / f"data/points_{variant}.pkl")
    storms = np.array(sorted(d.storm_id.unique()))
    rng = np.random.default_rng(0)
    perm = rng.permutation(storms)
    donor = dict(zip(perm, np.roll(perm, -1)))
    real = d[R.GEO].to_numpy()
    other, shuf = np.empty_like(real), np.empty_like(real)
    for s in storms:
        m = (d.storm_id == s).to_numpy()
        q = pts[donor[s]]
        other[m] = B.geometry(d.loc[m, ["cx", "cy"]].to_numpy(), np.c_[B.TO_M.transform(q["lon"], q["lat"])], q["vmax"], q["T"])
        shuf[m] = real[m][rng.permutation(m.sum())]
    now = d[R.NOW].to_numpy()
    now_other = np.vstack([d.loc[d.storm_id == donor[s], R.NOW].iloc[0].to_numpy() for s in d.storm_id])
    sc = lab.Scorer(d)
    T = f"hm2_{variant}"
    spec0 = dict(R.FOUR[0], drop=[c for c in R.NHC if c in Z], extra=R.NOW)
    print("inputs of the 'ours' model:", lab.inputs(Z, spec0) + lab.G, flush=True)

    def go(geo, tag, nowv=now):
        x = d.copy()
        x[lab.G_FC], x[R.NOW] = geo, nowv
        return R.run(x, Z, {}, T + tag, R.NOW)
    P = {"weather only": R.run(d, Z, {}, f"hm2_all{d.storm_id.nunique()}", mode="weather"),
         "our path, single forecast": go(real, "_single"),
         "check 1: another storm's path": go(other, "_other", now_other),
         "check 2: our path shuffled among the storm's counties": go(shuf, "_shuf"),
         "check 3: the true track (not a forecast)": go(d[lab.G_BT].to_numpy(), "_truth")}
    rows = []
    for k, p in P.items():
        v = sc.versus(p, P["weather only"])
        rows.append(dict(model=k, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w), **sc.full(p), **v))
        r = rows[-1]
        print(f"{k:56s} MAE {r['mae_w']:.2f}  hit {r['hit_w']:.1f}  removed {r['removed_w']:.2f}  vs weather {v['d_removed_w']:+.2f} "
              f"[{v['d_removed_w_lo']:+.2f}, {v['d_removed_w_hi']:+.2f}]  hit {v['d_hit_w']:+.1f}", flush=True)
    pd.DataFrame(rows).to_csv(HERE / f"results/leakcheck2_{variant}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
