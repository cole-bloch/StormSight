"""Follow-up to the add and swap tests (not in PLAN.md): is the hit-rate change bigger than seed noise?

The stability check (pcs/) found that the headline's hit rate moves by a few points when only XGBoost's random seed
changes, while error removed barely moves. The plan's keep rule uses hit rate from one seed, so this reruns FULL, ADD,
ADD-STATE, DROP and SWAP with seeds 0-9 (seed 0 = the plan's run) and reports each variant's change against FULL
seed by seed, and for the average of the ten models' forecasts.

    .venv/bin/python unet_features/seeds.py     -> results/seeds.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402
from uf import NHC_NOW, STATE, UNET  # noqa: E402
from common import S, evaluate  # noqa: E402

import importlib.util  # noqa: E402

sp = importlib.util.spec_from_file_location("pcs_run", R.ROOT / "pcs/run.py")
P = importlib.util.module_from_spec(sp)
sp.loader.exec_module(P)

SEEDS = range(10)


def main():
    d, tracks, Z, _, _ = R.table("L12_pc")
    ZD = [c for c in Z if c not in NHC_NOW]
    sets = {"FULL": Z, "ADD": Z + UNET, "ADD-STATE": Z + STATE, "DROP": ZD, "SWAP": ZD + UNET}
    pred = {k: [P.run(d, z, tracks, P.make_xgb(s))[0] for s in SEEDS] for k, z in sets.items()}
    same = np.abs(pred["FULL"][0].pred.to_numpy() - pd.read_parquet(R.RES / "pred_FULL.parquet").pred.to_numpy()).max()
    print(f"seed 0 FULL vs the plan's FULL: max absolute difference {same:.1e}")
    rows = []
    for k in sets:
        for s in SEEDS:
            m = S.metrics(S.attach(pred[k][s]))
            f = S.metrics(S.attach(pred["FULL"][s]))
            rows.append(dict(variant=k, seed=s, hit_w=m["hit_w"], removed_w=m["removed_w"],
                             d_hit_w=m["hit_w"] - f["hit_w"], d_removed_w=m["removed_w"] - f["removed_w"]))
    avg = {k: v[0].assign(pred=np.mean([x.pred.to_numpy() for x in v], axis=0)) for k, v in pred.items()}
    for k in sets:
        r = evaluate(avg[k], avg["FULL"], f"{k}, average of 10 seeds")
        rows.append(dict(variant=k, seed="average of 10 models", hit_w=r["hit_w"], removed_w=r["removed_w"],
                         d_hit_w=r["d_hit_w"], d_removed_w=r["d_removed_w"], d_hit_w_lo=r["d_hit_w_lo"],
                         d_hit_w_hi=r["d_hit_w_hi"], d_removed_w_lo=r["d_removed_w_lo"], d_removed_w_hi=r["d_removed_w_hi"]))
    out = pd.DataFrame(rows)
    out.to_csv(R.RES / "seeds.csv", index=False)
    one = out[out.seed.astype(str).str.len() < 3]
    g = one.groupby("variant", sort=False)
    print(g[["hit_w", "removed_w", "d_hit_w", "d_removed_w"]].agg(["mean", "min", "max"]).round(2).to_string())
    print((one.assign(up=one.d_hit_w > 0, up_r=one.d_removed_w > 0).groupby("variant", sort=False)[["up", "up_r"]].sum()).to_string())
    print(out[out.seed.astype(str).str.len() > 3].round(2).to_string())


if __name__ == "__main__":
    main()
