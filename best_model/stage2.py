"""Stage 2 runner: nested calibration / blending / choice over a short list of candidates from the screen.

    .venv/bin/python best_model/stage2.py [table]     -> results/stage2_<table>.csv, results/pred_stage2_<table>.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as lab  # noqa: E402
import nested  # noqa: E402
from screen import SPECS  # noqa: E402

CANDS = ["headline", "logit", "logit, absolute loss", "logit + density weight ^0.25", "logit, columns 0.5",
         "fourth root", "monotone in wind", "logit, l2 10", "share, logistic loss"]
SETS = {"log + logit": [0, 1], "logit pair": [1, 2], "logit trio": [1, 2, 3], "logit five": [1, 2, 3, 4, 7],
        "all nine": list(range(9)), "logit + logistic": [1, 2, 8], "logit abs + logistic": [2, 8],
        "logit abs + fourth root + logistic": [2, 5, 8]}


def main(table="L12_pc", seeds=range(5)):
    d, tracks, Z = lab.load(table)
    sc = lab.Scorer(d)
    outs, inns = [], []
    for c in CANDS:
        t0 = time.time()
        outs.append(lab.bag(lab.loso(d, Z, tracks, SPECS[c], seeds, table)).pred.to_numpy())
        inns.append(nested.inner(d, Z, tracks, SPECS[c], 0, table))
        print(f"inner forecasts: {c} ({time.time() - t0:.0f} s)", flush=True)
    ref = outs[0]
    rows, keep = [], {"headline": ref}

    def add(name, p, **more):
        r = dict(variant=name, **sc.full(p), **sc.versus(p, ref), **more)
        rows.append(r)
        keep[name] = p
        print(f"{name:52s} hit {r['hit_w']:.1f} ({r['d_hit_w']:+.1f})  removed {r['removed_w']:.2f} ({r['d_removed_w']:+.2f} "
              f"[{r['d_removed_w_lo']:+.2f}, {r['d_removed_w_hi']:+.2f}])  eras {r['d_removed_w_1619']:+.1f}/{r['d_removed_w_2025']:+.1f}  "
              f"equal: hit {r['hit_u']:.1f} removed {r['removed_u']:.1f} ({r['d_removed_u']:+.2f})  rho {r['rho']:.3f} "
              f"bias {r['bias_w']:+.3f}  better {r['storms_better']}/46", flush=True)
        pd.DataFrame(rows).to_csv(lab.RES / f"stage2_{table}.csv", index=False)

    for j, c in enumerate(CANDS):
        add(c, outs[j])
    for wp, lab_w in ((1.0, "density"), (0.5, "sqrt density"), (0.0, "equal")):
        res, pieces = nested.apply(d, sc, inns, outs, wp)
        for j, c in enumerate(CANDS):
            ab = np.array([pieces[h][f"ab{j}"] for h in pieces])
            add(f"{c} | calibrated ({lab_w})", res[f"cal{j}"], a_med=np.median(ab[:, 0]), b_med=np.median(ab[:, 1]))
        if wp == 1.0:
            ch = pd.Series([CANDS[pieces[h]["choice"]] for h in pieces]).value_counts()
            add("chosen inside each fold", res["choose"], note="; ".join(f"{k} x{v}" for k, v in ch.items()))
        for sname, ix in SETS.items():
            r2, p2 = nested.apply(d, sc, [inns[i] for i in ix], [outs[i] for i in ix], wp)
            wmean = np.mean([p2[h]["weights"] for h in p2], axis=0)
            note = "; ".join(f"{CANDS[i]} {v:.2f}" for i, v in zip(ix, wmean))
            if wp == 1.0:
                add(f"mean of [{sname}]", r2["mean"])
            add(f"mean of [{sname}] | calibrated ({lab_w})", r2["mean_cal"])
            add(f"blend of [{sname}] ({lab_w})", r2["blend"], note=note)
            add(f"blend of [{sname}] | calibrated ({lab_w})", r2["blend_cal"], note=note)
    out = d[lab.KEY + ["y"]].reset_index(drop=True)
    for k, v in keep.items():
        out[k] = v
    out.to_parquet(lab.RES / f"pred_stage2_{table}.parquet", index=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "L12_pc")
