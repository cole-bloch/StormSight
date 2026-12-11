"""Why the simple update fails (diagnostic, in-sample, all 46 storms with their outer predictions; not a result).
For the fair-set pairs with passed counties: best beta (k = 0) under different losses, and storm-level r.

    .venv/bin/python storm_surprise/why.py > storm_surprise/results/why.txt
"""
import numpy as np
import pandas as pd

from harness import EPS, Lead, SCOLS

BET = np.round(np.arange(-1.0, 1.51, 0.1), 2)
print("in-sample best beta (update log10(pred) += beta * S, k = 0) on E_L pairs with passed counties")
print("lead  S    | dens-wtd MAE  unwtd MAE  unwtd log-MAE | storm-level r(S, log err): unwtd  dens-wtd | "
      "mean log10 err of B (dens-wtd)")
for L in (24, 12, 6):
    ld = Lead(L)
    m = ld.En
    y, p, w, sid = ld.pb.y.to_numpy()[m], ld.pb.pred.to_numpy()[m], ld.w[m], ld.pb.storm_id.to_numpy()[m]
    S = ld.pair_sur("")[m]
    le = np.log10(y + EPS) - np.log10(p + EPS)
    for name in ("S0", "S1", "S2"):
        s = S[:, SCOLS.index(name)]
        pr = np.clip(10 ** (np.log10(p + EPS)[None] + BET[:, None] * s[None]) - EPS, 0, 1)
        b1 = BET[np.argmin((np.abs(pr - y) * w).sum(1))]
        b2 = BET[np.argmin(np.abs(pr - y).sum(1))]
        b3 = BET[np.argmin(np.abs(np.log10(pr + EPS) - np.log10(y + EPS)).sum(1))]
        f = pd.DataFrame({"sid": sid, "err": le, "s": s, "w": w})
        g = f.groupby("sid").agg(err=("err", "mean"), s=("s", "mean"))
        gw = f.groupby("sid").apply(lambda x: pd.Series({"err": np.average(x.err, weights=x.w),
                                                         "s": np.average(x.s, weights=x.w)}), include_groups=False)
        print(f"{L:>3}h {name} | {b1:+12.1f} {b2:+10.1f} {b3:+14.1f} | {np.corrcoef(g.s, g.err)[0, 1]:+30.2f} "
              f"{np.corrcoef(gw.s, gw.err)[0, 1]:+8.2f} | {np.average(le, weights=w):+.2f}")
