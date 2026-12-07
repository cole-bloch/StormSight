"""Stage 1: one change at a time against the headline, each as a 5-seed average (seed noise in hit rate is 2-3 points).

    .venv/bin/python best_model/screen.py [table]      -> results/screen_<table>.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as lab  # noqa: E402

Q = lambda a: dict(objective="reg:quantileerror", quantile_alpha=a)
SPECS = {
    "headline": {},
    # target
    "logit": dict(target="logit"),
    "logit eps 1e-2": dict(target="logit", eps=1e-2),
    "logit eps 1e-4": dict(target="logit", eps=1e-4),
    "sqrt": dict(target="sqrt"),
    "fourth root": dict(target="p25"),
    "share, logistic loss": dict(target="raw", params=dict(objective="reg:logistic")),
    "share, squared loss": dict(target="raw"),
    # loss (median-type losses match the absolute-error score)
    "log, absolute loss": dict(params=dict(objective="reg:absoluteerror")),
    "logit, absolute loss": dict(target="logit", params=dict(objective="reg:absoluteerror")),
    "logit, huber": dict(target="logit", params=dict(objective="reg:pseudohubererror", huber_slope=1.0)),
    "logit, quantile 0.55": dict(target="logit", params=Q(0.55)),
    "logit, quantile 0.60": dict(target="logit", params=Q(0.60)),
    "logit, quantile 0.65": dict(target="logit", params=Q(0.65)),
    "log, quantile 0.60": dict(params=Q(0.60)),
    # weights
    "density weight ^0.25": dict(wpow=0.25),
    "density weight ^0.5": dict(wpow=0.5),
    "logit + density weight ^0.25": dict(target="logit", wpow=0.25),
    "logit + density weight ^0.5": dict(target="logit", wpow=0.5),
    # combining the simulated tracks
    "tracks: median": dict(agg="median"),
    "tracks: mean in target space": dict(agg="tmean"),
    "logit + tracks: mean in target space": dict(target="logit", agg="tmean"),
    # shape
    "monotone in wind": dict(params=dict(monotone_constraints="up")),
    "logit + monotone in wind": dict(target="logit", params=dict(monotone_constraints="up")),
    # inputs
    "+ storm-wide inputs": dict(extra=lab.STORM),
    "+ cross inputs": dict(extra=lab.CROSS),
    "+ both": dict(extra=lab.STORM + lab.CROSS),
    "logit + storm-wide inputs": dict(target="logit", extra=lab.STORM),
    "logit + cross inputs": dict(target="logit", extra=lab.CROSS),
    # capacity (with the logit target)
    "logit, depth 5": dict(target="logit", params=dict(max_depth=5)),
    "logit, depth 6": dict(target="logit", params=dict(max_depth=6)),
    "logit, 600 trees lr 0.03": dict(target="logit", params=dict(n_estimators=600, learning_rate=0.03)),
    "logit, 1000 trees lr 0.02": dict(target="logit", params=dict(n_estimators=1000, learning_rate=0.02)),
    "logit, leaf 1": dict(target="logit", params=dict(min_child_weight=1)),
    "logit, leaf 20": dict(target="logit", params=dict(min_child_weight=20)),
    "logit, columns 0.5": dict(target="logit", params=dict(colsample_bytree=0.5)),
    "logit, l2 10": dict(target="logit", params=dict(reg_lambda=10)),
    # other learners
    "histogram boosting": dict(learner="hgb"),
    "random forest": dict(learner="rf"),
    "extra trees": dict(learner="et"),
    "logit random forest": dict(learner="rf", target="logit"),
    "logit extra trees": dict(learner="et", target="logit"),
    "share random forest": dict(learner="rf", target="raw"),
}


def run(table="L12_pc", specs=SPECS, seeds=range(5), out="screen"):
    d, tracks, Z = lab.load(table)
    sc = lab.Scorer(d)
    rows, ref = [], None
    for name, spec in specs.items():
        t0 = time.time()
        ps = lab.loso(d, Z, tracks, spec, seeds, table)
        p = lab.bag(ps).pred.to_numpy()
        if name == "headline":
            ref = p
            f = lab.ROOT / "model_fixes/results/pred_best_B12.parquet"
            if table == "L12_pc" and f.exists():
                diff = np.abs(ps[0].merge(pd.read_parquet(f), on=lab.KEY, suffixes=('', '_ref')).eval('pred - pred_ref')).max()
                print(f"headline seed 0 vs pred_best_B12: max difference {diff:.1e}", flush=True)
                assert diff < 1e-9
        one = np.array([sc.point(x.pred.to_numpy()) for x in ps.values()])
        r = dict(spec=name, **sc.full(p), **sc.versus(p, ref), hit_w_seed_min=one[:, 0].min(), hit_w_seed_max=one[:, 0].max(),
                 removed_w_seed_min=one[:, 1].min(), removed_w_seed_max=one[:, 1].max(), seconds=time.time() - t0)
        rows.append(r)
        print(f"{name:38s} hit {r['hit_w']:.1f} ({r['d_hit_w']:+.1f})  removed {r['removed_w']:.2f} ({r['d_removed_w']:+.2f} "
              f"[{r['d_removed_w_lo']:+.2f}, {r['d_removed_w_hi']:+.2f}])  eras {r['d_removed_w_1619']:+.1f}/{r['d_removed_w_2025']:+.1f}  "
              f"equal: hit {r['hit_u']:.1f} removed {r['removed_u']:.1f} ({r['d_removed_u']:+.2f})  rho {r['rho']:.3f}  "
              f"bias {r['bias_w']:+.3f}  better {r['storms_better']}/46  {r['seconds']:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(lab.RES / f"{out}_{table}.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "L12_pc")
