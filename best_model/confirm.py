"""Confirm the finalists (fixed after the 12 h screens) on tables and splits that were not used to pick them.

    .venv/bin/python best_model/confirm.py      -> results/confirm.csv, results/pred_final_<table>.parquet
A finalist is the plain average of its members' forecasts; each member is itself the average of 5 seeds.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as lab  # noqa: E402
from finalists import FINAL  # noqa: E402

sys.path.insert(0, str(lab.ROOT / "model_fixes"))
import common  # noqa: E402

TABLES = ["L12_pc", "L6_pc", "L3_pc", "L24_pc", "L36_pc", "L12", "outage"]


def realtime(d):
    mt = pd.read_parquet(lab.ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "year", "landfall_time"])
    st = mt.groupby("storm_id").agg(year=("year", "first"), lf=("landfall_time", "first"))
    st = st.loc[sorted(d.storm_id.unique())]
    out = []
    for h, r in st.iterrows():
        drop = set(st[(st.year == r.year) & (st.index != h) & (st.lf > r.lf)].index)
        out.append(([h], sorted(set(st.index) - drop - {h})))
    return out


def preds(d, Z, tracks, table, splits=None, tag=""):
    memo, out = {}, {}
    for name, members in FINAL.items():
        ps = []
        for spec in members:
            k = lab.key(spec, table)
            if k not in memo:
                memo[k] = lab.bag(lab.loso(d, Z, tracks, spec, range(5), table, splits, tag)).pred.to_numpy()
            ps.append(memo[k])
        out[name] = np.mean(ps, axis=0)
    return out


def score(rows, sc, out, check, table):
    ref = out["headline"]
    for name, p in out.items():
        r = dict(table=table, check=check, model=name, **sc.full(p), **sc.versus(p, ref))
        rows.append(r)
        print(f"{table:7s} {check:10s} {name:34s} hit {r['hit_w']:.1f} ({r['d_hit_w']:+.1f})  removed {r['removed_w']:.2f} "
              f"({r['d_removed_w']:+.2f} [{r['d_removed_w_lo']:+.2f}, {r['d_removed_w_hi']:+.2f}])  eras "
              f"{r['d_removed_w_1619']:+.1f}/{r['d_removed_w_2025']:+.1f}  equal removed {r['removed_u']:.1f} "
              f"({r['d_removed_u']:+.2f})  bias {r['bias_w']:+.3f}  better {r['storms_better']}", flush=True)
    pd.DataFrame(rows).to_csv(lab.RES / "confirm.csv", index=False)


def main(tables=TABLES):
    rows = []
    for table in tables:
        d, tracks, Z = lab.load(table)
        d = d.reset_index(drop=True)
        out = preds(d, Z, tracks, table)
        score(rows, lab.Scorer(d), out, "LOSO", table)
        pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **out}).to_parquet(lab.RES / f"pred_final_{table}.parquet", index=False)
        if table in ("L12_pc", "L12"):
            score(rows, lab.Scorer(d), preds(d, Z, tracks, table, realtime(d), "_rt"), "real-time", table)
            sp = common.forward_split(d)
            fw = preds(d, Z, tracks, table, sp, "_fw")
            keep = d.storm_id.isin(set(sp[0][0])).to_numpy()
            score(rows, lab.Scorer(d[keep].reset_index(drop=True)), {k: v[keep] for k, v in fw.items()}, "forward", table)


if __name__ == "__main__":
    main(sys.argv[1:] or TABLES)
