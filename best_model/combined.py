"""One model with both sources: NOAA's forecasts (gusts, track, wind probabilities) and the U-Net's storm outlines.

The recommended model (average of four, finalists.py) with the U-Net inputs of unet_features/uf.py added to every
member. Compared with the same model on NOAA inputs only, with a placebo (another storm's outlines), and with the
old headline.
    .venv/bin/python best_model/combined.py [tables]   -> results/combined.csv, results/pred_combined_<table>.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as lab  # noqa: E402
from confirm import realtime  # noqa: E402
from finalists import FINAL  # noqa: E402

sys.path.insert(0, str(lab.ROOT / "unet_features"))
import uf  # noqa: E402

PRED_DIR = lab.ROOT / "data/processed/boundary/pred_v4"
FOUR = FINAL["mean of four"]


def member(spec, extra=(), drop=()):
    s = dict(spec)
    if extra:
        s["extra"] = list(extra)
    if drop:
        s["drop"] = list(drop)
    return s


def run(d, Z, tracks, table, extra=(), drop=(), splits=None, tag=""):
    return np.mean([lab.bag(lab.loso(d, Z, tracks, member(s, extra, drop), range(5), table, splits, tag)).pred.to_numpy()
                    for s in FOUR], axis=0)


def main(tables=("L12_pc", "L6_pc", "L12")):
    rows = []
    for table in tables:
        d, tracks, Z = lab.load(table)
        d = d.reset_index(drop=True)
        o, _ = uf.build(d, PRED_DIR if PRED_DIR.exists() else None)
        d = pd.concat([d, o[[c for c in o if c not in d]]], axis=1)
        maps = [c for c in uf.MAPS if c in d and d[c].notna().any()]
        dp = d.copy()
        dp[uf.UNET] = d[[c + "_pl" for c in uf.UNET]].to_numpy()
        sc = lab.Scorer(d)
        P = {"old headline (NOAA only, log target)": lab.bag(lab.loso(d, Z, tracks, {}, range(5), table)).pred.to_numpy(),
             "NOAA only (average of four)": run(d, Z, tracks, table),
             "COMBINED: NOAA + U-Net outlines (11)": run(d, Z, tracks, table, uf.UNET),
             "NOAA + U-Net storm state only (7)": run(d, Z, tracks, table, uf.STATE),
             "placebo: NOAA + another storm's outlines": run(dp, Z, tracks, table, uf.UNET, tag="_pl")}
        if maps:
            P["COMBINED + U-Net map at the county (14)"] = run(d, Z, tracks, table, uf.UNET + maps)
            P["U-Net replaces NHC's storm-now inputs"] = run(d, Z, tracks, table, uf.UNET + maps, drop=uf.NHC_NOW)
        else:
            P["U-Net replaces NHC's storm-now inputs"] = run(d, Z, tracks, table, uf.UNET, drop=uf.NHC_NOW)
        ref = P["NOAA only (average of four)"]

        def add(name, p, check, sc=sc, ref=ref, head=None):
            head = P["old headline (NOAA only, log target)"] if head is None else head
            v, vh = sc.versus(p, ref), sc.versus(p, head)
            r = dict(table=table, check=check, model=name, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w),
                     mae_u=100 * np.abs(p - sc.y).mean(), **sc.full(p), **v,
                     vs_head=vh["d_removed_w"], vs_head_lo=vh["d_removed_w_lo"], vs_head_hi=vh["d_removed_w_hi"],
                     vs_head_hit=vh["d_hit_w"])
            rows.append(r)
            print(f"{table:7s} {check:9s} {name:42s} MAE {r['mae_w']:.2f} pts (equal {r['mae_u']:.2f})  hit {r['hit_w']:.1f} "
                  f"({r['d_hit_w']:+.1f})  removed {r['removed_w']:.2f}  vs NOAA-only {r['d_removed_w']:+.2f} "
                  f"[{r['d_removed_w_lo']:+.2f}, {r['d_removed_w_hi']:+.2f}]  vs headline {r['vs_head']:+.2f} "
                  f"[{r['vs_head_lo']:+.2f}, {r['vs_head_hi']:+.2f}]  eras {r['d_removed_w_1619']:+.1f}/{r['d_removed_w_2025']:+.1f} "
                  f"better {r['storms_better']}", flush=True)
            pd.DataFrame(rows).to_csv(lab.RES / "combined.csv", index=False)

        naive = 100 * np.average(np.abs(sc.naive - sc.y), weights=sc.w)
        print(f"{table}: simple guess MAE {naive:.2f} pts (density-weighted), {100 * np.abs(sc.naive - sc.y).mean():.2f} equal", flush=True)
        for k, p in P.items():
            add(k, p, "LOSO")
        pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **P}).to_parquet(lab.RES / f"pred_combined_{table}.parquet", index=False)
        if table == "L12_pc":
            sp = realtime(d)
            rt_ref = run(d, Z, tracks, table, splits=sp, tag="_rt")
            rt_head = lab.bag(lab.loso(d, Z, tracks, {}, range(5), table, sp, "_rt")).pred.to_numpy()
            add("NOAA only (average of four)", rt_ref, "real-time", ref=rt_ref, head=rt_head)
            add("COMBINED: NOAA + U-Net outlines (11)", run(d, Z, tracks, table, uf.UNET, splits=sp, tag="_rt"), "real-time",
                ref=rt_ref, head=rt_head)


if __name__ == "__main__":
    main(sys.argv[1:] or ("L12_pc", "L6_pc", "L12"))
