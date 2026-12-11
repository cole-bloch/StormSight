"""Stage 1 of the pipeline on any readings: forecast cases and storm-forecast trees (homemade/paths.py, variant
pictures_global_unet only). Own process, because satellite/common.py and model_fixes/common.py share a module name.

    .venv/bin/python joint_training/trees.py SRC   reads SRC/readings.parquet (+ SRC/ufeat_hard.parquet)
                                                   -> SRC/cases.parquet, SRC/paths.parquet
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "satellite"), str(ROOT / "homemade")]
import forecast as F  # noqa: E402
from common import hurdat  # noqa: E402  (satellite/common.py)
import paths as HP  # noqa: E402

VARIANT, S_GROUPS = "pictures_global_unet", "SGU"
LEADS = HP.LEADS


def cases(readings, out, n_jobs=8):
    """One row per (storm, reading time, lead): our reading, the weather models, the HURDAT2 answer. Cached in `out`."""
    out = Path(out)
    if out.exists():
        return pd.read_parquet(out)
    hd = hurdat()
    rows = Parallel(n_jobs=n_jobs)(delayed(HP.storm)(sid, hd[hd.storm_id == sid], g) for sid, g in readings.groupby("storm_id"))
    d = pd.DataFrame([r for part in rows for r in part])
    d.to_parquet(out, index=False)
    return d


def forecasts(c, ufeat, out):
    """Trees for every lead, 10 folds by storm (as homemade/paths.py, variant pictures_global_unet). Cached in `out`."""
    out = Path(out)
    if out.exists():
        return pd.read_parquet(out)
    d = c.merge(ufeat, on=["storm_id", "time"], how="left") if ufeat is not None else c
    storms = np.sort(d.storm_id.unique())
    fold_of = pd.Series(np.random.default_rng(0).permutation(len(storms)) % F.FOLDS, storms)
    res = []
    F.GLOBAL = HP.ALL_GLOBAL
    for L in LEADS:
        F.LEAD = L
        g = d[d.lead == L].reset_index(drop=True).dropna(axis=1, how="all")
        cc = [x for x in g if x.startswith("c_")]
        fold = fold_of[g.storm_id].to_numpy()
        base = g[["storm_id", "time", "lead", "s_lat", "s_lon", "s_vmax", "s_mslp", "y_lat", "y_lon", "y_vmax"]]
        gg = g.drop(columns=cc)
        feats = F.features(gg, S_GROUPS)[2]
        bad = [x for x in feats if x.startswith(("y_", "now_", "noaa_", "t_")) or x.split("_")[0] in F.HURR]
        assert not bad, bad
        p = F.forecast(gg, S_GROUPS, fold)
        e = F.km(g, p.lat, p.lon)
        print(f"  lead {L:2d} h: {len(g)} cases, position error mean {e.mean():.1f} km, wind {np.abs(p.vmax - g.y_vmax).mean():.1f} kt", flush=True)
        res.append(pd.concat([base, p], axis=1).assign(variant=VARIANT))
    p = pd.concat(res, ignore_index=True)
    p.to_parquet(out, index=False)
    return p



if __name__ == "__main__":
    src = Path(sys.argv[1])
    t0 = time.time()
    rd = pd.read_parquet(src / "readings.parquet")
    rd["time"] = pd.to_datetime(rd.time)
    rd = rd[["storm_id", "time", "seeded", "lost", "lat", "lon", "vmax_kt", "mslp_mb"] + [c for c in rd if c.startswith("r") and "_" in c]]
    uf = None
    if (src / "ufeat_hard.parquet").exists():
        uf = pd.read_parquet(src / "ufeat_hard.parquet")
        uf["time"] = pd.to_datetime(uf.time)
    c = cases(rd, src / "cases.parquet")
    print(f"cases: {len(c)} rows, {time.time() - t0:.0f} s", flush=True)
    forecasts(c, uf, src / "paths.parquet")
    print(f"trees done, {time.time() - t0:.0f} s", flush=True)
