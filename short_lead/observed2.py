"""Phase 5, second way (PLAN.md): the observed-outage signals as XGBoost inputs (version C2).

Inputs added to the per-county-lead model (all computed at each county's issue time t_c, rules of observed.py):
    obs_S      storm surprise so far (density-weighted mean log10 ratio observed/predicted over passed counties; 0 if
               none passed). Training storms: from the NESTED predictions of the same outer fold (models that saw
               neither the held-out storm nor that training storm); held-out storm: from its outer-fold prediction.
    obs_n      number of passed counties
    obs_own    log10(own county's outage share so far + 0.001), EAGLE-I rows <= t_c - 1 h
    obs_near   log10(distance-weighted outage share of passed counties within 200 km + 0.001), missing if none
Training storms get the same replay at the same lead (only their own past-time records), so the model learns how much
these signals matter. Same XGBoost and Monte Carlo as everything else.

    .venv/bin/python short_lead/observed2.py --lead 12      (after observed.py --lead 12)
Writes results/pred_C2_L{L}.parquet (pred, pred_B, eligible ...).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "outage")]
from best_xgboost import fold  # noqa: E402
from observed import EPS, KEY, nested, signals, surprise  # noqa: E402
from run_model import features, load  # noqa: E402

OBS = ["obs_S", "obs_n", "obs_own", "obs_near"]


def _outer(d, Z, tracks, h, S_train):
    dh = d.copy()
    m = (dh.storm_id != h).to_numpy()
    dh.loc[m, "obs_S"] = S_train
    return fold(dh, Z, tracks, h)


def run(L, n_jobs=8):
    t0 = time.time()
    s, rep = signals(L)
    d, z = load(f"L{L}_pc")
    tracks = {k: z[k] for k in z.files}
    d = d.merge(s[KEY + ["n_passed", "own_obs", "near_obs", "eligible"]], on=KEY, how="left", validate="one_to_one")
    d["obs_n"] = d.n_passed.fillna(0)
    d["obs_own"] = np.log10(d.own_obs.fillna(0) + EPS)
    d["obs_near"] = np.log10(d.near_obs + EPS)
    s = s.set_index(KEY).loc[pd.MultiIndex.from_frame(d[KEY])].reset_index()
    pb = pd.read_parquet(HERE / f"results/pred_B_L{L}.parquet")
    outer_pred = {sid: g.set_index("fips").pred for sid, g in pb.groupby("storm_id")}
    d["obs_S"] = surprise(s, rep, outer_pred)                     # held-out storm's own S (outer predictions)
    nb = nested(L)
    S_train = {}
    for h, ng in nb.groupby("outer"):
        inner = {sid: g.set_index("fips").pred for sid, g in ng.groupby("storm_id")}
        S_train[h] = surprise(s[s.storm_id != h], rep, inner)
    Z = features(True) + OBS
    storms = sorted(d.storm_id.unique())
    res = Parallel(n_jobs=n_jobs)(delayed(_outer)(d, Z, tracks, h, S_train[h]) for h in storms)
    p = pd.concat(res, ignore_index=True)
    p = p.merge(pb[KEY + ["pred"]].rename(columns={"pred": "pred_B"}), on=KEY).merge(
        d[KEY + ["issued", "eligible", "n_passed", "obs_S", "own_obs"]], on=KEY)
    import observed
    tag = "" if observed.MARGIN_H == 12 else f"_m{observed.MARGIN_H}"
    p.to_parquet(HERE / f"results/pred_C2{tag}_L{L}.parquet", index=False)
    print(f"C2 L{L}: {len(Z) + 5} inputs, {time.time() - t0:.0f} s", flush=True)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, required=True)
    run(ap.parse_args().lead)
