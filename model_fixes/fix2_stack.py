"""Fix 2: one model for all lead times (PLAN.md section 6, fix 2).

2a  training rows of all 9 version-A tables stacked (45 storms x 9 leads); rc_lead_h is already an input. The
    held-out storm is predicted at each lead with that lead's table and 200 tracks; it is absent from every lead's
    training rows (asserted).
2b  the 9 version-A AND the 9 version-B tables stacked, version-B inputs (rc_notice_h; NaN on the version-A rows);
    predicts version B (and A) at every lead.
C   version C stacked over the 4 per-county leads that have the observed-outage replay (24/12/6/3 h); the observed
    inputs are the short_lead ones (surprise from the per-lead models: outer for the held-out storm, nested for
    training storms).
Same XGBoost settings, seed, true-track training and 200-track Monte Carlo as everything else.

    .venv/bin/python model_fixes/fix2_stack.py      -> results/fix2.csv, results/pred_fix2*.parquet
"""
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

from common import (HERE, KEY, LEADS, OBS, evaluate, features, load, loso_nested_from_short_lead, loso_splits,
                    obs_table, ref, save_rows, show)
import best_xgboost as bx  # noqa: E402
from observed import surprise  # noqa: E402

N_JOBS = 8
G, G_BT, G_FC, EPS = bx.G, bx.G_BT, bx.G_FC, bx.EPS


def _predict(m, te, Z, trk):
    if trk is not None:
        n = len(trk)
        big = pd.concat([te[Z]] * n, ignore_index=True)
        big[G] = trk.reshape(-1, 5)
        return np.clip(10 ** m.predict(big[Z + G]) - EPS, 0, 1).reshape(n, -1).mean(0)
    return np.clip(10 ** m.predict(te[Z].join(te[G_FC].set_axis(G, axis=1))[Z + G]) - EPS, 0, 1)


def _one(X, y, sid, Z, held, tests):
    """X: (rows, Z + G) training matrix of ALL storms (memmapped), sid its storm ids; tests: key -> (rows, tracks)."""
    m = sid != held
    assert not (sid[m] == held).any()
    mod = xgb.XGBRegressor(**bx.XGB_PARAMS, random_state=0).fit(pd.DataFrame(X[m], columns=Z + G), y[m])
    out = []
    for key, (te, trk) in tests.items():
        out.append(pd.DataFrame({"table": key, "storm_id": held, "fips": te.fips.values, "y": te.y.values,
                                 "pred": _predict(mod, te, Z, trk)}))
    return pd.concat(out, ignore_index=True)


def matrix(dtrain, Z):
    X = dtrain[Z].join(dtrain[G_BT].set_axis(G, axis=1))[Z + G].to_numpy(np.float64)
    return X, np.log10(dtrain.y.to_numpy() + EPS), dtrain.storm_id.to_numpy()


def run_stacked(tables, dtrain, Z, storms):
    X, y, sid = matrix(dtrain, Z)

    def tests(h):
        return {k: (d[d.storm_id == h], tr.get(h)) for k, (d, tr) in tables.items()}

    return pd.concat(Parallel(n_jobs=N_JOBS, max_nbytes="1M")(delayed(_one)(X, y, sid, Z, h, tests(h)) for h in storms),
                     ignore_index=True)


def stack(tables, notice_nan_for_A=False):
    parts = []
    for nm, (d, _) in tables.items():
        if notice_nan_for_A and not nm.endswith("_pc"):
            d = d.assign(rc_notice_h=np.nan)
        parts.append(d)
    cols = sorted(set.intersection(*[set(p.columns) for p in parts]))
    return pd.concat([p[cols] for p in parts], ignore_index=True)


def _cone(X, y, sid, Z, held, tests):
    return _one(X, y, sid, Z, held, tests)


def main():
    t0 = time.time()
    rows = []
    A = {f"L{L}": load(f"L{L}") for L in LEADS}
    B = {f"L{L}_pc": load(f"L{L}_pc") for L in LEADS}
    storms = sorted(A["L36"][0].storm_id.unique())

    pa = run_stacked(A, stack(A), features(False), storms)
    pa.to_parquet(HERE / "results/pred_fix2a.parquet", index=False)
    print(f"2a done {time.time() - t0:.0f} s", flush=True)
    pb = run_stacked({**A, **B}, stack({**A, **B}, notice_nan_for_A=True), features(True), storms)
    pb.to_parquet(HERE / "results/pred_fix2b.parquet", index=False)
    print(f"2b done {time.time() - t0:.0f} s", flush=True)
    for L in LEADS:
        for lab, p, key, v in (("2a", pa, f"L{L}", "A"), ("2b", pb, f"L{L}", "A"), ("2b", pb, f"L{L}_pc", "B")):
            q = p[p.table == key]
            r = evaluate(q, ref(v, L), f"{lab} {v} {L} h", n_boot=1000 if L in (36, 3) else 300)
            r.update(variant=lab, version=v, lead=L)
            rows.append(r)
            print(show(r), flush=True)
        save_rows(rows, "fix2")

    # C stacked over the 4 per-county leads with the observed replay. The training storms' surprise differs per
    # outer fold (nested predictions), so the training matrix is rebuilt per fold (only obs_S changes).
    CL = [24, 12, 6, 3]
    tabs, nests = {}, {}
    for L in CL:
        d, tracks = load(f"L{L}_pc")
        d, s, rep = obs_table(L, d)
        outer = {sid: g.set_index("fips").pred for sid, g in ref("B", L).groupby("storm_id")}
        d["obs_S"] = surprise(s, rep, outer)
        tabs[L] = (d, tracks, s, rep)
        nests[L] = loso_nested_from_short_lead(L)
    Z = features(True) + OBS
    base = pd.concat([tabs[L][0] for L in CL], ignore_index=True)
    X0, y0, sid0 = matrix(base, Z)
    jS = Z.index("obs_S")
    offs = np.cumsum([0] + [len(tabs[L][0]) for L in CL])
    res = []
    for i, h in enumerate(storms):
        X = X0.copy()
        for j, L in enumerate(CL):
            d, _, s, rep = tabs[L]
            ng = nests[L][nests[L].split == i]
            inner = {sid: g.set_index("fips").pred for sid, g in ng.groupby("storm_id")}
            m = (d.storm_id != h).to_numpy()
            col = d.obs_S.to_numpy().copy()
            col[m] = surprise(s[m], rep, inner)
            X[offs[j]:offs[j + 1], jS] = col
        tests = {f"L{L}": (tabs[L][0][tabs[L][0].storm_id == h], tabs[L][1].get(h)) for L in CL}
        res.append(delayed(_cone)(X, y0, sid0, Z, h, tests))
    pc = pd.concat(Parallel(n_jobs=N_JOBS, max_nbytes="1M")(res), ignore_index=True)
    pc.to_parquet(HERE / "results/pred_fix2c.parquet", index=False)
    for L in CL:
        r = evaluate(pc[pc.table == f"L{L}"], ref("C", L), f"2 stacked C {L} h", n_boot=1000 if L == 3 else 300)
        r.update(variant="2 stacked C", version="C", lead=L)
        rows.append(r)
        print(show(r), flush=True)
    save_rows(rows, "fix2")
    print(f"fix 2 done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
