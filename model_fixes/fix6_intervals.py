"""Fix 6: an 80% range for each county, not just one number (PLAN.md section 6, fix 6). A 36 h and C 3 h.

Two honest sources of spread, both leave-one-storm-out:
  track     the 200 simulated-track predictions of the held-out storm (copy of fold returning every track)
  model     model error measured with the TRUE track on the OTHER storms: r = log10(y+e) - log10(p_truetrack+e).
            Using true-track residuals keeps track error out of this part, so it is not counted twice.
Methods (h = held-out storm; every residual pool excludes h):
  joint       samples log10(p_track + e) + q_j(r), 200 tracks x 19 residual quantiles -> 10% and 90% quantiles
  joint-scaled  the same with residuals scaled by each county's track spread s = sd_tracks(log10 p + e):
              r -> z = r / (s0 + s) on the pool, back as z * (s0 + s), s0 = median s of the pool
  chosen      per held-out storm, joint or joint-scaled, whichever covers closer to 80% (density-weighted) on the
              other storms (each scored with pools that exclude both h and itself)
  residual-only  conformal-style: log10(mean prediction + e) + 10%/90% quantiles of the other storms' residuals of
              the mean prediction (all error in one pool, no track spread)
  track-only  10%/90% quantiles of the 200 track predictions (shows what track spread alone misses)
Scores: 80% coverage (density-weighted and unweighted; all, severe y > 0.2, 2016-19 vs 2020-25), mean width, CRPS
(M3 crps_quantiles over the 19 levels 5..95%), and state-total coverage (shares x customers per storm and state;
within a storm the residual quantile is shared by all counties of a draw: errors within a storm move together).

    .venv/bin/python model_fixes/fix6_intervals.py   -> results/fix6.csv, results/fix6_states.csv, pred_fix6_*.parquet
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (HERE, KEY, ROOT, features, load, loso_nested_from_short_lead, loso_splits, pairs, ref, run_C,
                    run_split)



def crps_quantiles(Q, qs, y):
    """Twice the mean pinball loss over the quantile levels (copied from the Milestone 3 code, M3/run_m3.py)."""
    e = y[:, None] - Q
    return 2 * np.mean(np.maximum(qs * e, (qs - 1) * e), axis=1)

E = 1e-3
QS = np.round(np.arange(0.05, 0.96, 0.05), 2)           # 19 levels, as M3
LV = np.linspace(0.025, 0.975, 19)                      # residual quantile levels used to build the mixture


def _q(x, q):
    return np.quantile(x, q, axis=1)


def interval(P, r_pool, s_pool=None, scaled=False, levels=QS):
    """P: (tracks, n) predictions of one storm; r_pool residuals of the other storms. Returns (n, len(levels))."""
    lp = np.log10(P + E)
    if scaled:
        s = lp.std(0)
        s0 = np.median(s_pool)
        z = np.quantile(r_pool / (s0 + s_pool), LV)
        X = lp.T[:, :, None] + z[None, None, :] * (s0 + s)[:, None, None]
    else:
        X = lp.T[:, :, None] + np.quantile(r_pool, LV)[None, None, :]
    X = X.reshape(len(s if scaled else lp.T), -1)
    return np.clip(10 ** _q(X, levels).T - E, 0, 1)


def coverage(lo, hi, y, w):
    c = (y >= lo) & (y <= hi)
    return np.average(c, weights=w)


def _choose_one(h, storms, P, R, Sd, y, w):
    """Density-weighted coverage on the other storms for joint and joint-scaled, pools excluding h and the storm."""
    cov = {}
    for scaled in (False, True):
        num = den = 0.0
        for s in storms:
            if s == h:
                continue
            pool = np.concatenate([R[t] for t in storms if t not in (s, h)])
            spool = np.concatenate([Sd[t] for t in storms if t not in (s, h)])
            Q = interval(P[s], pool, spool, scaled, levels=np.array([0.1, 0.9]))
            c = (y[s] >= Q[:, 0]) & (y[s] <= Q[:, 1])
            num += (c * w[s]).sum()
            den += w[s].sum()
        cov[scaled] = num / den
    return h, ("joint-scaled" if abs(cov[True] - 0.8) < abs(cov[False] - 0.8) else "joint"), cov[False], cov[True]


def run_point(v, L):
    if v == "A":
        d, tracks = load(f"L{L}")
        splits = loso_splits(d.storm_id.unique())
        pm, ex = run_split(d, features(False), tracks, splits, per_track=True)
        ptt = run_split(d, features(False), tracks, splits, truetrack=True)
    else:
        d, tracks = load(f"L{L}_pc")
        splits = loso_splits(d.storm_id.unique())
        pm, _, ex = run_C(L, splits, kw=dict(per_track=True), B_pred=ref("B", L), nested=loso_nested_from_short_lead(L),
                          tag=" per track")
        ptt, _, _ = run_C(L, splits, kw=dict(truetrack=True, train_err=True), B_pred=ref("B", L),
                          nested=loso_nested_from_short_lead(L), tag=" true track")
    P = {k: v_ for e in ex for k, v_ in e.items() if k != "train"}
    pm = pm.reset_index(drop=True)
    storms = sorted(pm.storm_id.unique())
    ptt = ptt.set_index(KEY).loc[pd.MultiIndex.from_frame(pm[KEY])].reset_index()
    w_all = pm[KEY].merge(pairs(), on=KEY, how="left").pop_density_per_km2.to_numpy(float)
    idx = {s: np.flatnonzero(pm.storm_id.to_numpy() == s) for s in storms}
    for s in storms:
        assert np.allclose(P[s].mean(0), pm.pred.to_numpy()[idx[s]], atol=1e-9)
    y_all = pm.y.to_numpy()
    R = {s: np.log10(y_all[idx[s]] + E) - np.log10(ptt.pred.to_numpy()[idx[s]] + E) for s in storms}
    Rm = {s: np.log10(y_all[idx[s]] + E) - np.log10(pm.pred.to_numpy()[idx[s]] + E) for s in storms}
    Sd = {s: np.log10(P[s] + E).std(0) for s in storms}
    y = {s: y_all[idx[s]] for s in storms}
    w = {s: w_all[idx[s]] for s in storms}
    ch = Parallel(n_jobs=8)(delayed(_choose_one)(h, storms, P, R, Sd, y, w) for h in storms)
    choice = pd.DataFrame(ch, columns=["storm_id", "method", "cov_joint_other", "cov_scaled_other"])
    cmap = choice.set_index("storm_id").method
    Q = {m: np.zeros((len(pm), len(QS))) for m in ("joint", "joint-scaled", "chosen", "residual-only", "track-only")}
    S = {}
    rng = np.random.default_rng(0)
    for h in storms:
        pool = np.concatenate([R[t] for t in storms if t != h])
        spool = np.concatenate([Sd[t] for t in storms if t != h])
        mpool = np.concatenate([Rm[t] for t in storms if t != h])
        ii = idx[h]
        Q["joint"][ii] = interval(P[h], pool, spool, False)
        Q["joint-scaled"][ii] = interval(P[h], pool, spool, True)
        Q["chosen"][ii] = Q[cmap[h]][ii]
        Q["residual-only"][ii] = np.clip(10 ** (np.log10(pm.pred.to_numpy()[ii] + E)[:, None]
                                                + np.quantile(mpool, QS)[None, :]) - E, 0, 1)
        Q["track-only"][ii] = np.quantile(P[h], QS, axis=0).T
        # joint draws for state totals: draw k uses track k and ONE residual quantile shared by the storm's counties
        u = rng.uniform(0, 1, len(P[h]))
        if cmap[h] == "joint-scaled":
            s0 = np.median(spool)
            z = np.quantile(pool / (s0 + spool), u)
            lp = np.log10(P[h] + E) + z[:, None] * (s0 + Sd[h])[None, :]
        else:
            lp = np.log10(P[h] + E) + np.quantile(pool, u)[:, None]
        S[h] = np.clip(10 ** lp - E, 0, 1)
    return pm, Q, S, choice, w_all


def score(v, L, pm, Q, S, w_all):
    meta = pm[KEY].merge(pairs(), on=KEY, how="left")
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["customers", "name"])
    st = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["state"])
    meta = meta.merge(mt, on=KEY, how="left").merge(st, on=KEY, how="left")
    y = pm.y.to_numpy()
    yr = meta.year.to_numpy()
    sev = y > 0.2
    i10, i90 = list(QS).index(0.1), list(QS).index(0.9)
    rows = []
    for m, q in Q.items():
        lo, hi = q[:, i10], q[:, i90]
        r = dict(point=f"{v}{L}", method=m)
        for sub, mk in (("all", np.ones(len(y), bool)), ("severe", sev), ("2016-19", yr <= 2019), ("2020-25", yr >= 2020),
                        ("2022-25", yr >= 2022)):
            r[f"cov_w_{sub}"] = 100 * coverage(lo[mk], hi[mk], y[mk], w_all[mk])
            r[f"cov_u_{sub}"] = 100 * coverage(lo[mk], hi[mk], y[mk], np.ones(mk.sum()))
        r["width_w"] = np.average(hi - lo, weights=w_all)
        r["width_u"] = np.mean(hi - lo)
        r["crps_u"] = crps_quantiles(q, QS, y).mean()
        r["crps_w"] = np.average(crps_quantiles(q, QS, y), weights=w_all)
        r["crps_u_2022_25"] = crps_quantiles(q[yr >= 2022], QS, y[yr >= 2022]).mean()
        rows.append(r)
    # state totals (chosen method)
    out = []
    for (sid, state), g in meta.groupby(["storm_id", "state"]):
        ii = g.index.to_numpy()
        pos = np.searchsorted(np.flatnonzero(pm.storm_id.to_numpy() == sid), ii)
        T = S[sid][:, pos] @ g.customers.to_numpy(float)
        out.append(dict(point=f"{v}{L}", storm_id=sid, name=g.name.iloc[0], state=state, n_counties=len(ii),
                        actual=float(y[ii] @ g.customers.to_numpy(float)), lo=np.quantile(T, .1), med=np.median(T),
                        hi=np.quantile(T, .9)))
    t = pd.DataFrame(out)
    t["covered"] = (t.actual >= t.lo) & (t.actual <= t.hi)
    for r in rows:
        r["state_cov"] = 100 * t.covered.mean() if r["method"] == "chosen" else np.nan
    return rows, t


def main():
    allrows, states = [], []
    for v, L in (("A", 36), ("C", 3)):
        pm, Q, S, choice, w_all = run_point(v, L)
        choice.to_csv(HERE / f"results/fix6_choice_{v}{L}.csv", index=False)
        out = pm[KEY + ["y", "pred"]].copy()
        for m, q in Q.items():
            out[f"{m}_lo"], out[f"{m}_hi"] = q[:, 1], q[:, -2]
        out.to_parquet(HERE / f"results/pred_fix6_{v}{L}.parquet", index=False)
        rows, t = score(v, L, pm, Q, S, w_all)
        allrows += rows
        states.append(t)
        print(pd.DataFrame(rows)[["point", "method", "cov_w_all", "cov_u_all", "cov_w_severe", "cov_w_2016-19",
                                  "cov_w_2020-25", "width_w", "crps_u", "state_cov"]].round(3).to_string(index=False),
              flush=True)
        print(f"chosen per storm: {choice.method.value_counts().to_dict()}", flush=True)
        pd.DataFrame(allrows).to_csv(HERE / "results/fix6.csv", index=False)
        pd.concat(states).to_csv(HERE / "results/fix6_states.csv", index=False)


if __name__ == "__main__":
    main()
