"""Stage 2: recalibration, blending and model choice, all decided INSIDE each leave-one-storm-out fold.

For the storm being predicted, nothing below ever sees that storm: the 45 training storms are split into 9 groups,
each candidate predicts every group from the other 8 (out-of-fold forecasts made the same way as real forecasts,
200 simulated tracks), and those forecasts are used to
    calibrate   fit share' = sigmoid(a + b * logit(share)) by the density-weighted absolute error
    blend       non-negative weights over the candidates (sum 1), same loss
    choose      pick the single candidate with the lowest loss
The fitted map / weights / choice are then applied to the held-out storm's forecasts.

    from nested import inner, apply
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as lab  # noqa: E402

K_INNER = 9
CL = 1e-4


def inner_groups(storms, held):
    """The 45 training storms in 9 fixed groups of 5 (a shuffle that depends only on the held-out storm)."""
    tr = [s for s in storms if s != held]
    rng = np.random.default_rng(storms.index(held))
    tr = list(rng.permutation(tr))
    return [tr[i::K_INNER] for i in range(K_INNER)]


def inner(d, Z, tracks, spec, seed=0, table="L12_pc"):
    """Out-of-fold forecasts of the training storms for every held-out storm: frame held, storm_id, fips, pred."""
    f = lab.CACHE / f"{lab.key(spec, table)}_inner_s{seed}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    storms = sorted(d.storm_id.unique())
    jobs = [(h, g, [s for s in storms if s != h and s not in g]) for h in storms for g in inner_groups(storms, h)]
    res = Parallel(n_jobs=lab.N_JOBS)(delayed(lab.one)(d, Z, tracks, list(g), tr, spec, seed) for h, g, tr in jobs)
    out = pd.concat([r.assign(held=h) for r, (h, g, tr) in zip(res, jobs)], ignore_index=True)
    out.to_parquet(f, index=False)
    return out


def _logit(p):
    p = np.clip(p, CL, 1 - CL)
    return np.log(p / (1 - p))


def cal_apply(p, ab):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * _logit(p))))


def cal_fit(p, y, w):
    lp = _logit(p)
    loss = lambda ab: np.sum(w * np.abs(1 / (1 + np.exp(-(ab[0] + ab[1] * lp))) - y))
    r = minimize(loss, [0.0, 1.0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10, maxiter=400))
    return r.x


def blend_fit(P, y, w):
    """P: [n, m] forecasts. Non-negative weights summing to 1 that minimise the weighted absolute error."""
    m = P.shape[1]
    if m == 1:
        return np.ones(1)
    def loss(z):
        v = np.exp(z - z.max())
        v /= v.sum()
        return np.sum(w * np.abs(P @ v - y))
    best = None
    for start in [np.zeros(m)] + [np.eye(m)[j] * 3 for j in range(m)]:
        r = minimize(loss, start, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-10, maxiter=600 * m))
        if best is None or r.fun < best.fun:
            best = r
    v = np.exp(best.x - best.x.max())
    return v / v.sum()


def _one_storm(h, inn, out, y_in, w_in, w_pow):
    """inn: [n_train, m] inner forecasts, out: [n_test, m] held-out forecasts. Returns the variants for storm h."""
    w = w_in ** w_pow
    m = inn.shape[1]
    loss = [np.sum(w * np.abs(inn[:, j] - y_in)) for j in range(m)]
    res = {"choose": out[:, int(np.argmin(loss))], "choice": int(np.argmin(loss))}
    for j in range(m):
        ab = cal_fit(inn[:, j], y_in, w)
        res[f"cal{j}"] = cal_apply(out[:, j], ab)
        res[f"ab{j}"] = ab
    v = blend_fit(inn, y_in, w)
    res["blend"], res["weights"] = out @ v, v
    ab = cal_fit(inn @ v, y_in, w)
    res["blend_cal"] = cal_apply(out @ v, ab)
    eq = inn.mean(1)
    res["mean"] = out.mean(1)
    res["mean_cal"] = cal_apply(out.mean(1), cal_fit(eq, y_in, w))
    return h, res


def apply(d, sc, inners, outers, w_pow=1.0):
    """inners: list of inner() frames (one per candidate); outers: list of held-out forecast arrays in d's row order.
    Returns dict variant -> forecast array in d's row order, plus the fitted pieces per storm."""
    storms = sorted(d.storm_id.unique())
    base = d[lab.KEY].reset_index(drop=True)
    pos = {s: np.flatnonzero(base.storm_id.to_numpy() == s) for s in storms}
    row = pd.Series(np.arange(len(base)), index=pd.MultiIndex.from_frame(base))
    jobs = []
    for h in storms:
        g = [x[x.held == h] for x in inners]
        k0 = g[0][lab.KEY]
        for x in g[1:]:
            assert (x.storm_id.values == k0.storm_id.values).all() and (x.fips.values == k0.fips.values).all()
        ii = row.loc[pd.MultiIndex.from_frame(k0)].to_numpy()
        jobs.append((h, np.column_stack([x.pred.to_numpy() for x in g]), np.column_stack([o[pos[h]] for o in outers]),
                     sc.y[ii], sc.w[ii]))
    res = Parallel(n_jobs=lab.N_JOBS)(delayed(_one_storm)(h, a, b, y, w, w_pow) for h, a, b, y, w in jobs)
    names = [k for k, v in res[0][1].items() if isinstance(v, np.ndarray) and len(v) == len(pos[res[0][0]]) and k not in ("weights",) and not k.startswith("ab")]
    out = {k: np.zeros(len(base)) for k in names}
    pieces = {}
    for h, r in res:
        for k in names:
            out[k][pos[h]] = r[k]
        pieces[h] = {k: v for k, v in r.items() if k not in names}
    return out, pieces
