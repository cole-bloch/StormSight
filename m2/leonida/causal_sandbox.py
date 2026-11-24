"""Leonida as a causal sandbox: if Leonida Power & Light hardened a neighbourhood's grid, how much would outages fall?

The world is made up, so the true answer is known and each method can be scored against it.
  W (wealth, never observed) -> richer, more built-up, fewer trees            (the measured features X)
  W                          -> more likely to get grid hardening T            (confounding)
  storm + X                  -> outage share without hardening, Y0             (the Milestone 2 fragility ensemble)
  T                          -> Y1 = (1 - CUT) * Y0                            (the true effect, chosen by us)
Units are neighbourhoods; the outcome is the mean outage share over the same synthetic storms.
Estimators: naive difference, regression adjustment, inverse-probability weighting, doubly robust (AIPW).
Run from the repo root after synthetic_seasons.py: python m2/leonida/causal_sandbox.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, ".")
from m2 import model as M                                      # noqa: E402
from m2.data import pairs, split, HAZARD, STATIC              # noqa: E402
from m2.run import train_ensemble                             # noqa: E402

HERE = Path(__file__).parent
N_PER, N_STORMS, CUT, BOOT = 100, 1000, 0.30, 500            # neighbourhoods per region, storms, true cut, bootstrap reps
ADJ = ["median_hh_income", "tree_canopy_pct", "nlcd_forest_pct", "nlcd_developed_pct", "pop_density_per_km2", "svi_overall"]


def logit_fit(X, t, ridge=1e-3):
    """Logistic regression by Newton's method. X includes the intercept column."""
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(len(b)), X.T @ (t - p) - ridge * b)
    return b


def estimators(y, t, X):
    """X: covariates with an intercept column. Returns the four estimates of the average effect of T on y."""
    naive = y[t == 1].mean() - y[t == 0].mean()
    reg = np.linalg.lstsq(np.c_[t, X], y, rcond=None)[0][0]
    e = np.clip(1 / (1 + np.exp(-X @ logit_fit(X, t))), 0.02, 0.98)
    w1, w0 = t / e, (1 - t) / (1 - e)
    ipw = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()
    m1 = X @ np.linalg.lstsq(X[t == 1], y[t == 1], rcond=None)[0]
    m0 = X @ np.linalg.lstsq(X[t == 0], y[t == 0], rcond=None)[0]
    aipw = np.mean(m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e))
    return {"naive": naive, "regression": reg, "ipw": ipw, "aipw": aipw}


def main():
    rng = np.random.default_rng(0)
    train, _ = split(); P = pairs(); nets, sc = train_ensemble(P, train)
    rows = pd.read_parquet(HERE / "synthetic_seasons_rows.parquet")
    names = list(rows.region.unique()[:6])
    ev = rng.integers(0, rows.event.max() + 1, N_STORMS)                 # the storms every neighbourhood lives through
    haz = rows.set_index(["event", "region"])[HAZARD]
    base = rows.drop_duplicates("region").set_index("region")[STATIC]

    # ---- neighbourhoods: wealth shifts the measured features and the chance of hardening
    reg = np.repeat(names, N_PER); n = len(reg)
    W, e = rng.standard_normal(n), rng.standard_normal((n, 6))
    X = base.loc[reg].reset_index(drop=True).astype(float)
    X["median_hh_income"] *= np.exp(0.35 * W + 0.10 * e[:, 0])
    X["tree_canopy_pct"] = np.clip(X.tree_canopy_pct - 12 * W + 4 * e[:, 1], 0, 100)
    X["nlcd_forest_pct"] = np.clip(X.nlcd_forest_pct - 8 * W + 3 * e[:, 2], 0, 100)
    X["nlcd_developed_pct"] = np.clip(X.nlcd_developed_pct + 12 * W + 4 * e[:, 3], 0, 100)
    X["pop_density_per_km2"] *= np.exp(0.5 * W + 0.15 * e[:, 4])
    X["svi_overall"] = np.clip(X.svi_overall - 0.15 * W + 0.05 * e[:, 5], 0, 1)
    T = (rng.random(n) < 1 / (1 + np.exp(-(-0.3 + 1.2 * W)))).astype(float)

    # ---- outcomes without hardening: one fragility-model draw per (storm, neighbourhood), storm latent shared
    def outcome(Xs, sample=True):
        tot = np.zeros(n)
        r = np.random.default_rng(1)                                     # same noise for every version of the world
        for k in ev:
            f = pd.concat([haz.loc[k].loc[reg].reset_index(drop=True), Xs], axis=1)[HAZARD + STATIC]
            Z = sc.transform(f); u = np.full(n, r.standard_normal())
            if sample:
                tot += M.sample(nets, Z, u, r)[0]
            else:                                                        # expected share, averaged over the ensemble
                with torch.no_grad():
                    for net in nets:
                        lp, lm, *_ = net(torch.tensor(Z), torch.tensor(u, dtype=torch.float32))
                        tot += (torch.sigmoid(lp) * torch.sigmoid(lm)).numpy() / len(nets)
        return tot / len(ev)

    Y0 = outcome(X); Y1 = (1 - CUT) * Y0
    Y = np.where(T == 1, Y1, Y0)
    truth = float((Y1 - Y0).mean())

    A = X[ADJ].copy()
    for c in ("median_hh_income", "pop_density_per_km2"):
        A[c] = np.log(A[c])
    A = (A - A.mean()) / A.std()
    D = np.c_[np.ones(n), A.to_numpy(), pd.get_dummies(reg, drop_first=True).to_numpy(float)]
    Dreg = np.c_[np.ones(n), pd.get_dummies(reg, drop_first=True).to_numpy(float)]     # region only: wealth left out
    est = estimators(Y, T, D)
    est["regression, region only"] = estimators(Y, T, Dreg)["regression"]
    bs = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        b = estimators(Y[i], T[i], D[i]); b["regression, region only"] = estimators(Y[i], T[i], Dreg[i])["regression"]
        bs.append(b)
    bs = pd.DataFrame(bs)

    # ---- the same question put to the predictive model: set its grid-reliability inputs to "good" and re-predict
    tr = P[P.storm_id.isin(train)]
    Xg = X.assign(saidi_noMED=tr.saidi_noMED.quantile(.1), saifi_noMED=tr.saifi_noMED.quantile(.1))
    m_base, m_good = outcome(X, sample=False), outcome(Xg, sample=False)

    res = {"neighbourhoods": n, "storms": N_STORMS, "true_cut": CUT, "share_hardened": float(T.mean()),
           "mean_outage_unhardened_world": float(Y0.mean()), "true_effect": truth,
           "corr_wealth_hardening": float(np.corrcoef(W, T)[0, 1]), "corr_wealth_Y0": float(np.corrcoef(W, Y0)[0, 1]),
           "Y0_mean_hardened_vs_not": [float(Y0[T == 1].mean()), float(Y0[T == 0].mean())],
           "estimates": {k: {"estimate": float(v), "lo": float(bs[k].quantile(.025)), "hi": float(bs[k].quantile(.975)),
                             "error_vs_truth_pct": float(100 * (v - truth) / abs(truth))} for k, v in est.items()},
           "model_what_if": {"mean_before": float(m_base.mean()), "mean_after": float(m_good.mean()),
                             "change": float((m_good - m_base).mean()), "relative_change": float((m_good - m_base).mean() / m_base.mean())}}
    json.dump(res, open(HERE / "causal_sandbox.json", "w"), indent=1)
    pd.DataFrame({"region": reg, "wealth": W, "hardened": T, "Y0": Y0, "Y1": Y1, "Y": Y}).join(X[ADJ]).to_csv(HERE / "causal_sandbox_units.csv", index=False)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
