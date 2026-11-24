"""Synthetic-data methods. Every generator sees only the current fold's TRAINING storms (or nothing real).

A 'unit' is one county-storm: X (T, F) advisory sequence, Z (S,) static exposure, y label.
Each generator returns a dict with X, Z, y (and is_syn = 1). Sizes are nested: callers draw the
largest ratio once and take prefixes, so 1x is a subset of 2x is a subset of 5x, etc.

M2  perturb   jitter each real advisory track/intensity by a fresh lead-dependent error draw; keep real y.
M2b redraw    same, but the jitter is centred on the best (true) track: a new plausible forecast of the
              same storm, so the training forecast-error variance stays at the real one. Keeps real y.
M3  physics   synthetic storms on the known county map, HAZUS-style fragility labels -> PRETRAIN, then fine-tune.
M4  recycled  the SAME synthetic storms as M3, labelled by an XGBoost fit to the real training rows
              (+ resampled residuals) -> PRETRAIN, then fine-tune. Differs from M3 only in the label source.
M5  copula    Gaussian copula over the flattened unit vector (30 advisory features + 3 static + y).
M6  smote     SMOTE interpolation among severe (y >= 0.5) training units.
"""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

import generate as g

METHODS = ["perturb", "redraw", "physics", "recycled", "copula", "smote"]
PRETRAIN = {"physics", "recycled"}
RATIOS = [0.5, 1, 2, 5, 10]


def _take(U, n):
    return {k: v[:n] for k, v in U.items()}


# ----------------------------------------------------------------------------- M2 / M2b
def reforecast(world, train_storms, n_target, rng, centre="forecast"):
    """New forecast feature sequences for the units of the training storms (duplicated storms get
    independent jitters). centre='forecast': err = real_err + new; centre='truth': err = new."""
    m, st, U = world["map"], world["storms"], world["units"]
    Xs, Zs, ys, src, total = [], [], [], [], 0
    order = list(train_storms)
    while total < n_target:
        for s in rng.permutation(order):
            new = g.draw_errors(rng, 1)[0]
            err = world["err"][s] + new if centre == "forecast" else new
            idx = np.where(U["storm"] == s)[0]
            Xs.append(g.forecast_features(m, st.iloc[s], U["county"][idx], err).astype(np.float32))
            Zs.append(U["Z"][idx]); ys.append(U["y"][idx]); src.append(np.full(len(idx), s)); total += len(idx)
            if total >= n_target:
                break
    out = {"X": np.concatenate(Xs), "Z": np.concatenate(Zs), "y": np.concatenate(ys), "src": np.concatenate(src)}
    return _take(out, n_target)


# ----------------------------------------------------------------------------- M3 / M4
def recycled_labels(pool, Xtr, Ztr, ytr, rng, seed):
    """M4 labeller: XGBoost (squared error) on the real training rows, latest (24 h) advisory + static,
    plus residuals resampled from its training fit so the labels keep a realistic spread."""
    import xgboost as xgb
    A = np.c_[Xtr[:, -1], Ztr]
    mdl = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, subsample=0.8, tree_method="hist",
                           max_bin=64, n_jobs=1, random_state=seed)
    mdl.fit(A, ytr)
    res = ytr - mdl.predict(A)
    yh = mdl.predict(np.c_[pool["X"][:, -1], pool["Z"]])
    return np.clip(yh + rng.choice(res, len(yh)), 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------- M5
class GaussianCopula:
    """Empirical marginals + Gaussian dependence. Zeros and ties are kept by inverting the empirical
    quantile function, so the zero-inflated label is reproduced marginally."""

    def fit(self, D):
        n = len(D)
        self.sorted = np.sort(D, 0)
        U = (np.apply_along_axis(rankdata, 0, D) - 0.5) / n
        G = ndtri(U)
        self.C = np.corrcoef(G, rowvar=False) + 1e-6 * np.eye(D.shape[1])
        self.L = np.linalg.cholesky(self.C)
        return self

    def sample(self, n, rng):
        from scipy.special import ndtr
        G = rng.standard_normal((n, self.L.shape[0])) @ self.L.T
        U = ndtr(G)
        m = len(self.sorted)
        pos = np.clip(U * m - 0.5, 0, m - 1)
        lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, m - 1); w = pos - lo
        cols = np.arange(self.sorted.shape[1])
        return self.sorted[lo, cols] * (1 - w) + self.sorted[hi, cols] * w


def flat(X, Z, y=None):
    parts = [X.reshape(len(X), -1), Z] + ([y[:, None]] if y is not None else [])
    return np.hstack(parts)


def unflat(D):
    TF = g.T * g.F
    return {"X": D[:, :TF].reshape(-1, g.T, g.F).astype(np.float32), "Z": D[:, TF:TF + g.S].astype(np.float32),
            "y": np.clip(D[:, -1], 0, 1).astype(np.float32)}


def copula(Xtr, Ztr, ytr, n, rng):
    out = unflat(GaussianCopula().fit(flat(Xtr, Ztr, ytr)).sample(n, rng))
    out["src"] = rng.integers(1_000_000, 2_000_000, n)      # no storm structure at all
    return out


# ----------------------------------------------------------------------------- M6
def smote(Xtr, Ztr, ytr, n, rng, groups, thr=0.5, k=5):
    sev = np.where(ytr >= thr)[0]
    if len(sev) < k + 1:
        sev = np.argsort(ytr)[-max(k + 1, len(ytr) // 10):]
    D = flat(Xtr[sev], Ztr[sev], ytr[sev])
    mu, sd = D[:, :-1].mean(0), D[:, :-1].std(0) + 1e-6
    E = (D[:, :-1] - mu) / sd
    d2 = ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1) if len(E) <= 3000 else None
    i = rng.integers(len(sev), size=n)
    if d2 is not None:
        np.fill_diagonal(d2, np.inf)
        nn = np.argsort(d2, 1)[:, :k]
        j = nn[i, rng.integers(k, size=n)]
    else:
        j = rng.integers(len(sev), size=n)
    lam = rng.uniform(size=(n, 1))
    out = unflat(D[i] + lam * (D[j] - D[i]))
    out["src"] = groups[sev][i]                              # storm of the first parent
    return out
