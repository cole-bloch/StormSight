"""Three model families, all trained with Cole's asymmetric loss  L = alpha^{1[yhat < y]} (yhat - y)^2, alpha = 2.

ridge  expectile ridge regression (IRLS) on a hand-built distance/wind basis       -- the simple baseline
xgb    XGBoost with the asymmetric loss as a custom objective, latest advisory + static + lead
gru    small GRU over the advisory sequence (causal: the output at advisory k sees only advisories <= k)

Each takes (real training units, optional synthetic units, mode) and returns predictions (n_test, 3) for
the evaluated leads 72 / 48 / 24 h. mode: 'none' (real only), 'augment' (real + synthetic pooled),
'pretrain' (fit on synthetic, then fine-tune on real).

IMPORTANT (macOS): xgboost must not run after torch is imported in the same process (OpenMP clash).
The GRU code imports torch lazily; callers run all xgb work first.
"""
import numpy as np

import generate as g

ALPHA = 2.0
LEAD_IDX = [g.EVAL_IDX[L] for L in g.EVAL_LEADS]      # [0, 2, 4]


def asym_loss(y, yhat, alpha=ALPHA):
    return np.where(yhat < y, alpha, 1.0) * (yhat - y) ** 2


# ----------------------------------------------------------------------------- tabular rows
def tab_rows(X, Z):
    """One row per unit x evaluated lead: latest advisory features + static + lead/72. Order: lead-major."""
    rows = [np.c_[X[:, k], Z, np.full(len(X), g.ADV_LEADS[k] / 72)] for k in LEAD_IDX]
    return np.vstack(rows).astype(np.float32)


def tab_y(y):
    return np.tile(y, len(LEAD_IDX)).astype(np.float32)


def untab(p, n):
    return p.reshape(len(LEAD_IDX), n).T


# ----------------------------------------------------------------------------- ridge
def ridge_basis(R):
    d, absd, a, vn, w, r34 = (R[:, i] for i in range(6))
    Z, lead = R[:, 6:9], R[:, 9]
    oh = np.c_[np.isclose(lead, 1.0), np.isclose(lead, 48 / 72), np.isclose(lead, 24 / 72)].astype(float)
    return np.c_[w, w ** 2, w ** 3, np.exp(-absd), absd, vn, d, a, r34, Z, Z * w[:, None], oh]


class Ridge:
    def __init__(self, lam=1.0):
        self.lam = lam

    def _solve(self, B, y, beta0, lam, iters=8):
        Bc = np.c_[np.ones(len(B)), B]
        P = lam * np.eye(Bc.shape[1]); P[0, 0] = 1e-8
        beta = beta0.copy()
        r0 = y - Bc @ beta0
        delta = np.zeros_like(beta0)
        for _ in range(iters):
            w = np.where(Bc @ (beta0 + delta) < y, ALPHA, 1.0)
            A = Bc.T @ (Bc * w[:, None]) + P
            delta = np.linalg.solve(A, Bc.T @ (w * r0))
        return beta0 + delta

    def fit(self, R, y, prior=None, lam=None):
        B = ridge_basis(R)
        if prior is None:
            self.mu, self.sd = B.mean(0), B.std(0) + 1e-6
        Bs = (B - self.mu) / self.sd
        beta0 = np.zeros(Bs.shape[1] + 1) if prior is None else prior
        beta0 = beta0.copy()
        if prior is None:
            beta0[0] = y.mean()
        self.beta = self._solve(Bs, y, beta0, self.lam if lam is None else lam)
        return self

    def predict(self, R):
        Bs = (ridge_basis(R) - self.mu) / self.sd
        return np.c_[np.ones(len(Bs)), Bs] @ self.beta


def fit_predict_ridge(tr, syn, mode, te, seed):
    Rtr, ytr = tab_rows(tr["X"], tr["Z"]), tab_y(tr["y"])
    m = Ridge(1.0)
    if mode == "augment":
        m.fit(np.vstack([Rtr, tab_rows(syn["X"], syn["Z"])]), np.r_[ytr, tab_y(syn["y"])])
    elif mode == "pretrain":
        m.fit(tab_rows(syn["X"], syn["Z"]), tab_y(syn["y"]))
        # fine-tune: same standardisation, ridge pulled toward the pretrained coefficients (prior worth 10% of n)
        m.fit(Rtr, ytr, prior=m.beta, lam=0.1 * len(ytr))
    else:                                   # 'none' and 'long' are identical for a closed-form model
        m.fit(Rtr, ytr)
    return np.clip(untab(m.predict(tab_rows(te["X"], te["Z"])), len(te["X"])), 0, 1)


# ----------------------------------------------------------------------------- xgboost
XGB_PARAMS = dict(max_depth=4, learning_rate=0.08, min_child_weight=5, subsample=0.8, colsample_bytree=0.9,
                  tree_method="hist", max_bin=64, nthread=1)
XGB_ROUNDS, XGB_FT_ROUNDS = 200, 100


def _asym_obj(preds, dtrain):
    y = dtrain.get_label()
    w = np.where(preds < y, ALPHA, 1.0)
    return 2 * w * (preds - y), 2 * w


def fit_predict_xgb(tr, syn, mode, te, seed):
    import xgboost as xgb
    Rtr, ytr = tab_rows(tr["X"], tr["Z"]), tab_y(tr["y"])
    p = dict(XGB_PARAMS, seed=seed, base_score=float(ytr.mean()), disable_default_eval_metric=1)
    if mode == "augment":
        D = xgb.DMatrix(np.vstack([Rtr, tab_rows(syn["X"], syn["Z"])]), label=np.r_[ytr, tab_y(syn["y"])])
        b = xgb.train(p, D, XGB_ROUNDS, obj=_asym_obj)
    elif mode == "pretrain":
        Ds = xgb.DMatrix(tab_rows(syn["X"], syn["Z"]), label=tab_y(syn["y"]))
        b = xgb.train(dict(p, base_score=float(syn["y"].mean())), Ds, XGB_ROUNDS, obj=_asym_obj)
        b = xgb.train(p, xgb.DMatrix(Rtr, label=ytr), XGB_FT_ROUNDS, obj=_asym_obj, xgb_model=b)
    else:
        rounds = XGB_ROUNDS + (XGB_FT_ROUNDS if mode == "long" else 0)
        b = xgb.train(p, xgb.DMatrix(Rtr, label=ytr), rounds, obj=_asym_obj)
    return np.clip(untab(b.predict(xgb.DMatrix(tab_rows(te["X"], te["Z"]))), len(te["X"])), 0, 1)


# ----------------------------------------------------------------------------- GRU
GRU_STEPS, GRU_FT_STEPS, GRU_BATCH, GRU_HIDDEN = 400, 250, 256, 24


def _seq_inputs(X, Z):
    lead = np.broadcast_to((g.ADV_LEADS / 72)[None, :, None], (len(X), g.T, 1))
    Zs = np.broadcast_to(Z[:, None, :], (len(X), g.T, Z.shape[1]))
    return np.concatenate([X, Zs, lead], -1).astype(np.float32)


def fit_predict_gru(tr, syn, mode, te, seed):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    class Net(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.gru = torch.nn.GRU(d, GRU_HIDDEN, batch_first=True)
            self.head = torch.nn.Sequential(torch.nn.Linear(GRU_HIDDEN, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))

        def forward(self, x):
            h, _ = self.gru(x)
            return torch.sigmoid(self.head(h).squeeze(-1))      # (B, T)

    Str = _seq_inputs(tr["X"], tr["Z"])
    mu, sd = Str.reshape(-1, Str.shape[-1]).mean(0), Str.reshape(-1, Str.shape[-1]).std(0) + 1e-6
    norm = lambda A: torch.from_numpy(((A - mu) / sd).astype(np.float32))
    net = Net(Str.shape[-1])

    def train(S, y, steps, lr):
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        St, yt = norm(S), torch.from_numpy(y.astype(np.float32))[:, None]
        for _ in range(steps):
            i = torch.from_numpy(rng.integers(len(St), size=GRU_BATCH))
            out = net(St[i])
            yy = yt[i].expand_as(out)
            w = torch.where(out < yy, ALPHA, 1.0)
            loss = (w * (out - yy) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    if mode == "augment":
        train(np.concatenate([Str, _seq_inputs(syn["X"], syn["Z"])]), np.r_[tr["y"], syn["y"]], GRU_STEPS, 3e-3)
    elif mode == "pretrain":
        train(_seq_inputs(syn["X"], syn["Z"]), syn["y"], GRU_STEPS, 3e-3)
        train(Str, tr["y"], GRU_FT_STEPS, 1e-3)
    elif mode == "long":                    # same total steps as pretrain + fine-tune, real data only
        train(Str, tr["y"], GRU_STEPS, 3e-3)
        train(Str, tr["y"], GRU_FT_STEPS, 1e-3)
    else:
        train(Str, tr["y"], GRU_STEPS, 3e-3)
    with torch.no_grad():
        out = net(norm(_seq_inputs(te["X"], te["Z"]))).numpy()
    return out[:, LEAD_IDX]


FIT = {"ridge": fit_predict_ridge, "xgb": fit_predict_xgb, "gru": fit_predict_gru}
