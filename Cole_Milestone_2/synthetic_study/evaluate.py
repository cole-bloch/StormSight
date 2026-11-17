"""Metrics on out-of-fold predictions, plus the leakage checks. Synthetic rows never reach this module:
it only receives real test units.

Metrics (per lead):
  mae, rmse                          vs observed y
  mae_truth                          vs E[y | true hazard, exposure, storm effect] (stand-in mode only)
  rho_pooled                         Spearman over all test county-storms
  rho_storm                          mean within-storm Spearman (county ranking inside a storm)
  rec50 / prec50                     severe = y >= 0.5, flagged = yhat >= 0.5
  rec_top10 / prec_top10             severe = top decile of y, flagged = top decile of yhat
  ece                                10 equal-width bins of yhat: sum_b n_b/N |mean(yhat_b) - mean(y_b)|
  asym                               mean alpha^{1[yhat<y]} (yhat - y)^2, alpha = 2
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models import asym_loss

BINS = np.linspace(0, 1, 11)


def _rho(a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return spearmanr(a, b).statistic


def _pr(true, flag):
    tp = np.sum(true & flag)
    return (tp / true.sum() if true.sum() else np.nan, tp / flag.sum() if flag.sum() else np.nan)


def reliability(y, p):
    b = np.clip(np.digitize(p, BINS) - 1, 0, len(BINS) - 2)
    df = pd.DataFrame({"b": b, "y": y, "p": p}).groupby("b").agg(n=("y", "size"), y_mean=("y", "mean"), p_mean=("p", "mean"))
    return df.reset_index()


def metrics(y, p, storm, ey=None):
    rel = reliability(y, p)
    ece = float(np.sum(rel.n / len(y) * np.abs(rel.p_mean - rel.y_mean)))
    r50, p50 = _pr(y >= 0.5, p >= 0.5)
    ty, tp = np.quantile(y, 0.9), np.quantile(p, 0.9)
    rt, pt = _pr(y >= ty, p >= tp)
    per = per_storm(y, p, storm)
    out = {"mae": np.mean(np.abs(p - y)), "rmse": np.sqrt(np.mean((p - y) ** 2)), "rho_pooled": _rho(y, p),
           "rho_storm": float(np.nanmean(per.rho)), "rec50": r50, "prec50": p50, "rec_top10": rt, "prec_top10": pt,
           "ece": ece, "asym": float(np.mean(asym_loss(y, p))), "mean_pred": float(p.mean()), "mean_y": float(y.mean())}
    if ey is not None:
        out["mae_truth"] = float(np.mean(np.abs(p - ey)))
    return out, per, rel


def per_storm(y, p, storm):
    df = pd.DataFrame({"s": storm, "y": y, "p": p, "l": asym_loss(y, p), "ae": np.abs(p - y)})
    g = df.groupby("s")
    res = g.agg(asym=("l", "mean"), mae=("ae", "mean"), n=("y", "size"))
    res["rho"] = g.apply(lambda d: _rho(d.y.to_numpy(), d.p.to_numpy()), include_groups=False)
    return res.reset_index().rename(columns={"s": "storm"})


# ----------------------------------------------------------------------------- leakage checks
def check_folds(groups, folds):
    """No original storm appears in more than one test fold, and no fold's train and test share a storm."""
    seen = {}
    for k, (tr, te) in enumerate(folds):
        a, b = set(groups[tr]), set(groups[te])
        assert not (a & b), f"fold {k}: storms {sorted(a & b)[:5]} in both train and test"
        for s in b:
            assert seen.setdefault(s, k) == k, f"storm {s} in test folds {seen[s]} and {k}"
    return True


def check_test_is_real(test_ids, n_real_units):
    """Test indices must point at real units only (synthetic units are never indexed into the real table)."""
    assert np.all((test_ids >= 0) & (test_ids < n_real_units)), "a test index points outside the real units"
    return True
