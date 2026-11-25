"""Shared harness for the overnight experiments (cnn/EXPERIMENTS_LOG.md): one table, one scorer.

Every experiment produces leave-one-storm-out predictions for the 46 storms, saved as
data/processed/cnn/lab/pred_<name>.parquet (storm_id, fips, y, pred), and is scored the same way:

    rho     Spearman rank correlation within each storm, averaged over storms
    mae     mean absolute error within each storm, averaged over storms
    auc20   pooled AUC for "more than 20% of customers out"; auc50 the same for 50%
    hit20   flag as many counties as were truly >20% (pooled): share of flagged that were hit; hit50 likewise
with 95% intervals for the difference from a reference, from resampling storms.

    from lab import *
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from evaluate import EPS, EXPOSURE, EXTRA_COUNTY, XGB_PARAMS, feature_sets, load_extras
from forecast_features import FC_ALL, FC_FEATS, FC_NHC
from history_features import HIST

CNN = op.PROC / "cnn"
LAB = CNN / "lab"
LAB.mkdir(exist_ok=True)
RESULTS = LAB / "results.csv"
KEY = ["storm_id", "fips"]


def base():
    """The 46-storm table with every honest tabular input; returns (d, FH) where FH = F + outage history."""
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    d = d.merge(pd.read_parquet(CNN / "history_storm_county.parquet"), on=KEY, how="left").reset_index(drop=True)
    return d, feature_sets(extra, {})["F"]["feats"] + HIST


def _fit_predict(train, test, feats, target, params, seed, weight=None):
    import xgboost as xgb
    p = {**XGB_PARAMS, **(params or {})}
    if target == "log":
        m = xgb.XGBRegressor(**p, random_state=seed).fit(train[feats], np.log10(train.y + EPS), sample_weight=weight)
        return np.clip(10 ** m.predict(test[feats]) - EPS, 0, 1)
    if target == "raw":
        m = xgb.XGBRegressor(**p, random_state=seed, objective="reg:logistic").fit(train[feats], train.y, sample_weight=weight)
        return m.predict(test[feats])
    if target.startswith("cls"):                      # cls20 -> P(y > 0.20)
        thr = int(target[3:]) / 100
        m = xgb.XGBClassifier(**p, random_state=seed).fit(train[feats], (train.y > thr).astype(int), sample_weight=weight)
        return m.predict_proba(test[feats])[:, 1]
    raise ValueError(target)


def _fold(d, held, feats, target, params, seeds, extra_train, weight_col):
    train, test = d[d.storm_id != held], d[d.storm_id == held]
    if extra_train is not None:
        train = pd.concat([train, extra_train[extra_train.storm_id != held]], ignore_index=True)
    w = train[weight_col].to_numpy() if weight_col else None
    p = np.mean([_fit_predict(train, test, feats, target, params, s, w) for s in seeds], 0)
    return pd.DataFrame({"storm_id": held, "fips": test.fips.values, "y": test.y.values, "pred": p})


def loso(d, feats, name=None, target="log", params=None, seeds=(0,), extra_train=None, weight_col=None, n_jobs=8):
    """Leave-one-storm-out XGBoost predictions. extra_train: rows that are only ever trained on."""
    storms = sorted(d.storm_id.unique())
    out = pd.concat(Parallel(n_jobs=n_jobs)(delayed(_fold)(d, h, list(feats), target, params, seeds, extra_train, weight_col)
                                            for h in storms), ignore_index=True)
    if name:
        save(out, name)
    return out


def save(pred, name):
    pred[KEY + ["y", "pred"]].to_parquet(LAB / f"pred_{name}.parquet", index=False)


def load(name):
    return pd.read_parquet(LAB / f"pred_{name}.parquet")


def blend(names, name=None, weights=None):
    ps = [load(n) if isinstance(n, str) else n for n in names]
    out = ps[0][KEY + ["y"]].copy()
    for i, p in enumerate(ps):
        out[f"p{i}"] = out[KEY].merge(p[KEY + ["pred"]], on=KEY, how="left").pred.to_numpy()
    w = np.ones(len(ps)) / len(ps) if weights is None else np.asarray(weights)
    out["pred"] = sum(w[i] * out[f"p{i}"] for i in range(len(ps)))
    out = out[KEY + ["y", "pred"]]
    if name:
        save(out, name)
    return out


def _hit(y, p, thr):
    k = int((y > thr).sum())
    return np.nan if k == 0 else (y[np.argsort(-p, kind="stable")[:k]] > thr).mean()


def _pooled(g):
    y, p = g.y.to_numpy(), g.pred.to_numpy()
    return {"auc20": roc_auc_score(y > 0.2, p), "auc50": roc_auc_score(y > 0.5, p),
            "hit20": _hit(y, p, 0.2), "hit50": _hit(y, p, 0.5)}


def per_storm(pred):
    return pd.DataFrame({s: {"rho": spearmanr(g.y, g.pred).statistic if g.y.nunique() > 1 and len(g) >= 5 else np.nan,
                             "mae": np.abs(g.y - g.pred).mean()} for s, g in pred.groupby("storm_id")}).T


def score(pred, name, ref=None, note="", n_boot=400, quiet=False, record=True):
    """Score predictions; with ref (a name or frame) also the differences and 95% intervals. Appends to results.csv."""
    pred = load(pred) if isinstance(pred, str) else pred
    ps = per_storm(pred)
    row = {"name": name, "rho": ps.rho.mean(), "mae": ps.mae.mean(), **_pooled(pred)}
    if ref is not None:
        refn = ref if isinstance(ref, str) else "ref"
        rp = load(ref) if isinstance(ref, str) else ref
        rs = per_storm(rp)
        rng = np.random.default_rng(0)
        storms = np.array(sorted(pred.storm_id.unique()))
        gp = {s: g for s, g in pred.groupby("storm_id")}
        gr = {s: g for s, g in rp.groupby("storm_id")}
        diffs = {k: [] for k in ("rho", "mae", "auc20", "hit20", "auc50", "hit50")}
        for _ in range(n_boot):
            b = rng.choice(storms, len(storms))
            a, c = _pooled(pd.concat([gp[s] for s in b])), _pooled(pd.concat([gr[s] for s in b]))
            for k in ("auc20", "hit20", "auc50", "hit50"):
                diffs[k].append(a[k] - c[k])
            diffs["rho"].append(np.nanmean(ps.rho[b].to_numpy() - rs.rho[b].to_numpy()))
            diffs["mae"].append(np.mean(ps.mae[b].to_numpy() - rs.mae[b].to_numpy()))
        full = _pooled(rp)
        row.update(ref=refn, d_rho=(ps.rho - rs.rho).mean(), d_mae=(ps.mae - rs.mae).mean(),
                   d_auc20=row["auc20"] - full["auc20"], d_hit20=row["hit20"] - full["hit20"],
                   storms_better=int((ps.rho > rs.rho).sum()))
        for k, v in diffs.items():
            row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(v, 2.5), np.percentile(v, 97.5)
    row["note"] = note
    if record:
        old = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame()
        old = old[old.name != name] if len(old) else old
        pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(RESULTS, index=False)
    if not quiet:
        s = f"{name:34s} rho {row['rho']:.4f} mae {row['mae']:.4f} auc20 {row['auc20']:.3f} hit20 {row['hit20']:.3f} auc50 {row['auc50']:.3f} hit50 {row['hit50']:.3f}"
        if ref is not None:
            s += (f" | d_rho {row['d_rho']:+.4f} [{row['rho_lo']:+.3f},{row['rho_hi']:+.3f}] d_mae {row['d_mae']:+.4f} [{row['mae_lo']:+.4f},{row['mae_hi']:+.4f}]"
                  f" d_auc20 {row['d_auc20']:+.3f} [{row['auc20_lo']:+.3f},{row['auc20_hi']:+.3f}] d_hit20 {row['d_hit20']:+.3f} [{row['hit20_lo']:+.3f},{row['hit20_hi']:+.3f}] better {row['storms_better']}")
        print(s, flush=True)
    return row
