"""Shared pieces for the XGBoost improvement study: data, feature groups, physics rules, storm-level CV.

Reads Cole_Milestone_2/data.py and run_models.py read-only (same features, loss and XGBoost settings as Milestone 2).
Nothing outside xgb_selection/ is written.
"""
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "Cole_Milestone_2"))
import data                # noqa: E402  (Cole's Milestone 2 data pipeline)
import run_models as rm    # noqa: E402  (Cole's asymmetric objective and metrics; does not import torch)

RES = HERE / "results"
FIG = HERE / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

LEADS = data.LEADS                 # 72, 48, 24, 12
SEVERE = data.SEVERE               # y >= 0.2
ALPHA = 2
# Cole's Milestone 2 XGBoost settings (Cole_Milestone_2/run_models.py, run_xgb)
PARAMS = dict(n_estimators=2000, learning_rate=0.03, max_depth=4, min_child_weight=5, subsample=0.8,
              colsample_bytree=0.8, early_stopping_rounds=50, random_state=0)
INNER_ES_SHARE = 0.2               # share of the remaining storms used for early stopping inside each CV fold
AUC_GUARD = 0.01                   # a change is not adopted if it lowers out-of-fold severe AUC by more than this
CLUSTER_RHO = 0.8                  # features with |Spearman| >= this are treated as near-duplicates
WORKERS = 7

# 11 feature groups; missing/structure flags sit with the features they describe (63 columns in all)
GROUPS = {
    "track": ["fc_dist_km", "fc_signed_dist_km", "fc_speed_kmh", "fc_hrs_to_closest", "fc_hrs_to_34kt",
              "fc_34kt_never"],
    "forecast wind": ["fc_vmax_kt_near", "fc_wind_peak_kt", "fc_wind_peak_max_kt", "fc_gust_peak_kt",
                      "fc_hrs_ge34kt", "fc_hrs_ge50kt", "fc_hrs_ge64kt"],
    "NHC wind probabilities": ["wsp34_mean_pct", "wsp34_max_pct", "wsp50_mean_pct", "wsp50_max_pct",
                               "wsp64_mean_pct", "wsp64_max_pct", "wsp_missing"],
    "rain": ["qpf72_mean_mm", "qpf72_max_mm"],
    "surge": ["psurge3_mean_pct", "psurge3_max_pct", "psurge6_mean_pct", "psurge6_max_pct",
              "n_subst_psurge3_ge10pct", "psurge_inland", "psurge_no_product"],
    "exposure": ["population", "pop_density_per_km2", "n_substations", "substations_per_1000km2", "tx_line_km",
                 "tx_line_km_per_km2", "tx_line_km_ge230kv", "road_km", "road_km_per_km2"],
    "vegetation": ["tree_canopy_pct", "nlcd_forest_pct", "canopy_height_m"],
    "land/terrain": ["nlcd_developed_pct", "nlcd_wetland_pct", "elev_mean_m", "pct_below_3m"],
    "social vulnerability": ["pct_mobile_homes", "median_year_built", "pct_age65plus", "median_hh_income",
                             "svi_overall", "median_hh_income_missing"],
    "utility": ["saidi_noMED", "saifi_noMED", "n_utilities", "util_share_iou", "util_share_coop",
                "util_share_public", "saidi_noMED_missing", "saifi_noMED_missing", "util_share_iou_missing",
                "util_share_coop_missing", "util_share_public_missing"],
    "time": ["landfall_month"],
}

# Physics rules (XGBoost monotone constraints): +1 = predicted outage may only rise with the feature, -1 = only fall.
# Features are z-scored, which keeps their order, so the direction is unchanged.
MONO_A = {c: 1 for c in GROUPS["forecast wind"]} | {"fc_dist_km": -1}
MONO_B = MONO_A | {c: 1 for c in GROUPS["NHC wind probabilities"] if c != "wsp_missing"} \
                | {"qpf72_mean_mm": 1, "qpf72_max_mm": 1}
MONOTONE = {"none": {}, "A": MONO_A, "B": MONO_B}


# ------------------------------------------------------------------ data
def load_all():
    """{lead: dict(X (n, 63) float32, cols, y, storm, split, pairs)}, built by Cole's Milestone 2 pipeline."""
    out = {}
    for L in LEADS:
        d = data.build(L)
        p = d["pairs"]
        cols = d["seq_cols"] + d["static_cols"]
        flat = [c for g in GROUPS.values() for c in g]
        assert sorted(flat) == sorted(cols) and len(flat) == len(set(flat)), "GROUPS must cover every column once"
        out[L] = dict(X=np.hstack([d["last"], d["static"]]), cols=cols, y=p.y.to_numpy(float),
                      storm=p.storm_id.to_numpy(), split=p.split.to_numpy(), pairs=p)
    return out


def asym_loss(y, yhat):
    """Cole's loss per pair: alpha * (yhat - y)^2 when the forecast is too low, (yhat - y)^2 otherwise."""
    return np.where(yhat < y, ALPHA, 1.0) * (yhat - y) ** 2


def fast_auc(sev, score):
    """P(a random severe pair scores above a random non-severe one), ties count one half."""
    n1, n0 = int(sev.sum()), int((~sev).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (rankdata(score)[sev].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ------------------------------------------------------------------ model
def fit(X, y, Xes, yes, cols, mono="none", n_jobs=1):
    """Cole's Milestone 2 XGBoost (alpha = 2 loss, early stopping on Xes), optionally with monotone constraints."""
    kw = dict(PARAMS, n_jobs=n_jobs)
    rules = MONOTONE[mono]
    if rules:
        kw["monotone_constraints"] = tuple(rules.get(c, 0) for c in cols)
    model = xgb.XGBRegressor(objective=rm.asym_objective(ALPHA), eval_metric=rm.asym_metric(ALPHA),
                             base_score=float(y.mean()), **kw)
    model.fit(X, y, eval_set=[(Xes, yes)], verbose=False)
    return model


def predict(model, X):
    return np.clip(model.predict(X), 0, 1)


def monotone_check(model, X, cols, mono, n_grid=25, n_rows=400):
    """For every constrained feature: sweep it over its observed range with all else fixed and check the
    prediction moves only in the allowed direction. Returns one row per feature."""
    rules = MONOTONE[mono]
    rows = np.random.default_rng(0).choice(len(X), size=min(n_rows, len(X)), replace=False)
    out = []
    for c, sign in rules.items():
        if c not in cols:
            continue
        j = cols.index(c)
        grid = np.unique(np.quantile(X[:, j], np.linspace(0, 1, n_grid)))
        Z = X[rows].copy()
        P = []
        for v in grid:
            Z[:, j] = v
            P.append(predict(model, Z))
        steps = np.diff(np.stack(P), axis=0) * sign            # must be >= 0
        out.append(dict(feature=c, direction=sign, worst_step=float(steps.min()) if steps.size else 0.0,
                        passed=bool(steps.size == 0 or steps.min() >= -1e-6)))
    return out


# ------------------------------------------------------------------ storm-level cross-validation
def make_folds(D):
    """Leave-one-storm-out over the 2016-2021 (train + val) storms.

    Each fold = (held-out storm, train rows, early-stopping rows, held-out rows). The early-stopping storms are a
    seeded 20% of the other storms, the same for every configuration, so configurations are compared pair-wise."""
    pool = np.isin(D["split"], ["train", "val"])
    storms = np.array(sorted(set(D["storm"][pool])))
    assert not np.isin(storms, D["storm"][D["split"] == "test"]).any(), "a test storm leaked into CV"
    folds = []
    for i, s in enumerate(storms):
        rest = storms[storms != s]
        es = np.random.default_rng(1000 + i).choice(rest, size=max(1, round(INNER_ES_SHARE * len(rest))),
                                                    replace=False)
        tr = np.flatnonzero(pool & (D["storm"] != s) & ~np.isin(D["storm"], es))
        esr = np.flatnonzero(pool & np.isin(D["storm"], es))
        te = np.flatnonzero(D["storm"] == s)
        folds.append((s, tr, esr, te))
    return folds


def cv_predict(D, folds, cols, mono):
    """Out-of-fold predictions for every 2016-2021 row (NaN elsewhere)."""
    j = [D["cols"].index(c) for c in cols]
    X, y = D["X"][:, j], D["y"]
    oof = np.full(len(y), np.nan)
    for _, tr, es, te in folds:
        oof[te] = predict(fit(X[tr], y[tr], X[es], y[es], cols, mono), X[te])
    return oof


_W = {}


def _init(arrays, folds):
    _W["data"], _W["folds"] = arrays, folds


def _job(args):
    lead, cols, mono = args
    return cv_predict(_W["data"][lead], _W["folds"][lead], list(cols), mono)


def config_key(lead, cols, mono):
    return hashlib.md5(f"{lead}|{mono}|{','.join(sorted(cols))}".encode()).hexdigest()[:12]


class Runner:
    """Runs CV configurations on a process pool and caches every result (per-storm loss, pooled AUC and Spearman)
    in results/, so a rerun skips configurations that are already done."""

    def __init__(self, D, log=print, workers=WORKERS):
        self.D, self.log = D, log
        self.folds = {L: make_folds(D[L]) for L in D}
        self.pool_rows = {L: np.isin(D[L]["split"], ["train", "val"]) for L in D}
        arrays = {L: {k: D[L][k] for k in ("X", "cols", "y", "storm", "split")} for L in D}
        self.ex = ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(arrays, self.folds))
        self.f_sum, self.f_storm = RES / "cv_cache_summary.csv", RES / "cv_per_storm.csv"
        self.cache = {}
        if self.f_sum.exists() and self.f_storm.exists():
            s, ps = pd.read_csv(self.f_sum), pd.read_csv(self.f_storm)
            g = {k: v.set_index("storm_id").loss for k, v in ps.groupby("key")}
            for r in s.to_dict("records"):
                self.cache[r["key"]] = dict(r, per_storm=g[r["key"]])
            log(f"Loaded {len(self.cache)} cached configurations.")

    def summarize(self, lead, cols, mono, oof):
        D, m = self.D[lead], self.pool_rows[lead]
        y, p, st = D["y"][m], oof[m], D["storm"][m]
        loss = pd.Series(asym_loss(y, p)).groupby(st).mean()
        loss.index.name = "storm_id"
        return dict(key=config_key(lead, cols, mono), lead=lead, mono=mono, n_features=len(cols),
                    cols=",".join(cols), loss_mean=float(loss.mean()), auc_oof=float(fast_auc(y >= SEVERE, p)),
                    spearman_oof=float(spearmanr(y, p).statistic), n_storms=len(loss), per_storm=loss)

    def run(self, jobs):
        """jobs: list of (lead, cols, mono). Returns the cached result dict of each job, in order."""
        keys = [config_key(L, c, m) for L, c, m in jobs]
        todo = {}
        for k, j in zip(keys, jobs):
            if k not in self.cache and k not in todo:
                todo[k] = j
        if todo:
            t0, n = time.time(), len(todo)
            futs = {self.ex.submit(_job, (L, tuple(c), m)): (k, L, c, m) for k, (L, c, m) in todo.items()}
            for i, f in enumerate(as_completed(futs), 1):
                k, L, c, m = futs[f]
                self.cache[k] = self.summarize(L, c, m, f.result())
                if i == n or i % 20 == 0:
                    el = time.time() - t0
                    self.log(f"    {i}/{n} configurations done, {el / 60:.1f} min elapsed, "
                             f"~{el / i * (n - i) / 60:.1f} min left in this batch")
            self.save()
        return [self.cache[k] for k in keys]

    def save(self):
        rows = [{k: v for k, v in r.items() if k != "per_storm"} for r in self.cache.values()]
        pd.DataFrame(rows).to_csv(self.f_sum, index=False)
        pd.concat([r["per_storm"].rename("loss").reset_index().assign(key=r["key"], lead=r["lead"])
                   for r in self.cache.values()]).to_csv(self.f_storm, index=False)

    def close(self):
        self.ex.shutdown()


# ------------------------------------------------------------------ decision rules
def paired(a, b):
    """Per-storm loss difference a - b: mean, standard error, number of storms where a is better, n storms."""
    d = (a["per_storm"] - b["per_storm"]).dropna()
    assert len(d) == len(a["per_storm"]) == len(b["per_storm"]), "configs scored on different storms"
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))), int((d < 0).sum()), len(d)


def within_1se(cand, best):
    """True if cand's loss is not worse than best's by more than one standard error (paired over storms)."""
    mean, se, _, _ = paired(cand, best)
    return mean <= se


def auc_ok(cand, ref):
    return cand["auc_oof"] >= ref["auc_oof"] - AUC_GUARD


def redundancy_clusters(D):
    """Cluster features on the 2016-2021 rows by |Spearman| (no labels used); keep each cluster's medoid
    (the member most correlated with the rest). Returns (kept columns in original order, cluster table)."""
    pool = np.isin(D["split"], ["train", "val"])
    X = pd.DataFrame(D["X"][pool], columns=D["cols"])
    C = X.corr(method="spearman").abs().fillna(0).to_numpy().copy()
    np.fill_diagonal(C, 1)
    lab = hierarchy.fcluster(hierarchy.linkage(squareform(1 - C, checks=False), "average"),
                             t=1 - CLUSTER_RHO, criterion="distance")
    keep, rows = set(), []
    for k in np.unique(lab):
        idx = np.flatnonzero(lab == k)
        if len(idx) == 1:
            med = idx[0]
        else:
            sub = C[np.ix_(idx, idx)]
            med = idx[np.argmax((sub.sum(1) - 1) / (len(idx) - 1))]
        keep.add(med)
        for i in idx:
            rows.append(dict(cluster=int(k), feature=D["cols"][i], size=len(idx), kept=bool(i == med),
                             kept_feature=D["cols"][med]))
    return [c for i, c in enumerate(D["cols"]) if i in keep], pd.DataFrame(rows)
