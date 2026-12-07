"""Test bench for improving the headline outage model (B 12 h). Nothing in model_fixes/, short_lead/ or outage/ is edited.

A "spec" is a dict that changes one or more things in the headline recipe; with an empty spec the fold is the headline
computation exactly (asserted in screen.py). Every spec is run leave-one-storm-out for several seeds; the per-seed
predictions are cached in best_model/cache/ so blends, calibration and reports reuse them.

spec keys (all optional)
    target     "log" (headline), "logit", "sqrt", "p25", "raw"
    eps        the small constant of the log / logit targets (headline 1e-3)
    params     XGBoost settings to override (objective, max_depth, monotone_constraints, ...)
    wpow       training weight = population density ** wpow (0 = none)
    agg        how the 200 simulated-track predictions are combined: "mean" (headline), "median", "tmean" (mean in
               target space)
    extra      list of extra input columns (made by add_features())
    drop       list of headline inputs to leave out
    learner    "xgb" (headline), "hgb", "rf", "et"
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model_fixes"))
import common  # noqa: E402
from common import G, G_BT, G_FC, KEY, S, bx, features  # noqa: E402

CACHE, RES = HERE / "cache", HERE / "results"
RES.mkdir(exist_ok=True)
N_JOBS = 12
MONO_UP = ["ge_gust_max", "ge_gust_max9", "ge_h15", "ge_h20", "ge_h25", "rc_p34", "rc_p50", "rc_p64", "g_vmax_near"]

FWD = {"log": lambda y, e: np.log10(y + e), "logit": lambda y, e: np.log((y + e) / (1 - y + e)),
       "sqrt": lambda y, e: np.sqrt(y), "p25": lambda y, e: y ** 0.25, "raw": lambda y, e: y}
INV = {"log": lambda t, e: 10 ** t - e, "logit": lambda t, e: (1 + 2 * e) / (1 + np.exp(-t)) - e,
       "sqrt": lambda t, e: np.clip(t, 0, None) ** 2, "p25": lambda t, e: np.clip(t, 0, None) ** 4, "raw": lambda t, e: t}


def load(name="L12_pc"):
    if name == "outage":
        d = pd.read_parquet(ROOT / "outage/table.parquet")
        z = np.load(ROOT / "outage/simulated_tracks.npz")
        pr = common.pairs()
        d = d.merge(pr[[c for c in pr if c in KEY or c not in d]], on=KEY, how="left", validate="one_to_one")
        tracks, Z = {k: z[k] for k in z.files}, features(False)
    else:
        d, tracks = common.load(name, table_dir=ROOT / "model_fixes/data")
        Z = features("_pc" in name)
    return add_features(d), tracks, Z


def add_features(d):
    """Extra inputs, all from forecast-time columns. st_* are the same for every county of a storm."""
    d = d.copy()
    g = d.groupby("storm_id")
    d["st_gust_max"] = g.ge_gust_max9.transform("max")
    d["st_gust_p90"] = g.ge_gust_max9.transform(lambda s: s.quantile(0.9))
    d["st_gust_mean"] = g.ge_gust_max9.transform("mean")
    d["st_p64_max"] = g.rc_p64.transform("max")
    d["st_p34_mean"] = g.rc_p34.transform("mean")
    d["st_n"] = g.fips.transform("size").astype(float)
    d["x_gust_rel"] = d.ge_gust_max9 / d.st_gust_max
    d["x_gust_hist"] = d.ge_gust_max9 * d.h2_evt_mean
    d["x_gust_p34"] = d.ge_gust_max9 * d.rc_p34
    d["x_gust_sq_cust"] = d.ge_gust_max9 ** 2 * d.log_customers
    d["x_hist_ratio"] = d.h2_evt_max / (d.h2_quiet_mean + 1e-4)
    return d


STORM = ["st_gust_max", "st_gust_p90", "st_gust_mean", "st_p64_max", "st_p34_mean", "st_n"]
CROSS = ["x_gust_rel", "x_gust_hist", "x_gust_p34", "x_gust_sq_cust", "x_hist_ratio"]


def inputs(Z, spec):
    return [c for c in Z if c not in spec.get("drop", [])] + list(spec.get("extra", []))


def make(spec, seed, cols):
    kind = spec.get("learner", "xgb")
    if kind == "xgb":
        p = {**bx.XGB_PARAMS, **spec.get("params", {})}
        if p.get("monotone_constraints") == "up":
            p["monotone_constraints"] = {c: 1 for c in MONO_UP if c in cols}
        return xgb.XGBRegressor(**p, random_state=seed)
    from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
    if kind == "hgb":
        return HistGradientBoostingRegressor(max_iter=300, max_depth=4, learning_rate=0.05, min_samples_leaf=5,
                                             random_state=seed, **spec.get("params", {}))
    if kind == "rf":
        return RandomForestRegressor(300, min_samples_leaf=3, max_features=0.33, n_jobs=1, random_state=seed)
    if kind == "et":
        return ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.5, n_jobs=1, random_state=seed)
    raise ValueError(kind)


def fit(tr, Z, spec, seed, tracks=None):
    """Train on the true track (bt columns), as the headline does. Returns predict(frame with zz + G) -> share.
    spec["train_geo"]: "bt" (headline), "fc" (the forecast track), or "sim<k>" (the true track plus k simulated tracks
    per training storm, so training sees the same track noise as the forecasts do)."""
    zz = inputs(Z, spec)
    geo = spec.get("train_geo", "bt")
    if geo == "fc":
        x = tr[zz].join(tr[G_FC].set_axis(G, axis=1))
    else:
        x = tr[zz].join(tr[G_BT].set_axis(G, axis=1))
    if geo.startswith("sim"):
        k = int(geo[3:])
        parts, ys, ws = [x], [tr.y.to_numpy()], [tr.pop_density_per_km2.to_numpy(float)]
        for s, g in tr.groupby("storm_id", sort=False):
            if s not in tracks:
                continue
            for j in range(k):
                q = g[zz].copy()
                q[G] = tracks[s][j]
                parts.append(q)
                ys.append(g.y.to_numpy())
                ws.append(g.pop_density_per_km2.to_numpy(float))
        x = pd.concat(parts, ignore_index=True)
        tr = pd.DataFrame({"y": np.concatenate(ys), "pop_density_per_km2": np.concatenate(ws)})
    cols = zz if spec.get("no_track") else zz + G           # no_track: no NHC track geometry at all
    x = x[cols]
    target, eps = spec.get("target", "log"), spec.get("eps", bx.EPS)
    kw = {}
    if spec.get("wpow"):
        w = tr.pop_density_per_km2.to_numpy(float) ** spec["wpow"]
        kw["sample_weight"] = w / w.mean()
    m = make(spec, seed, list(x.columns))
    if spec.get("learner", "xgb") in ("rf", "et"):
        x = x.fillna(-999.0)
    m.fit(x, FWD[target](tr.y.to_numpy(), eps), **kw)
    fill = spec.get("learner", "xgb") in ("rf", "et")
    raw = lambda q: m.predict(q[cols].fillna(-999.0) if fill else q[cols])
    return raw, zz, target, eps


def predict_storm(model, te, tracks, held, spec):
    raw, zz, target, eps = model
    share = lambda t: np.clip(INV[target](t, eps), 0, 1)
    if spec.get("no_track"):
        return share(raw(te))
    if held in tracks:
        T = tracks[held]
        big = pd.concat([te[zz]] * len(T), ignore_index=True)
        big[G] = T.reshape(-1, 5)
        t = raw(big).reshape(len(T), -1)
        agg = spec.get("agg", "mean")
        if agg == "mean":
            return share(t).mean(0)
        if agg == "median":
            return np.median(share(t), axis=0)
        if agg == "tmean":
            return share(t.mean(0))
        raise ValueError(agg)
    return share(raw(te[zz].join(te[G_FC].set_axis(G, axis=1))))


def one(d, Z, tracks, test, train, spec, seed):
    """Fit on storms `train`, predict storms `test` (lists)."""
    tr = d[d.storm_id.isin(set(train))] if len(train) < d.storm_id.nunique() - 1 else d[~d.storm_id.isin(set(test))]
    m = fit(tr, Z, spec, seed, tracks)
    out = []
    for h in test:
        te = d[d.storm_id == h]
        out.append(pd.DataFrame({"storm_id": h, "fips": te.fips.values, "y": te.y.values,
                                 "pred": predict_storm(m, te, tracks, h, spec)}))
    return pd.concat(out, ignore_index=True)


def key(spec, table):
    return hashlib.md5(json.dumps([spec, table], sort_keys=True, default=str).encode()).hexdigest()[:12]


def loso(d, Z, tracks, spec, seeds=range(5), table="L12_pc", splits=None, tag=""):
    """Leave-one-storm-out predictions for each seed (cached). Returns {seed: frame in d's row order}."""
    storms = sorted(d.storm_id.unique())
    splits = splits or [([h], [s for s in storms if s != h]) for h in storms]
    out, todo = {}, []
    for s in seeds:
        f = CACHE / f"{key(spec, table)}{tag}_s{s}.parquet"
        if f.exists():
            out[s] = pd.read_parquet(f)
        else:
            todo.append(s)
    if todo:
        res = Parallel(n_jobs=N_JOBS)(delayed(one)(d, Z, tracks, te, tr, spec, s) for s in todo for te, tr in splits)
        n = len(splits)
        base = d[KEY].reset_index(drop=True)
        for i, s in enumerate(todo):
            p = pd.concat(res[i * n:(i + 1) * n], ignore_index=True)
            p = base.merge(p, on=KEY, how="left", validate="one_to_one")
            p.to_parquet(CACHE / f"{key(spec, table)}{tag}_s{s}.parquet", index=False)
            out[s] = p
    return out


def bag(preds):
    """Average the seeds' forecasts: the model is the average of the seed models."""
    ps = list(preds.values())
    return ps[0].assign(pred=np.mean([p.pred.to_numpy() for p in ps], axis=0))


# ------------------------------------------------------------------ scoring

class Scorer:
    """Headline numbers and a paired storm bootstrap against a reference, on fixed arrays (fast)."""

    def __init__(self, d, n_boot=1000, seed=0):
        a = S.attach(d[KEY + ["y"]].assign(pred=0.0))
        assert (a.storm_id.values == d.storm_id.values).all() and (a.fips.values == d.fips.values).all()
        self.y, self.w, self.naive = a.y.to_numpy(), a.pop_density_per_km2.to_numpy(float), S._naive(a)
        self.year = a.year.to_numpy()
        self.meta = a
        self.k = int((self.y > 0.2).sum())
        storms = a.storm_id.to_numpy()
        self.idx = [np.flatnonzero(storms == s) for s in sorted(set(storms))]
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([self.idx[j] for j in rng.integers(0, len(self.idx), len(self.idx))])
                      for _ in range(n_boot)]

    def point(self, p, ii=None):
        y, w, nv = (self.y, self.w, self.naive) if ii is None else (self.y[ii], self.w[ii], self.naive[ii])
        p = p if ii is None else p[ii]
        k = int((y > 0.2).sum())
        hw, hu, rw = S._fast(y, p, nv, w, k)
        ru = 100 * (1 - np.abs(p - y).sum() / np.abs(nv - y).sum())
        return np.array([hw, rw, hu, ru])

    def full(self, p):
        m = dict(zip(("hit_w", "removed_w", "hit_u", "removed_u"), self.point(p)))
        m["rho"] = float(np.mean([pd.Series(p[i]).corr(pd.Series(self.y[i]), method="spearman") for i in self.idx
                                  if np.std(self.y[i]) > 0 and np.std(p[i]) > 0]))
        m["bias_w"] = float(np.average(p - self.y, weights=self.w))
        sev = self.y > 0.5
        m["sev_pred"] = float(p[sev].mean())
        return m

    def versus(self, p, ref):
        """Differences p - ref with 95% ranges, both eras, and storms better on weighted MAE."""
        d = np.array([self.point(p, ii) - self.point(ref, ii) for ii in self.draws])
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        pt = self.point(p) - self.point(ref)
        out = {}
        for j, n in enumerate(("hit_w", "removed_w", "hit_u", "removed_u")):
            out[f"d_{n}"], out[f"d_{n}_lo"], out[f"d_{n}_hi"] = pt[j], lo[j], hi[j]
        for lab, m in (("1619", self.year <= 2019), ("2025", self.year >= 2020)):
            ii = np.flatnonzero(m)
            out[f"d_removed_w_{lab}"] = (self.point(p, ii) - self.point(ref, ii))[1]
        mae = lambda q, i: np.average(np.abs(q[i] - self.y[i]), weights=self.w[i])
        out["storms_better"] = int(sum(mae(p, i) < mae(ref, i) for i in self.idx))
        return out
