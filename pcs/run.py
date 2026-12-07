"""Stability check of the headline model, after Yu & Kumbier (2020), "Veridical data science" (the PCS framework).

The paper's test: a result should hold up when the data AND the reasonable choices behind the model are perturbed. The
project already perturbs the data (leave one storm out, storm bootstrap, placebos, real-time and forward splits) and
tried 4 other seeds. What was missing is the paper's "PCS perturbation interval":

    1. list reasonable alternative choices (below), each changing one thing in the headline model;
    2. predictability screen: keep an alternative only if it predicts about as well as the headline (the 95% range of
       its paired storm-bootstrap difference in error removed is not entirely below 0);
    3. report every headline number as a range over the kept alternatives x storm resamples, not one value;
    4. interpret only what is stable: here, which inputs matter (share of XGBoost gain) and the CATE score.

Alternatives (fixed before running; none is used to pick a new model - this is a robustness check, not tuning):
    seed          XGBoost random_state 1..9
    setting       one XGBoost setting moved to a neighbouring value (depth, trees, learning rate, row / column sampling,
                  min child weight)
    target        the +0.001 in log10(share + 0.001) set to 0.0001 / 0.01; the share modelled directly; logit
    tracks        50 or 100 of the 200 simulated tracks; the single NHC forecast track
    row order     the same training rows in a shuffled order (5 draws; changes which rows each tree samples)
    train storms  trained on a bootstrap resample of the other 45 storms (10 draws)
    learner       sklearn histogram boosting, random forest, extra trees on the same inputs

    .venv/bin/python pcs/run.py [L12_pc|L6_pc|L12|outage]    (default L12_pc = the headline, B 12 h)
    -> pcs/results/perturbations_<table>.csv, intervals_<table>.csv, importance_<table>.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model_fixes"))
from common import G, G_BT, G_FC, KEY, S, bx, features, pairs  # noqa: E402  (also puts short_lead/ etc. on the path)
import common  # noqa: E402

N_JOBS, N_BOOT, SEED = 12, 1000, 0
KTS = (34, 50, 64)


def load(name):
    if name == "outage":                                        # Anthony's 36 h export (in git)
        d = pd.read_parquet(ROOT / "outage/table.parquet")
        z = np.load(ROOT / "outage/simulated_tracks.npz")
        pr = pairs()
        d = d.merge(pr[[c for c in pr if c in KEY or c not in d]], on=KEY, how="left", validate="one_to_one")
        return d, {k: z[k] for k in z.files}, features(False)
    d, tracks = common.load(name, table_dir=ROOT / "model_fixes/data")
    return d, tracks, features("_pc" in name)


# ------------------------------------------------------------------ one fold, with every switch

def make_xgb(seed=0, **kw):
    return lambda: xgb.XGBRegressor(**{**bx.XGB_PARAMS, **kw}, random_state=seed)


FWD = {"log": lambda y, e: np.log10(y + e), "raw": lambda y, e: y,
       "logit": lambda y, e: np.log((y + e) / (1 - y + e))}
INV = {"log": lambda t, e: 10 ** t - e, "raw": lambda t, e: t,
       "logit": lambda t, e: (1 + e) / (1 + np.exp(-t)) - e}


def fold(d, Z, tracks, held, make, target="log", eps=bx.EPS, n_tracks=None, single=False, boot=None, shuffle=None):
    """outage/best_xgboost.py fold() with switches. Defaults = the headline model exactly."""
    train = [s for s in sorted(d.storm_id.unique()) if s != held]
    if boot is not None:                                        # resample the training storms
        rng = np.random.default_rng([boot, sorted(d.storm_id.unique()).index(held)])
        train = list(rng.choice(train, len(train)))
    if boot is None:
        tr = d[d.storm_id != held]                               # same row order as the original fold()
    else:
        groups = dict(tuple(d.groupby("storm_id")))
        tr = pd.concat([groups[s] for s in train], ignore_index=True)
    te = d[d.storm_id == held]
    if shuffle is not None:                                     # same rows, different order
        tr = tr.sample(frac=1, random_state=shuffle)
    x = tr[Z].join(tr[G_BT].set_axis(G, axis=1))
    m = make().fit(x, FWD[target](tr.y.to_numpy(), eps))
    predict = lambda q: np.clip(INV[target](m.predict(q[Z + G]), eps), 0, 1)
    if held in tracks and not single:
        T = tracks[held] if n_tracks is None else tracks[held][:n_tracks]
        big = pd.concat([te[Z]] * len(T), ignore_index=True)
        big[G] = T.reshape(-1, 5)
        p = predict(big).reshape(len(T), -1).mean(0)
    else:
        p = predict(te[Z].join(te[G_FC].set_axis(G, axis=1)))
    imp = None
    if isinstance(m, xgb.XGBRegressor):
        g = m.get_booster().get_score(importance_type="total_gain")
        imp = pd.Series({c: g.get(c, 0.0) for c in Z + G})
        imp = imp / imp.sum()
    return pd.DataFrame({"storm_id": held, "fips": te.fips.values, "y": te.y.values, "pred": p}), imp


def run(d, Z, tracks, make, **kw):
    res = Parallel(n_jobs=N_JOBS)(delayed(fold)(d, Z, tracks, h, make, **kw) for h in sorted(d.storm_id.unique()))
    imps = [r[1] for r in res if r[1] is not None]
    return pd.concat([r[0] for r in res], ignore_index=True), (pd.concat(imps, axis=1).mean(axis=1) if imps else None)


def alternatives():
    alts = [("headline", "headline", dict(make=make_xgb()))]
    alts += [("seed", f"seed {s}", dict(make=make_xgb(s))) for s in range(1, 10)]
    for k, vals in (("max_depth", (3, 5, 6)), ("n_estimators", (150, 600)), ("learning_rate", (0.03, 0.1)),
                    ("subsample", (0.6, 1.0)), ("colsample_bytree", (0.6, 1.0)), ("min_child_weight", (1, 10))):
        alts += [("setting", f"{k} {v}", dict(make=make_xgb(**{k: v}))) for v in vals]
    alts += [("target", "log10(share + 0.0001)", dict(make=make_xgb(), eps=1e-4)),
             ("target", "log10(share + 0.01)", dict(make=make_xgb(), eps=1e-2)),
             ("target", "share itself", dict(make=make_xgb(), target="raw")),
             ("target", "logit(share)", dict(make=make_xgb(), target="logit")),
             ("tracks", "first 50 simulated tracks", dict(make=make_xgb(), n_tracks=50)),
             ("tracks", "first 100 simulated tracks", dict(make=make_xgb(), n_tracks=100)),
             ("tracks", "single NHC forecast track", dict(make=make_xgb(), single=True))]
    alts += [("row order", f"training rows shuffled {i}", dict(make=make_xgb(), shuffle=i)) for i in range(5)]
    alts += [("train storms", f"bootstrap of training storms {b}", dict(make=make_xgb(), boot=b)) for b in range(10)]
    alts += [("learner", "sklearn histogram boosting",
              dict(make=lambda: HistGradientBoostingRegressor(max_iter=300, max_depth=4, learning_rate=0.05,
                                                              min_samples_leaf=5, random_state=0))),
             ("learner", "random forest (500 trees)",
              dict(make=lambda: RandomForestRegressor(500, min_samples_leaf=5, max_features=0.5, n_jobs=1, random_state=0))),
             ("learner", "extra trees (500 trees)",
              dict(make=lambda: ExtraTreesRegressor(500, min_samples_leaf=5, max_features=0.5, n_jobs=1, random_state=0)))]
    return alts


# ------------------------------------------------------------------ scoring: every number on the same storm resamples

class Scorer:
    def __init__(self, d0):
        a = S.attach(d0[KEY + ["y"]].assign(pred=0.0))
        self.key = a[KEY]
        self.y, self.w = a.y.to_numpy(), a.pop_density_per_km2.to_numpy(float)
        self.naive = S._naive(a)
        storms = np.array(sorted(a.storm_id.unique()))
        idx = {s: np.flatnonzero(a.storm_id.to_numpy() == s) for s in storms}
        rng = np.random.default_rng(SEED)
        self.draws = [np.concatenate([idx[s] for s in rng.choice(storms, len(storms))]) for _ in range(N_BOOT)]
        f = ROOT / "cate/data/exposure.parquet"
        self.zone = None
        if f.exists():
            e = self.key.merge(pd.read_parquet(f), on=KEY, how="left", validate="one_to_one")
            self.zone = {kt: e[f"noaa_k{kt}"].to_numpy(bool) for kt in KTS}

    def _cate(self, v, ii, kt):
        t, c, w = self.zone[kt][ii], ~self.zone[34][ii], self.w[ii]
        if not t.any() or not c.any():
            return np.nan
        return np.average(v[ii][t], weights=w[t]) - np.average(v[ii][c], weights=w[c])

    def _one(self, p, ii):
        y = self.y[ii]
        hw, hu, rem = S._fast(y, p[ii], self.naive[ii], self.w[ii], int((y > 0.2).sum()))
        out = [hw, rem]
        if self.zone is not None:
            out += [100 * self._cate(p, ii, kt) / self._cate(self.y, ii, kt) for kt in KTS]
        return out

    names = ["hit_w", "removed_w", "cate34_recovered", "cate50_recovered", "cate64_recovered"]

    def __call__(self, pred):
        p = self.key.merge(pred, on=KEY, how="left", validate="one_to_one").pred.to_numpy()
        assert not np.isnan(p).any()
        all_ = np.arange(len(p))
        point = self._one(p, all_)
        draws = np.array([self._one(p, ii) for ii in self.draws])
        return dict(zip(self.names, point)), pd.DataFrame(draws, columns=self.names[:len(point)])


def main(name):
    d, tracks, Z = load(name)
    (HERE / "results").mkdir(exist_ok=True)
    sc = Scorer(d)
    rows, draws, imps = [], {}, {}
    for group, label, kw in alternatives():
        t0 = time.time()
        pred, imp = run(d, Z, tracks, **kw)
        point, dr = sc(pred)
        draws[label] = dr
        if imp is not None:
            imps[label] = imp
        row = dict(group=group, alternative=label, **point, seconds=time.time() - t0)
        if label == "headline":
            pred.to_parquet(HERE / f"results/pred_headline_{name}.parquet", index=False)
            row.update(d_removed_w=0.0, d_lo=0.0, d_hi=0.0, d_hit_w=0.0, kept=True)
        else:
            diff = dr.removed_w - draws["headline"].removed_w
            lo, hi = np.percentile(diff, [2.5, 97.5])
            row.update(d_removed_w=point["removed_w"] - rows[0]["removed_w"], d_lo=lo, d_hi=hi,
                       d_hit_w=point["hit_w"] - rows[0]["hit_w"], kept=bool(hi >= 0))
        rows.append(row)
        print(f"{group:12s} {label:36s} hit {row['hit_w']:.1f}  error removed {row['removed_w']:.1f} "
              f"({row['d_removed_w']:+.1f} [{row['d_lo']:+.1f}, {row['d_hi']:+.1f}]) {'kept' if row['kept'] else 'SCREENED OUT'}"
              f"  {row['seconds']:.0f} s", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(HERE / f"results/perturbations_{name}.csv", index=False)

    kept = r[r.kept].alternative.tolist()
    out = []
    for k in draws["headline"].columns:
        h = draws["headline"][k]
        allk = pd.concat([draws[a][k] for a in kept])
        pts = r.set_index("alternative").loc[kept, k]
        out.append(dict(number=k, headline=r[k].iloc[0],
                        storms_only_lo=np.nanpercentile(h, 2.5), storms_only_hi=np.nanpercentile(h, 97.5),
                        choices_only_lo=pts.min(), choices_only_hi=pts.max(),
                        pcs_lo=np.nanpercentile(allk, 2.5), pcs_hi=np.nanpercentile(allk, 97.5),
                        kept=len(kept), tried=len(r)))
    iv = pd.DataFrame(out)
    iv.to_csv(HERE / f"results/intervals_{name}.csv", index=False)
    print(iv.round(1).to_string(index=False))

    I = pd.DataFrame({a: imps[a] for a in kept if a in imps})
    rk = I.rank(ascending=False)
    imp = pd.DataFrame({"input": I.index, "gain_share_headline": 100 * I["headline"].values,
                        "gain_share_min": 100 * I.min(axis=1).values, "gain_share_max": 100 * I.max(axis=1).values,
                        "rank_headline": rk["headline"].values, "rank_best": rk.min(axis=1).values, "rank_worst": rk.max(axis=1).values,
                        "top10_share": 100 * (rk <= 10).mean(axis=1).values, "alternatives": I.shape[1]})
    imp.sort_values("rank_headline").to_csv(HERE / f"results/importance_{name}.csv", index=False)
    print(imp.sort_values("rank_headline").head(15).round(1).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "L12_pc")
