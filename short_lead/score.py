"""One scorer for every short-lead result (PLAN.md section 2). It wraps the project's existing scoring code:

    hit rate (density-weighted and unweighted)   weighted_scoring/best_model.py score()
    rho (Spearman within storm, mean over storms) cnn/lab.py per_storm()
    AUC for y > 0.2                                sklearn, pooled over all storms (as cnn/lab.py _pooled())
    error removed                                  1 - weighted MAE / weighted MAE of the naive guess, where the naive
                                                   guess for a storm is the plain mean y of all OTHER storms
                                                   (as slides_addendum/build.py best_model())

Hit rate: flag as many counties as truly had y > 0.2 (pooled over storms, unweighted count), take the highest
predictions; the hit rate is the (weighted) share of flagged counties that really were severe. Random-guess baseline
= the (weighted) share of severe counties. "Weighted" always means pop_density_per_km2.

Subsets (mask): the hit-rate count is the number of severe pairs IN the subset; the naive guess stays the mean of all
other storms' pairs.

    .venv/bin/python short_lead/score.py PRED.parquet [--ref REF.parquet]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cnn"))
from weighted_scoring.best_model import score as _hit_score  # noqa: E402
from lab import per_storm  # noqa: E402

KEY = ["storm_id", "fips"]
N_BOOT, SEED = 1000, 0


def attach(pred):
    """Add population density (weight), year, peak time and landfall time to a prediction frame (storm_id, fips, y, pred)."""
    pairs = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet",
                            columns=KEY + ["pop_density_per_km2", "peak_frac_clipped"])
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet",
                         columns=KEY + ["year", "peak_time", "landfall_time", "time_near"])
    drop = [c for c in ("pop_density_per_km2", "year", "peak_time", "landfall_time", "time_near") if c in pred]
    d = pred.drop(columns=drop).merge(pairs, on=KEY, how="left", validate="one_to_one").merge(
        mt, on=KEY, how="left", validate="one_to_one")
    assert d.pop_density_per_km2.notna().all() and np.abs(d.y - d.peak_frac_clipped.clip(0, 1)).max() < 1e-9
    return d.drop(columns="peak_frac_clipped")


def _naive(d):
    tot, n = d.y.sum(), len(d)
    s = d.groupby("storm_id").y.agg(["sum", "size"])
    return d.storm_id.map((tot - s["sum"]) / (n - s["size"])).to_numpy()


def metrics(d, mask=None):
    """d: attach()-ed predictions. Returns the headline numbers on the pairs where mask is True."""
    d = d.assign(naive=_naive(d))
    if mask is not None:
        d = d[np.asarray(mask)]
    d = d.reset_index(drop=True)
    w = d.pop_density_per_km2.to_numpy(float)
    one = np.ones(len(d))
    hw, hu = _hit_score(d, w), _hit_score(d, one)
    rem = lambda wt: 100 * (1 - np.average(np.abs(d.pred - d.y), weights=wt) / np.average(np.abs(d.naive - d.y), weights=wt))
    sev = d.y > 0.2
    return dict(hit_w=hw["hit_rate"], rand_w=hw["random_guess"], removed_w=rem(w),
                hit_u=hu["hit_rate"], rand_u=hu["random_guess"], removed_u=rem(one),
                rho=per_storm(d).rho.mean(), auc=roc_auc_score(sev, d.pred) if 0 < sev.sum() < len(d) else np.nan,
                pairs=len(d), severe=int(sev.sum()), storms=d.storm_id.nunique())


def _fast(y, p, naive, w, sev_k):
    """hit_w, hit_u, removed_w for already-indexed arrays (bootstrap inner loop)."""
    order = np.argsort(-p, kind="stable")[:sev_k]
    s = y[order] > 0.2
    hit_w = 100 * w[order][s].sum() / w[order].sum() if sev_k else np.nan
    hit_u = 100 * s.mean() if sev_k else np.nan
    rem = 100 * (1 - np.sum(w * np.abs(p - y)) / np.sum(w * np.abs(naive - y)))
    return hit_w, hit_u, rem


def compare(d, r, mask=None, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over storms of d minus r (both attach()-ed, same pairs). Returns differences, 95% intervals and
    the number of storms where d beats r (density-weighted mean absolute error, and rho)."""
    r = r.set_index(KEY).loc[pd.MultiIndex.from_frame(d[KEY])].reset_index()
    assert np.allclose(d.y.to_numpy(), r.y.to_numpy())
    naive = _naive(d)
    keep = np.ones(len(d), bool) if mask is None else np.asarray(mask)
    d, r, naive = d[keep].reset_index(drop=True), r[keep].reset_index(drop=True), naive[keep]
    md, mr = metrics(d.assign(), None), metrics(r.assign(), None)
    # recompute the naive guess from the full set: metrics() above would use the subset, so patch removed_*
    w = d.pop_density_per_km2.to_numpy(float)
    y, pd_, pr = d.y.to_numpy(), d.pred.to_numpy(), r.pred.to_numpy()
    for m, p in ((md, pd_), (mr, pr)):
        m["removed_w"] = 100 * (1 - np.sum(w * np.abs(p - y)) / np.sum(w * np.abs(naive - y)))
        m["removed_u"] = 100 * (1 - np.abs(p - y).sum() / np.abs(naive - y).sum())
    storms = np.array(sorted(d.storm_id.unique()))
    idx = {s: np.flatnonzero(d.storm_id.to_numpy() == s) for s in storms}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[s] for s in rng.choice(storms, len(storms))])
        k = int((y[ii] > 0.2).sum())
        a, b = _fast(y[ii], pd_[ii], naive[ii], w[ii], k), _fast(y[ii], pr[ii], naive[ii], w[ii], k)
        diffs.append(np.subtract(a, b))
    diffs = np.array(diffs)
    ps_d, ps_r = per_storm(d), per_storm(r)
    mae_w = lambda x: x.groupby("storm_id").apply(lambda g: np.average(np.abs(g.pred - g.y), weights=g.pop_density_per_km2))
    out = dict(d_hit_w=md["hit_w"] - mr["hit_w"], d_hit_u=md["hit_u"] - mr["hit_u"], d_removed_w=md["removed_w"] - mr["removed_w"],
               d_rho=md["rho"] - mr["rho"], d_auc=md["auc"] - mr["auc"],
               storms_better_maew=int((mae_w(d) < mae_w(r)).sum()), storms_better_rho=int((ps_d.rho > ps_r.rho).sum()),
               storms=len(storms))
    for j, k in enumerate(("hit_w", "hit_u", "removed_w")):
        out[f"d_{k}_lo"], out[f"d_{k}_hi"] = np.nanpercentile(diffs[:, j], [2.5, 97.5])
    return out, md, mr


def fmt(m):
    return (f"hit {m['hit_w']:.1f}% weighted (random {m['rand_w']:.1f}%), error removed {m['removed_w']:.0f}% | "
            f"unweighted hit {m['hit_u']:.1f}% (random {m['rand_u']:.1f}%), rho {m['rho']:.4f}, AUC {m['auc']:.3f} "
            f"[{m['pairs']} pairs, {m['severe']} severe, {m['storms']} storms]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--ref")
    a = ap.parse_args()
    d = attach(pd.read_parquet(a.pred))
    print(fmt(metrics(d)))
    if a.ref:
        c, _, mr = compare(d, attach(pd.read_parquet(a.ref)))
        print("ref:", fmt(mr))
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()})
