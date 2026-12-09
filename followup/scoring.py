"""The project's two scores in plain numpy (same numbers as best_model/bench.py Scorer, without loading XGBoost)."""
import numpy as np
import pandas as pd


def point(y, p, naive, w):
    k = int((y > 0.2).sum())
    order = np.argsort(-p, kind="stable")[:k]
    s = y[order] > 0.2
    hit = 100 * w[order][s].sum() / w[order].sum() if k else np.nan
    rem = 100 * (1 - np.sum(w * np.abs(p - y)) / np.sum(w * np.abs(naive - y)))
    return np.array([rem, hit])


class Scorer:
    def __init__(self, d, n_boot=1000, seed=0):
        self.y, self.w, self.naive = d.y.to_numpy(float), d.w.to_numpy(float), d.naive.to_numpy(float)
        g = d.storm_id.to_numpy()
        self.idx = [np.flatnonzero(g == s) for s in sorted(set(g))]
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([self.idx[j] for j in rng.integers(0, len(self.idx), len(self.idx))]) for _ in range(n_boot)]

    def score(self, p, ii=None):
        if ii is None:
            return point(self.y, p, self.naive, self.w)
        return point(self.y[ii], p[ii], self.naive[ii], self.w[ii])

    def row(self, p, ref=None, **tag):
        rem, hit = self.score(p)
        r = dict(tag, error_removed=rem, hit_rate=hit, mae_per_100=100 * np.average(np.abs(p - self.y), weights=self.w))
        b = np.array([self.score(p, ii) for ii in self.draws])
        r["error_removed_lo"], r["error_removed_hi"] = np.percentile(b[:, 0], [2.5, 97.5])
        r["hit_rate_lo"], r["hit_rate_hi"] = np.percentile(b[:, 1], [2.5, 97.5])
        for name, q in (ref or {}).items():
            dd = b - np.array([self.score(q, ii) for ii in self.draws])
            pt = self.score(p) - self.score(q)
            r[f"removed_vs_{name}"], r[f"removed_vs_{name}_lo"], r[f"removed_vs_{name}_hi"] = pt[0], *np.percentile(dd[:, 0], [2.5, 97.5])
            r[f"hit_vs_{name}"], r[f"hit_vs_{name}_lo"], r[f"hit_vs_{name}_hi"] = pt[1], *np.percentile(dd[:, 1], [2.5, 97.5])
            mae = lambda z, i: np.average(np.abs(z[i] - self.y[i]), weights=self.w[i])
            r[f"storms_better_than_{name}"] = int(sum(mae(p, i) < mae(q, i) for i in self.idx))
        return r


def load():
    """table.parquet + the headline predictions, same row order."""
    from pathlib import Path
    here = Path(__file__).resolve().parent
    d = pd.read_parquet(here / "data/table.parquet")
    h = pd.read_parquet(here / "data/headline_pred.parquet")
    assert (d.storm_id.values == h.storm_id.values).all() and (d.fips.values == h.fips.values).all()
    return d, h
