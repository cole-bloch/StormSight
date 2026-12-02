"""Re-score the CURRENT Milestone 3 results (2022-2025 test storms, no new models) two ways:

1. Weighting: every county-storm pair counts once (as in M3), or is weighted by sqrt(customers), customers, or
   population density.
2. Where the models struggle: metrics split by population density (rural ... urban) and by county size (customers).

Uses M3/run_m3.py read-only (same predictions, same interval and CRPS definitions as the M3 report).

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python weighted_scoring/analysis.py

Writes weighted_scoring/results/: weighting.csv, by_density.csv, by_size.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "M3"))
import run_m3 as m3   # noqa: E402

SEVERE = m3.SEVERE
ALPHA = 2                       # Cole's asymmetric loss: alpha * (f - y)^2 when the forecast is too low
DENSITY = [(0, 40, "rural (<40 per km2)"), (40, 150, "small town (40-150)"), (150, 500, "suburban (150-500)"),
           (500, np.inf, "urban (500+)")]
SIZE = [(0, 10_000, "under 10k customers"), (10_000, 50_000, "10k-50k"), (50_000, 200_000, "50k-200k"),
        (200_000, np.inf, "200k+")]


def load():
    d, S = m3.load()
    dens = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet",
                           columns=["storm_id", "fips", "pop_density_per_km2", "population"])
    d = d.merge(dens, on=["storm_id", "fips"], how="left", validate="many_to_one")
    assert d.pop_density_per_km2.notna().all() and d.population.notna().all() and len(d) == S.shape[1]
    y = d.y.to_numpy()
    J2, _ = m3.joint_samples_expectile(S, d.cole.to_numpy(float))
    qcols = [c for c in d.columns if c.startswith("q0.")]
    qs = np.array([float(c[1:]) for c in qcols])
    Q = d[qcols].to_numpy(float)
    i10, i50, i90 = [int(np.argmin(np.abs(qs - a))) for a in (.1, .5, .9)]
    M = {}
    for k, name in (("cole", "(a) Cole XGBoost"), ("team_xgb", "Team XGBoost (ref)")):
        v = d[k].to_numpy(float)
        M[name] = dict(point=v, score=v, crps=np.abs(v - y))
    M["(b) Quantile XGBoost"] = dict(point=Q[:, i50], score=(Q >= SEVERE).mean(1), crps=m3.crps_quantiles(Q, qs, y),
                                     lo=Q[:, i10], hi=Q[:, i90])
    for name, X, sc in (("(c) Simulation", S, (S >= SEVERE).mean(0)), ("(d') Joint, expectile", J2, d.cole.to_numpy(float))):
        M[name] = dict(point=np.median(X, 0), score=sc, crps=m3.crps_samples(X, y),
                       lo=np.quantile(X, .1, 0), hi=np.quantile(X, .9, 0))
    return d, M


def scores(y, m, idx, w):
    sev = y[idx] >= SEVERE
    out = dict(auc=roc_auc_score(sev, m["score"][idx], sample_weight=w) if 0 < sev.sum() < len(sev) else np.nan,
               mae=np.average(np.abs(m["point"][idx] - y[idx]), weights=w),
               crps=np.average(m["crps"][idx], weights=w),
               bias=np.average(m["point"][idx] - y[idx], weights=w),
               loss=np.average(np.where(m["point"][idx] < y[idx], ALPHA, 1.0) * (m["point"][idx] - y[idx]) ** 2,
                               weights=w))
    if "lo" in m:
        out["cov80"] = np.average((y[idx] >= m["lo"][idx]) & (y[idx] <= m["hi"][idx]), weights=w)
    return out


def main():
    d, M = load()
    y = d.y.to_numpy()
    weights = {"per county (M3)": np.ones(len(d)), "sqrt(population)": np.sqrt(d.population.to_numpy(float)),
               "per person (population)": d.population.to_numpy(float), "per customer": d.customers.to_numpy(float),
               "population density": d.pop_density_per_km2.to_numpy(float)}

    # ---- 1. weighting
    rows = []
    for L in m3.LEADS:
        idx = np.flatnonzero(d.lead == L)
        for wn, w in weights.items():
            for name, m in M.items():
                rows.append(dict(lead=L, weighting=wn, method=name, **scores(y, m, idx, w[idx])))
    wt = pd.DataFrame(rows)
    ref = pd.read_csv(ROOT / "M3/results/m3_metrics.csv")         # per-county weighting must reproduce M3
    key = {"(a) Cole XGBoost": "cole", "(d') Joint, expectile": "joint_exp", "(c) Simulation": "sim",
           "(b) Quantile XGBoost": "qxgb"}
    for name, k in key.items():
        a = wt[(wt.weighting == "per county (M3)") & (wt.method == name)].set_index("lead")
        b = ref[ref.method == k].set_index("lead")
        for col in ("auc", "mae", "crps"):
            assert np.allclose(a[col], b[col], atol=1e-9), (name, col)
    wt.to_csv(OUT / "weighting.csv", index=False)

    # ---- 2. where the models struggle
    def split(bins, col, fname):
        cut = pd.cut(d[col], [b[0] for b in bins] + [np.inf], right=False, labels=[b[2] for b in bins])
        rows = []
        for L in m3.LEADS:
            for cls in cut.cat.categories:
                idx = np.flatnonzero((d.lead == L) & (cut == cls))
                tot = np.flatnonzero(d.lead == L)
                for name in ("(a) Cole XGBoost", "(d') Joint, expectile"):
                    rows.append(dict(lead=L, group=cls, method=name, n_pairs=len(idx),
                                     share_pairs=len(idx) / len(tot),
                                     share_customers=d.customers.iloc[idx].sum() / d.customers.iloc[tot].sum(),
                                     mean_y=y[idx].mean(), sd_y=y[idx].std(), severe_share=(y[idx] >= SEVERE).mean(),
                                     miss_rate=np.mean(M[name]["point"][idx][y[idx] >= SEVERE] < SEVERE)
                                     if (y[idx] >= SEVERE).any() else np.nan,
                                     **scores(y, M[name], idx, np.ones(len(idx)))))
        t = pd.DataFrame(rows)
        t.to_csv(OUT / fname, index=False)
        return t

    dens, size = split(DENSITY, "pop_density_per_km2", "by_density.csv"), split(SIZE, "customers", "by_size.csv")

    pd.set_option("display.width", 220)
    print("Per-county weighting reproduces the M3 numbers.\n")
    for col in ("loss", "auc", "mae", "crps", "cov80"):
        print(f"=== {col} by weighting ===")
        print(wt.pivot_table(index=["method", "weighting"], columns="lead", values=col, sort=False)[list(m3.LEADS)]
              .round(3).to_string(), "\n")
    for t, nm in ((dens, "population density"), (size, "county size")):
        print(f"=== By {nm} (all leads pooled = mean over leads), Cole XGBoost ===")
        g = t[t.method == "(a) Cole XGBoost"].groupby("group", sort=False)
        print(g[["n_pairs", "share_pairs", "share_customers", "mean_y", "sd_y", "severe_share", "loss", "auc", "mae", "bias",
                 "miss_rate"]].mean().round(3).to_string(), "\n")
        print(f"=== By {nm}, joint (d') coverage and CRPS ===")
        g = t[t.method == "(d') Joint, expectile"].groupby("group", sort=False)
        print(g[["cov80", "crps"]].mean().round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
