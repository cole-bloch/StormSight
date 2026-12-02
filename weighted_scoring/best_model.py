"""Score the project's best single XGBoost (Anthony, outage/predictions.parquet: 36 h before landfall, every storm
predicted by a model that never saw it) with counties weighted by POPULATION DENSITY.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python weighted_scoring/best_model.py

Accuracy = hit rate: flag as many counties as truly lost more than 20% of customers, then the share of flagged
counties (weighted) that really did. Loss = average miss in percentage points (weighted).
Writes weighted_scoring/results/best_model_density.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "weighted_scoring/results"
CLASSES = [(0, 40, "rural (<40 per km2)"), (40, 150, "small town (40-150)"), (150, 500, "suburban (150-500)"),
           (500, np.inf, "urban (500+)")]


def score(g, w):
    sev = (g.y > 0.2).to_numpy()
    flag = np.zeros(len(g), bool)
    flag[np.argsort(-g.pred.to_numpy(), kind="stable")[:int(sev.sum())]] = True
    return dict(hit_rate=100 * w[flag & sev].sum() / w[flag].sum(),
                avg_miss_pts=100 * np.average(np.abs(g.pred - g.y), weights=w),
                random_guess=100 * w[sev].sum() / w.sum(), counties=len(g))


def main():
    p = pd.read_parquet(ROOT / "outage/predictions.parquet")
    pairs = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet",
                            columns=["storm_id", "fips", "year", "pop_density_per_km2", "peak_frac_clipped"])
    d = p.merge(pairs, on=["storm_id", "fips"], how="left", validate="one_to_one")
    assert d.pop_density_per_km2.notna().all() and np.abs(d.y - d.peak_frac_clipped.clip(0, 1)).max() < 1e-9
    d["cls"] = pd.cut(d.pop_density_per_km2, [c[0] for c in CLASSES] + [np.inf], right=False,
                      labels=[c[2] for c in CLASSES])
    rows = []
    for period, g in (("all 46 storms", d), ("2022-2025 storms", d[d.year >= 2022])):
        g = g.reset_index(drop=True)
        rows.append(dict(period=period, group="ALL (density-weighted)", **score(g, g.pop_density_per_km2.to_numpy(float))))
        rows.append(dict(period=period, group="ALL (unweighted)", **score(g, np.ones(len(g)))))
        for c in g.cls.cat.categories:
            s = g[g.cls == c].reset_index(drop=True)
            rows.append(dict(period=period, group=c, **score(s, np.ones(len(s)))))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "best_model_density.csv", index=False)
    print(t.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
