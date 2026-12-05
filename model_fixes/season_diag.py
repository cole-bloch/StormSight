"""Phase 0b follow-up: why does leave-one-season-out lose more at 3 h (B, C) than at 36 h (A)?

Control: random storm groups with the same sizes as the seasons (storms from different years held out together).
If they drop as much as seasons, the loss is from fewer training storms, not same-season leakage.
Also: season-out at A 3 h and B 36 h (lead vs per-county), and the loss per held-out year.

    .venv/bin/python model_fixes/season_diag.py      -> results/season_diag.csv, results/season_diag_years.csv
"""
import numpy as np
import pandas as pd

from common import HERE, KEY, S, evaluate, features, load, ref, run_split, season_splits, show, years

rows, yrows = [], []


def random_splits(d, seed):
    yr = years(d)
    sizes = yr.value_counts().sort_index().to_numpy()
    storms = np.array(sorted(yr.index))
    perm = np.random.default_rng(seed).permutation(storms)
    out, i = [], 0
    for n in sizes:
        te = sorted(perm[i:i + n])
        out.append((te, sorted(set(storms) - set(te))))
        i += n
    return out


for v, L, name in (("A", 36, "L36"), ("A", 3, "L3"), ("B", 36, "L36_pc"), ("B", 3, "L3_pc")):
    d, tr = load(name)
    Z = features(v == "B")
    p = run_split(d, Z, tr, season_splits(d))
    r = evaluate(p, ref(v, L), f"season-out {v}{L}")
    rows.append(r)
    print(show(r), flush=True)
    for seed in range(3):
        pr = run_split(d, Z, tr, random_splits(d, seed))
        r = evaluate(pr, ref(v, L), f"random groups (season sizes, seed {seed}) {v}{L}", n_boot=200)
        rows.append(r)
        print(show(r), flush=True)
    # per held-out year: weighted MAE season-out vs LOSO
    a = S.attach(p[KEY + ["y", "pred"]])
    b = S.attach(ref(v, L)[KEY + ["y", "pred"]]).set_index(KEY).loc[pd.MultiIndex.from_frame(a[KEY])].reset_index()
    for y, g in a.groupby("year"):
        gb = b[b.year == y]
        w = g.pop_density_per_km2
        yrows.append(dict(point=f"{v}{L}", year=y, storms=g.storm_id.nunique(),
                          mae_w_season=np.average(np.abs(g.pred - g.y), weights=w),
                          mae_w_loso=np.average(np.abs(gb.pred - gb.y), weights=gb.pop_density_per_km2)))
    pd.DataFrame(rows).to_csv(HERE / "results/season_diag.csv", index=False)
    pd.DataFrame(yrows).to_csv(HERE / "results/season_diag_years.csv", index=False)
print(pd.DataFrame(yrows).round(4).to_string(index=False))
