"""The 10 storm groups of the joint training (fixed before any run, seed 0).

Each of the boundary U-Net's 5 folds (data/processed/boundary/folds.csv) is split in two, so every group's held-out
storms were also held out of one boundary model (model_v4_fold<k>.pt), which is that group's starting point.
The 2016-2017 storms of a fold go to its first half ("A"); those groups start from the satellite network trained on
2000-2015 (homemade/sat_early.py), the others from the main one (trained on 2000-2017, data/satellite/model.pt).
The remaining storms are dealt at random to even the two halves (4-5 storms per group).

    .venv/bin/python joint_training/groups.py   -> joint_training/groups.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def make():
    d = pd.read_parquet(ROOT / "followup/data/table.parquet", columns=["storm_id", "year"]).drop_duplicates("storm_id")
    f = pd.read_csv(ROOT / "data/processed/boundary/folds.csv")[["storm_id", "fold"]]
    d = d.merge(f, on="storm_id", how="left", validate="one_to_one")
    assert d.fold.notna().all() and len(d) == 46
    rng = np.random.default_rng(0)
    rows = []
    for k, g in d.groupby("fold"):
        early = sorted(g.storm_id[g.year <= 2017])
        late = list(rng.permutation(sorted(g.storm_id[g.year > 2017])))
        n_a = (len(g) + 1) // 2
        a = early + late[:n_a - len(early)]
        b = late[n_a - len(early):]
        for s in a:
            rows.append(dict(storm_id=s, fold=int(k), group=2 * int(k), sat_base="2000_2015"))
        for s in b:
            rows.append(dict(storm_id=s, fold=int(k), group=2 * int(k) + 1, sat_base="2000_2017"))
    out = pd.DataFrame(rows).merge(d[["storm_id", "year"]], on="storm_id")
    # a group that holds out a 2016-17 storm must start from the 2000-2015 network
    assert not ((out.year <= 2017) & (out.sat_base != "2000_2015")).any()
    return out.sort_values(["group", "storm_id"]).reset_index(drop=True)


def load():
    return pd.read_csv(HERE / "groups.csv")


if __name__ == "__main__":
    g = make()
    g.to_csv(HERE / "groups.csv", index=False)
    print(g.groupby("group").agg(storms=("storm_id", "size"), base=("sat_base", "first"), years=("year", lambda y: f"{y.min()}-{y.max()}")))
