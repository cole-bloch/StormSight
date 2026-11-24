"""Lab: score one set of predictions on a chosen subset of folds (used to compare training experiments).

Prints the mean overlap (IoU) per boundary, with and without tying the cloud shield to a storm centre,
and the storm-path numbers from the global tracker.

    .venv/bin/python boundary/lab_score.py pred_static 0,3
"""
import sys

import pandas as pd

import lab_post as P
import lab_track as T
from common import OUT

if __name__ == "__main__":
    name, folds = sys.argv[1], [int(v) for v in sys.argv[2].split(",")]
    P.PRED = T.PRED = OUT / name
    items = P.build(save=False, folds_keep=folds)
    data = T.build(save=False, folds_keep=folds)
    data = {s: d for s, d in data.items() if d["seq"]}
    row = P.table(items, lambda it: P.variant(it, [128] * 4)).to_dict()
    row["shield_gated"] = P.table(items, lambda it: P.variant(it, [128] * 4, gate_floor=64, gate_heads=(0,)))["shield"]
    tr = T.score(data, T.global_path, floor=32, reward=8.0, miss=1.0)[0]
    row.update(path_found=tr["found"], path_storm_mean_km=tr["storm_mean_km"], path_within100=tr["within100_of_all"])
    row.update(frames=len(items), storms=len(data))
    print(name, folds, pd.Series(row).round(3).to_dict())
    with open(OUT / "lab_score.log", "a") as f:
        f.write(f"{name} {folds} {pd.Series(row).round(3).to_dict()}\n")
