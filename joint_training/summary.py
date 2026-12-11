"""One table of everything: outage scores of each configuration against its control and the saved final model, and each
network's own accuracy on the held-out storms before (control) and after joint training.

    .venv/bin/python joint_training/summary.py   -> joint_training/results/summary.csv, accuracy.csv (printed)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS, RES = HERE / "data/runs", HERE / "results"


def accuracy():
    rows = []
    for f in sorted(RUNS.glob("*_L*_g*/log.json")):
        j = json.loads(f.read_text())
        a = j.get("accuracy_held_out", {})
        r = {"config": j["config"], "lead": j["lead"], "group": j["group"], "minutes": j.get("minutes_total")}
        for part, m in a.items():
            for k, v in m.items():
                if k != "n":
                    r[f"{part}_{k}"] = v
        rows.append(r)
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    lb = RUNS / "land_base/log.json"
    if lb.exists():
        for k, v in json.loads(lb.read_text())["accuracy_val_tiles"].items():
            d.loc[d.config.isin(["control", "sat", "satbnd"]), f"county_{k}"] = v
    # sat and boundary: mean over the 10 groups (each group's own held-out storms); county: the same validation tiles
    return d.groupby(["config", "lead"]).mean(numeric_only=True).drop(columns="group").reset_index()


def scores():
    fs = sorted(RES.glob("*_L*.csv"))
    fs = [f for f in fs if not f.name.startswith(("summary", "accuracy"))]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


if __name__ == "__main__":
    a, s = accuracy(), scores()
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.float_format", "{:.2f}".format):
        if not s.empty:
            s.to_csv(RES / "summary.csv", index=False)
            print(s.T.to_string())
        if not a.empty:
            a.to_csv(RES / "accuracy.csv", index=False)
            print(a.T.to_string())
