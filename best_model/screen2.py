"""Second screen: combinations of the first screen's best single changes, and training on noisy tracks.

    .venv/bin/python best_model/screen2.py [table]     -> results/screen2_<table>.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screen  # noqa: E402

ABS = dict(objective="reg:absoluteerror")
SPECS = {
    "headline": {},
    "logit": dict(target="logit"),
    "logit, abs + weight ^0.25": dict(target="logit", params=ABS, wpow=0.25),
    "logit, abs + columns 0.5": dict(target="logit", params={**ABS, "colsample_bytree": 0.5}),
    "logit, abs + l2 10": dict(target="logit", params={**ABS, "reg_lambda": 10}),
    "logit, abs + weight + columns + l2": dict(target="logit", wpow=0.25,
                                               params={**ABS, "colsample_bytree": 0.5, "reg_lambda": 10}),
    "logit, weight + columns + l2": dict(target="logit", wpow=0.25, params=dict(colsample_bytree=0.5, reg_lambda=10)),
    "logit, columns + l2": dict(target="logit", params=dict(colsample_bytree=0.5, reg_lambda=10)),
    "logit eps 1e-2, abs": dict(target="logit", eps=1e-2, params=ABS),
    "logit eps 1e-2, abs + weight ^0.25": dict(target="logit", eps=1e-2, params=ABS, wpow=0.25),
    "logit, abs, 600 trees lr 0.05": dict(target="logit", params={**ABS, "n_estimators": 600}),
    "logit, abs, depth 6": dict(target="logit", params={**ABS, "max_depth": 6}),
    "train on truth + 3 simulated tracks": dict(train_geo="sim3"),
    "logit, truth + 3 simulated tracks": dict(target="logit", train_geo="sim3"),
    "logit, truth + 10 simulated tracks": dict(target="logit", train_geo="sim10"),
    "logit, abs, truth + 3 simulated tracks": dict(target="logit", params=ABS, train_geo="sim3"),
    "logit, train on forecast track": dict(target="logit", train_geo="fc"),
}

if __name__ == "__main__":
    screen.run(sys.argv[1] if len(sys.argv) > 1 else "L12_pc", SPECS, out="screen2")
