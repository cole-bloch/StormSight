"""Honest risk outputs instead of a single number (the fix recommended for under-prediction).

Using the honest feature set F (forecast track, NHC probabilities, county data, soil moisture) and
the same leave-one-storm-out test:

    severe-outage probability   an XGBoost classifier for "more than 20% of customers out".
                                Scored with the area under the ROC curve (AUC: the chance that a
                                randomly chosen severe county is given a higher probability than a
                                randomly chosen non-severe one; 0.5 is guessing, 1 is perfect) and
                                with calibration (do counties given 30% end up severe 30% of the time?)
    upper range (90th percentile)  an XGBoost quantile model: a number the outage should stay below
                                9 times in 10. Scored by how often the real outage actually exceeds
                                it (ideally 10%) overall and for severe counties.

Outputs: data/processed/cnn/risk_predictions.parquet, data/processed/cnn/risk_summary.json

    .venv/bin/python cnn/risk_models.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from evaluate import XGB_PARAMS, feature_sets, load_extras

CNN = op.PROC / "cnn"
SEVERE = 0.2


def fold(d, held, feats):
    train, test = d[d.storm_id != held], d[d.storm_id == held]
    clf = xgb.XGBClassifier(**XGB_PARAMS, random_state=0)
    clf.fit(train[feats], (train.y > SEVERE).astype(int))
    q90 = xgb.XGBRegressor(**{**XGB_PARAMS, "objective": "reg:quantileerror", "quantile_alpha": 0.9}, random_state=0)
    q90.fit(train[feats], train.y)
    return pd.DataFrame({"storm_id": held, "fips": test.fips.values, "y": test.y.values,
                         "p_severe": clf.predict_proba(test[feats])[:, 1],
                         "q90": np.clip(q90.predict(test[feats]), 0, 1)})


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    feats = feature_sets(extra, {})["F"]["feats"]
    storms = sorted(d.storm_id.unique())
    pr = pd.concat(Parallel(n_jobs=8)(delayed(fold)(d, h, feats) for h in storms), ignore_index=True)
    pr.to_parquet(CNN / "risk_predictions.parquet", index=False)

    sev = pr.y > SEVERE
    per_storm_auc = pr.groupby("storm_id").apply(
        lambda g: roc_auc_score(g.y > SEVERE, g.p_severe) if 0 < (g.y > SEVERE).sum() < len(g) else np.nan,
        include_groups=False)
    bins = pd.cut(pr.p_severe, [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
    calib = pr.groupby(bins, observed=True).agg(predicted=("p_severe", "mean"), observed=("y", lambda v: (v > SEVERE).mean()),
                                                counties=("y", "size"))
    out = {
        "auc_pooled": roc_auc_score(sev, pr.p_severe),
        "auc_per_storm_mean": per_storm_auc.mean(), "storms_with_auc": int(per_storm_auc.notna().sum()),
        "q90_exceeded_all": float((pr.y > pr.q90).mean()),
        "q90_exceeded_severe": float((pr.y[sev] > pr.q90[sev]).mean()),
        "q90_mean_for_severe": float(pr.q90[sev].mean()), "actual_mean_for_severe": float(pr.y[sev].mean()),
        "share_severe": float(sev.mean()),
        "calibration": calib.reset_index().astype({"p_severe": str}).to_dict("records"),
    }
    (CNN / "risk_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "calibration"}, indent=1, default=float))
    print(calib.round(3).to_string())


if __name__ == "__main__":
    main()
