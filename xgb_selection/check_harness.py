"""Harness check, run first: refitting Cole's Milestone 2 XGBoost (alpha = 2, all 63 features, train <= 2020,
early stopping on 2021) through common.fit must reproduce the saved Milestone 2 test predictions and metrics.

No choice depends on this script; it only confirms the code matches Milestone 2. It also checks that the
single-thread fits used in CV give the same model as the 4-thread fits used in Milestone 2.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/check_harness.py
"""
import sys

import numpy as np
import pandas as pd

from common import RES, ROOT, LEADS, fit, load_all, predict, rm

TOL = 1e-5


def main():
    D = load_all()
    old = pd.read_parquet(ROOT / "Cole_Milestone_2/test_predictions.parquet")
    old = old[(old.model == "XGBoost") & (old.alpha == 2)]
    res = pd.read_csv(ROOT / "Cole_Milestone_2/results.csv")
    res = res[(res.model == "XGBoost") & (res.alpha == 2) & (res.subset == "all test")]
    rows, ok = [], True
    for L in LEADS:
        d = D[L]
        tr, va, te = (d["split"] == s for s in ("train", "val", "test"))
        preds = {}
        for nj in (4, 1):
            m = fit(d["X"][tr], d["y"][tr], d["X"][va], d["y"][va], d["cols"], n_jobs=nj)
            preds[nj] = predict(m, d["X"])
        p = d["pairs"][te][["storm_id", "fips"]].assign(new=preds[4][te])
        j = p.merge(old[old.lead_h == L][["storm_id", "fips", "yhat"]], on=["storm_id", "fips"], validate="one_to_one")
        assert len(j) == te.sum(), "row mismatch with Milestone 2 predictions"
        met = rm.metrics(d["y"][te], preds[4][te])
        r = res[res.lead_h == L].iloc[0]
        row = dict(lead=L, n_test=int(te.sum()), max_diff_vs_m2_preds=float(np.abs(j.new - j.yhat).max()),
                   max_diff_1_vs_4_threads=float(np.abs(preds[1] - preds[4]).max()),
                   **{f"{k}_new": v for k, v in met.items()},
                   **{f"{k}_m2": r[f"{k}_mean"] for k in met})
        row["metrics_max_diff"] = max(abs(row[f"{k}_new"] - row[f"{k}_m2"]) for k in met)
        ok &= row["max_diff_vs_m2_preds"] < TOL and row["metrics_max_diff"] < TOL
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "harness_check.csv", index=False)
    print(out[["lead", "n_test", "max_diff_vs_m2_preds", "metrics_max_diff", "max_diff_1_vs_4_threads",
               "auc_new", "auc_m2"]].to_string(index=False))
    print("\nHARNESS CHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
