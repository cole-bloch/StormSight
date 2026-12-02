"""Step 6: rerun Milestone 3's expectile-matched joint method (d') with the selected XGBoost as its center.

Uses M3/run_m3.py read-only (its load() and joint/metric functions). First checks that the old center reproduces
M3's published (d') numbers, then swaps in xgb_selection/results/test_predictions.parquet.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/joint_check.py

Writes xgb_selection/results/joint_check.csv.
"""
import sys

import numpy as np
import pandas as pd

from common import RES, ROOT, asym_loss

sys.path.insert(0, str(ROOT / "M3"))
import run_m3 as m3     # noqa: E402


def joint_metrics(d, S, center, label):
    y = d.y.to_numpy()
    sev = y >= m3.SEVERE
    J2, _ = m3.joint_samples_expectile(S, center)
    lo, hi = np.quantile(J2, .1, 0), np.quantile(J2, .9, 0)
    crps = m3.crps_samples(J2, y)
    out = []
    for L in m3.LEADS:
        m = (d.lead == L).to_numpy()
        st = m3.state_totals(d, J2, m)
        out.append(dict(center=label, lead=L, cov80=np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])),
                        width80=np.mean(hi[m] - lo[m]), crps=crps[m].mean(), auc=m3.auc(sev[m], center[m]),
                        state_cov80=st.covered.mean(), center_loss=asym_loss(y[m], center[m]).mean(),
                        center_mae=np.abs(center[m] - y[m]).mean()))
    return pd.DataFrame(out)


def main():
    d, S = m3.load()
    old = joint_metrics(d, S, d.cole.to_numpy(float), "Milestone 2 XGBoost")
    pub = pd.read_csv(ROOT / "M3/results/m3_metrics.csv")
    pub = pub[pub.method == "joint_exp"].set_index("lead")
    for k in ("cov80", "crps", "auc", "state_cov80"):
        diff = np.abs(old.set_index("lead")[k] - pub[k]).max()
        assert diff < 1e-9, f"old center does not reproduce M3 ({k}: {diff})"
    print("Old center reproduces M3's published (d') numbers.")

    new = pd.read_parquet(RES / "test_predictions.parquet").rename(columns={"lead_h": "lead"})
    j = d[m3.KEY + ["y"]].merge(new[m3.KEY + ["y", "yhat"]], on=m3.KEY, how="left", suffixes=("", "_new"),
                                validate="one_to_one")
    assert j.yhat.notna().all() and np.abs(j.y - j.y_new).max() == 0, "new predictions do not join cleanly"
    out = pd.concat([old, joint_metrics(d, S, j.yhat.to_numpy(float), "selected XGBoost")])
    out.to_csv(RES / "joint_check.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
