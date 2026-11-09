"""XGBoost baselines on the team's forecast_leads feature set, one model per lead bucket.

  xgb   : point regression (squared error) on peak_frac, the shared team baseline
  qxgb  : quantile regression at 19 levels (0.05 ... 0.95), "XGBoost with a range"

Run in its own process: XGBoost and PyTorch each load an OpenMP runtime and crash when both are in one process.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import feature_sets as fs                 # noqa: E402
from m2.data import INP, OUT, LEADS, split  # noqa: E402

QS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def main():
    train, test = split()
    L = pd.read_parquet(INP / "forecast_leads.parquet")
    p = pd.read_parquet(INP / "inputs_pairs.parquet")
    L = L.merge(p[["storm_id", "fips", "peak_frac_clipped", *fs.STATIC]], on=["storm_id", "fips"])
    cols = fs.FC_LEAD_FEATURES + fs.STATIC
    out = []
    for lead in LEADS:
        d = L[L.lead_bucket_h == lead]
        a, b = d[d.storm_id.isin(train)], d[d.storm_id.isin(test)]
        kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
        g = xgb.XGBRegressor(**kw).fit(a[cols], a.peak_frac_clipped)
        q = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=QS, **kw).fit(a[cols], a.peak_frac_clipped)
        Q = np.sort(np.clip(q.predict(b[cols]), 0, 1), axis=1)          # sort: fixes quantile crossing
        r = b[["storm_id", "fips", "lead_bucket_h"]].copy()
        r["xgb"] = np.clip(g.predict(b[cols]), 0, 1)
        for i, a_ in enumerate(QS):
            r[f"q{a_:.2f}"] = Q[:, i]
        out.append(r)
        print(f"lead {lead}: train {len(a)} rows / {a.storm_id.nunique()} storms, test {len(b)} / {b.storm_id.nunique()}")
    pd.concat(out).to_parquet(OUT / "baselines.parquet", index=False)


if __name__ == "__main__":
    main()
