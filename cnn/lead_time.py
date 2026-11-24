"""How does honest skill change as landfall gets closer?

For each lead time (hours before landfall that the NHC advisory must have been issued), the honest
forecast features are rebuilt by cnn/forecast_features.py --lead H, and the honest baseline F0 and
the full honest model F are scored leave-one-storm-out, exactly as in cnn/evaluate.py.
Storms that formed later than the requested lead use their first advisory, so the realised lead
is recorded too.

    .venv/bin/python cnn/lead_time.py          (after running forecast_features.py for each lead)
Output: data/processed/cnn/lead_time.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from evaluate import feature_sets, load_extras, run_fold
from forecast_features import FC_ALL, FC_NHC

CNN = op.PROC / "cnn"
LEADS = [12, 24, 36, 48, 72]


def main():
    base = pd.read_parquet(op.PROC / "modeling_table.parquet")
    base, extra = load_extras(base)
    base = base.drop(columns=[c for c in FC_ALL if c in base])
    rows = []
    for L in LEADS:
        f = CNN / ("forecast_storm_county.parquet" if L == 36 else f"forecast_storm_county_L{L}.parquet")
        if not f.exists():
            print(f"lead {L} h: features missing, skipped")
            continue
        fc = pd.read_parquet(f).drop(columns=["fc_advisory_issued"])
        d = base.merge(fc, on=["storm_id", "fips"], how="left")
        d[FC_NHC] = d[FC_NHC].fillna(0)
        sets = feature_sets(extra, {})
        storms = sorted(d.storm_id.unique())
        for name in ("F0", "F"):
            res = Parallel(n_jobs=8)(delayed(run_fold)(d, h, name, sets[name], {}) for h in storms)
            per = pd.DataFrame([r[0] for r in res])
            sp = per.spearman.dropna().to_numpy()
            bs = np.random.default_rng(0).choice(sp, (2000, len(sp))).mean(1)
            rows.append({"lead_h": L, "model": name, "spearman": sp.mean(), "spearman_lo": np.percentile(bs, 2.5),
                         "spearman_hi": np.percentile(bs, 97.5), "mae": per.mae.mean(),
                         "realised_lead_median_h": fc.groupby("storm_id").fc_lead_h.first().median()})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(CNN / "lead_time.csv", index=False)


if __name__ == "__main__":
    main()
