"""The best single XGBoost outage model of the project, self-contained.

Predicts, for each county near a landfalling Atlantic storm, the peak share of customers without power (EAGLE-I),
using only information available about 36 hours before landfall. Scored leaving one storm out (46 storms, 10,567
storm-county pairs): rank correlation 0.570, mean absolute error 0.076.

What makes it the best version ("true-track Monte Carlo + GEFS gusts + sharper outage history"):
    - 50 context inputs per county (features.txt): customers and population, utility, vulnerability, grid, coast and
      elevation data, the county's own outage history, NHC wind probabilities, soil moisture, the storm's state at
      advisory time, and the gust forecast of NOAA's GEFS weather model.
    - 5 track inputs: distance and signed distance to the storm track, storm speed, peak wind at closest approach,
      strongest wind on the track.
    - It is trained on where each past storm really went (bt_* columns), which gives a clean wind-to-outage relation.
    - For the storm being predicted only the forecast exists, so it is run on 200 simulated tracks around the official
      forecast (simulated_tracks.npz: storm -> [200 tracks, counties, 5 track inputs]) and the 200 predictions are
      averaged. A storm without an advisory track uses the single forecast (fc_* columns).

Files here were exported from the full outage pipeline (git commit 3c728ba, folder cnn/), which built table.parquet
from EAGLE-I, HURDAT2, NHC advisories, GEFS and county data, and drew the simulated tracks.

    .venv/bin/python outage/best_xgboost.py   -> outage/predictions.parquet and the scores printed
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, tree_method="hist", n_jobs=1)
EPS = 1e-3                                   # the model learns log10(share + EPS)
G = ["g_dist_km", "g_signed_km", "g_speed_kmh", "g_vmax_near", "g_track_vmax"]
G_FC = ["rc_dist_km", "rc_signed_dist_km", "rc_speed_kmh", "rc_vmax_near_kt", "rc_track_vmax_kt"]      # from the forecast track
G_BT = ["dist_km", "signed_dist_km", "speed_kmh", "vmax_kt_near", "track_vmax_kt"]                     # from the true track


def fold(d, Z, tracks, held):
    tr, te = d[d.storm_id != held], d[d.storm_id == held]
    x = tr[Z].join(tr[G_BT].set_axis(G, axis=1))
    m = xgb.XGBRegressor(**XGB_PARAMS, random_state=0).fit(x, np.log10(tr.y + EPS))
    predict = lambda x: np.clip(10 ** m.predict(x[Z + G]) - EPS, 0, 1)
    if held in tracks:
        n = len(tracks[held])
        big = pd.concat([te[Z]] * n, ignore_index=True)
        big[G] = tracks[held].reshape(-1, 5)
        p = predict(big).reshape(n, -1).mean(0)
    else:
        p = predict(te[Z].join(te[G_FC].set_axis(G, axis=1)))
    return pd.DataFrame({"storm_id": held, "fips": te.fips.values, "y": te.y.values, "pred": p})


def main():
    d = pd.read_parquet(HERE / "table.parquet")
    Z = (HERE / "features.txt").read_text().split()
    z = np.load(HERE / "simulated_tracks.npz")
    tracks = {k: z[k] for k in z.files}
    pred = pd.concat(Parallel(n_jobs=8)(delayed(fold)(d, Z, tracks, h) for h in sorted(d.storm_id.unique())), ignore_index=True)
    pred.to_parquet(HERE / "predictions.parquet", index=False)
    rho = [spearmanr(g.y, g.pred).statistic for _, g in pred.groupby("storm_id") if g.y.nunique() > 1 and len(g) >= 5]
    mae = [np.abs(g.y - g.pred).mean() for _, g in pred.groupby("storm_id")]
    print(f"{pred.storm_id.nunique()} storms, {len(pred)} storm-county pairs, {len(Z) + len(G)} inputs")
    print(f"rank correlation (mean over storms) {np.mean(rho):.4f}   mean absolute error {np.mean(mae):.4f}   "
          f"AUC for outages over 20% {roc_auc_score(pred.y > 0.2, pred.pred):.3f}")


if __name__ == "__main__":
    main()
