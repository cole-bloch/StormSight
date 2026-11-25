"""The 20-input version of the final three-model blend (see "Batch AE" in cnn/EXPERIMENTS_LOG.md).

The final models of the overnight experiments use 55 inputs per county. Feature tests
(cnn/overnight_scripts/feature_tests.py) showed that about 20 carry the model: each of the 20 below ranks in the
XGBoost's top 20 by training gain in at least 30 of the 46 leave-one-storm-out folds (the next best: 15 folds).
The list was chosen using all 46 storms, so scores of these models are slightly flattering.

    A20   XGBoost trained on the true track, averaged over 200 simulated tracks   (was S+GE+H2:RCT-MC)
    B20   storm transformer on the forecast                                       (was TF_ge)
    C20   storm transformer trained on the true track, averaged over 50 tracks    (was TFT-MC_storm+X)
    FINAL20_3way   their equal-weight average                                     (was FINAL_S_3way)

The distance to the track is not among the 20 (the signed distance contains it), so the Monte Carlo models
recompute four track inputs per simulated track instead of five.

    .venv/bin/python cnn/reduced20.py xgb       A20 and the single-forecast XGBoost; writes the transformer tables
    .venv/bin/python cnn/storm_transformer.py --stage train --variant attn --dir transformer_20      (B20)
    .venv/bin/python cnn/reduced20.py tft       C20 (PyTorch only: never in one process with XGBoost)
    .venv/bin/python cnn/reduced20.py score
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

HISTORY = ["h2_quiet_mean", "h2_mean_1y", "h2_recent90", "h2_mean_all", "h_mean", "h_days_01", "h_days_1", "h_days_5"]
GUSTS = ["ge_gust_max", "ge_gust_max9", "ge_h20", "ge_h25"]
STORM = ["fc_p50", "fc_track_vmax_kt", "fc_vmax_now_kt", "fc_pmin_now_mb", "fc_lead_h"]
TRACK_FC = ["fc_signed_dist_km", "fc_speed_kmh", "fc_vmax_near_kt"]
F20 = HISTORY + GUSTS + STORM + TRACK_FC
# for the Monte Carlo models: 16 fixed inputs + 4 track inputs that come from the true or a simulated track
Z16 = HISTORY + GUSTS + ["fc_p50", "fc_vmax_now_kt", "fc_pmin_now_mb", "fc_lead_h"]
G4 = ["g_signed_km", "g_speed_kmh", "g_vmax_near", "g_track_vmax"]
G4_FC = ["fc_signed_dist_km", "fc_speed_kmh", "fc_vmax_near_kt", "fc_track_vmax_kt"]
G4_BT = ["signed_dist_km", "speed_kmh", "vmax_kt_near", "track_vmax_kt"]
N_TRACKS, N_TRACKS_TF = 200, 50


def _fold(d, S, held):
    from evaluate import fit_xgb, predict
    tr, te = d[d.storm_id != held], d[d.storm_id == held]
    m = fit_xgb(tr[Z16].join(tr[G4_BT].set_axis(G4, axis=1)).assign(y=tr.y), Z16 + G4, "log", False)
    if held in S:
        n = len(S[held])
        big = pd.concat([te[Z16]] * n, ignore_index=True)
        big[G4] = S[held].reshape(-1, 4)
        p = predict(m, big[Z16 + G4], "log").reshape(n, -1).mean(0)
    else:                                                  # no advisory track: the single forecast
        p = predict(m, te[Z16].join(te[G4_FC].set_axis(G4, axis=1))[Z16 + G4], "log")
    return pd.DataFrame({"storm_id": held, "fips": te.fips.values, "y": te.y.values, "pred": p})


def stage_xgb():
    from joblib import Parallel, delayed
    import mc_tracks as T
    from lab import CNN, KEY, LAB, loso, save, score
    d = pd.read_parquet(LAB / "table_storm_final.parquet")
    assert len(F20) == 20 and len(set(Z16 + G4_FC)) == 20 and set(Z16 + G4_FC) == set(F20)
    loso(d, F20, "XGB20")
    score("XGB20", "XGB20", "Q2_S+GE+H2", note="20 inputs: single-forecast XGBoost (compare: the same with 55 inputs)")
    S = {sid: s["mc"][:, :, 1:] for sid, s in T.build(d, 1.0, N_TRACKS, 1).items() if s["mc"] is not None}
    res = pd.concat(Parallel(n_jobs=8)(delayed(_fold)(d, S, h) for h in sorted(d.storm_id.unique())), ignore_index=True)
    save(res, "A20")
    score("A20", "A20", "S+GE+H2:RCT-MC", note="20 inputs: true-track Monte Carlo XGBoost (compare: 55 inputs)")
    # tables for the two transformers
    t = pd.read_parquet(CNN / "transformer/table.parquet")[KEY + ["lat", "lon", "target"]]
    out = CNN / "transformer_20"
    out.mkdir(exist_ok=True)
    d[KEY + ["y", "fc_p34"] + F20].merge(t, on=KEY).to_parquet(out / "table.parquet", index=False)
    (out / "feats.txt").write_text("\n".join(F20))
    dd, _, S50, _, w = pickle.loads((LAB / "tft_storm+X.pkl").read_bytes())
    (LAB / "tft_storm+X20.pkl").write_bytes(pickle.dumps((dd, Z16, {k: v[:, :, 1:] for k, v in S50.items()}, G4_FC, w)))


def stage_tft():
    import transformer_mc as tm
    tm.G_BT = G4_BT
    tm.main("storm+X20", 3)


def stage_score():
    from lab import CNN, LAB, blend, load, save, score
    save(pd.read_parquet(CNN / "transformer_20/pred_attn.parquet"), "B20")
    save(load("TFT-MC_storm+X20"), "C20")
    score("B20", "B20", "TF_ge", note="20 inputs: storm transformer on the forecast (compare: 55 inputs)")
    score("C20", "C20", "TFT-MC_storm+X", note="20 inputs: true-track Monte Carlo transformer (compare: 55 inputs)")
    blend(["A20", "B20", "C20"], "FINAL20_3way")
    score("FINAL20_3way", "FINAL20_3way", "FINAL_S_3way", note="20 inputs: equal-weight blend of A20, B20, C20 (compare: 55-input blend)")
    score("FINAL20_3way", "FINAL20_3way vs REF+TF", "REF+TF", record=False)
    score("FINAL20_3way", "FINAL20_3way vs REF", "REF", record=False)


if __name__ == "__main__":
    {"xgb": stage_xgb, "tft": stage_tft, "score": stage_score}[sys.argv[1]]()
