"""Monte Carlo over forecast error, under the per-county lead time of cnn/rolling_features.py.

Same idea as cnn/mc_tracks.py (TRUTH-MC): learn the wind -> outage relation from the best track of past storms,
then predict a new storm by averaging over simulated tracks around the forecast. Here each county's forecast is
the advisory issued 36 h before the storm is forecast to reach it, so the simulated errors are those of a
~36-48 h forecast for every county instead of 60-90 h for the inland ones.

    RC         train and predict on the per-county-lead forecast features (= B3_rolling_v2 of the log)
    RC-MC      the RC model averaged over the simulated tracks
    RCT-PLUG   trained on the best track, predicting from the single per-county forecast
    RCT-MC     trained on the best track, averaged over the simulated tracks

    .venv/bin/python cnn/mc_rolling.py [--scale 1.0] [--n 200]
Predictions go to data/processed/cnn/lab/pred_<name>_s<scale>.parquet and are scored with cnn/lab.py.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import CNN, KEY, LAB, base, save, score
from mc_tracks import geometry, perturb
from evaluate import fit_xgb, predict

G = ["g_dist_km", "g_signed_km", "g_speed_kmh", "g_vmax_near", "g_track_vmax"]
G_RC = ["rc_dist_km", "rc_signed_dist_km", "rc_speed_kmh", "rc_vmax_near_kt", "rc_track_vmax_kt"]
G_BT = ["dist_km", "signed_dist_km", "speed_kmh", "vmax_kt_near", "track_vmax_kt"]
CTX = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]


def table(tag=""):
    d, FH = base()
    r = pd.read_parquet(CNN / f"rolling_storm_county{tag}.parquet")
    d = d.merge(r, on=KEY, how="left")
    d[["rc_p34", "rc_p50", "rc_p64"]] = d[["rc_p34", "rc_p50", "rc_p64"]].fillna(0)
    Z = [c for c in FH if not c.startswith("fc_") or c == "fc_soil_moisture"] + CTX
    return d, Z


def samples(d, scale, n, tag=""):
    """storm -> (n, counties, 5) geometry from simulated tracks around each county's own advisory."""
    tr = pickle.loads((CNN / f"rolling_tracks{tag}.pkl").read_bytes())
    rng = np.random.default_rng(0)
    out = {}
    for sid, g in d.groupby("storm_id"):
        if sid not in tr:
            continue
        t = tr[sid]
        assert (t["fips"] == g.fips.to_numpy()).all()
        P = g[["cx", "cy"]].to_numpy()
        S = np.full((n, len(g), 5), np.nan)
        for k in np.unique(t["pick"]):
            a, m = t["adv"][k], t["pick"] == k
            S[:, m] = np.stack([geometry(P[m], *perturb(a["F"], a["vmax"], a["tau"], rng, scale), a["T"]) for _ in range(n)])
        out[sid] = S
    return out


def fold(d, Z, S, held):
    tr, te = d[d.storm_id != held], d[d.storm_id == held]
    fc_tr = tr[Z].join(tr[G_RC].set_axis(G, axis=1)).assign(y=tr.y)
    bt_tr = tr[Z].join(tr[G_BT].set_axis(G, axis=1)).assign(y=tr.y)
    te1 = te[Z].join(te[G_RC].set_axis(G, axis=1))
    m_fc, m_bt = fit_xgb(fc_tr, Z + G, "log", False), fit_xgb(bt_tr, Z + G, "log", False)
    p = {"RC": predict(m_fc, te1[Z + G], "log"), "RCT-PLUG": predict(m_bt, te1[Z + G], "log")}
    if held in S:
        n = len(S[held])
        big = pd.concat([te[Z]] * n, ignore_index=True)
        big[G] = S[held].reshape(-1, 5)
        p["RC-MC"] = predict(m_fc, big[Z + G], "log").reshape(n, -1).mean(0)
        q = predict(m_bt, big[Z + G], "log").reshape(n, -1)
        p["RCT-MC"] = q.mean(0)
        p["RCT-MCq75"], p["RCT-MCq90"] = np.percentile(q, 75, 0), np.percentile(q, 90, 0)   # "bad case" over the tracks
        p["RCT-MClog"] = 10 ** np.log10(q + 1e-3).mean(0) - 1e-3
    else:
        p["RC-MC"], p["RCT-MC"] = p["RC"], p["RCT-PLUG"]
        p["RCT-MCq75"] = p["RCT-MCq90"] = p["RCT-MClog"] = p["RCT-PLUG"]
    return pd.DataFrame({"storm_id": held, "fips": te.fips.values, "y": te.y.values, **p})


def main(scale, n, lead=36):
    tag = "" if lead == 36 else f"_L{lead}"
    d, Z = table(tag)
    S = samples(d, scale, n, tag)
    res = pd.concat(Parallel(n_jobs=8)(delayed(fold)(d, Z, S, h) for h in sorted(d.storm_id.unique())), ignore_index=True)
    for c in ("RC", "RC-MC", "RCT-PLUG", "RCT-MC", "RCT-MCq75", "RCT-MCq90", "RCT-MClog"):
        nm = f"{c}{tag}_s{scale}"
        save(res.rename(columns={c: "pred"}), nm)
        score(nm, nm, "REF", note=f"PER-COUNTY LEAD {lead} h, Monte Carlo error scale {scale}: {c}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--lead", type=int, default=36, help="hours of forecast notice per county (rolling_features.py --lead)")
    a = ap.parse_args()
    main(a.scale, a.n, a.lead)
