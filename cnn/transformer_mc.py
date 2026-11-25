"""The storm transformer trained on the true track and averaged over simulated forecast tracks.

Combines the two things that helped: the storm transformer (cnn/storm_transformer.py: every county of a storm is a
token and counties attend to each other) and the Monte Carlo treatment of forecast error (cnn/mc_tracks.py,
cnn/mc_rolling.py). The network is trained with the five track inputs taken from the best track of the training
storms; for the held-out storm it predicts once per simulated track (all counties of one simulated track together,
so the storm stays one coherent event) and the predictions are averaged.

    --protocol storm    the report's rule: one advisory per storm, 36 h before landfall
    --protocol county   per-county lead (cnn/rolling_features.py)

Outputs (cnn/lab.py format) in data/processed/cnn/lab/: pred_TFT-MC_<protocol>.parquet (averaged over tracks),
pred_TFT-PLUG_<protocol>.parquet (same network, single forecast).

    .venv/bin/python cnn/transformer_mc.py --stage data --protocol storm [--n 50]
    .venv/bin/python cnn/transformer_mc.py --stage train --protocol storm [--seeds 3]
"""
import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

# PyTorch and XGBoost crash when loaded in one process on this machine, so the data stage (which imports the
# XGBoost-based helpers) and the training stage (PyTorch) run as separate processes, as in storm_transformer.py.
CNN = op.PROC / "cnn"
LAB = CNN / "lab"
KEY = ["storm_id", "fips"]

EPS = 1e-3
G_BT = ["dist_km", "signed_dist_km", "speed_kmh", "vmax_kt_near", "track_vmax_kt"]


def setup(protocol, n, scale, extra=False):
    from lab import base
    if protocol == "county":
        import mc_rolling as M
        d, Z = M.table()
        S = M.samples(d, scale, n)
        g_fc, w = M.G_RC, "rc_p34"
    else:
        import mc_tracks as M
        d, _ = base()
        Z = M.Z
        S = {sid: s["mc"] for sid, s in M.build(d, scale, n, 1).items() if s["mc"] is not None}
        g_fc, w = ["fc_dist_km", "fc_signed_dist_km", "fc_speed_kmh", "fc_vmax_near_kt", "fc_track_vmax_kt"], "fc_p34"
    if extra:                       # the sharper outage history and the GEFS gust forecast (overnight log, batches K and Q)
        from gefs_features import GE
        from history2_features import H2
        ge = "gefs_rolling_storm_county.parquet" if protocol == "county" else "gefs_storm_county.parquet"
        d = d.merge(pd.read_parquet(CNN / "history2_storm_county.parquet"), on=KEY, how="left")
        d = d.merge(pd.read_parquet(CNN / ge)[KEY + GE], on=KEY, how="left")
        Z = Z + H2 + GE
    ll = pd.read_parquet(CNN / "transformer/table.parquet")[KEY + ["lat", "lon"]]
    d = d.merge(ll, on=KEY, how="left")
    return d, Z, S, g_fc, w


def stage_data(protocol, n, scale, extra):
    import pickle
    (LAB / f"tft_{protocol}{'+X' if extra else ''}.pkl").write_bytes(pickle.dumps(setup(protocol, n, scale, extra)))


def main(protocol, seeds):
    import pickle
    import torch
    import storm_transformer as st
    torch.set_num_threads(4)
    d, Z, S, g_fc, wcol = pickle.loads((LAB / f"tft_{protocol}.pkl").read_bytes())
    XZ = d[Z].to_numpy(np.float64)
    GT, GF = d[G_BT].to_numpy(np.float64), d[g_fc].to_numpy(np.float64)
    target = np.log10(d.y.to_numpy() + EPS).astype(np.float32)
    idx = d.groupby("storm_id").indices
    pos = {s: st.fourier_pos(d.lat.values[r], d.lon.values[r], np.nan_to_num(d[wcol].values[r])) for s, r in idx.items()}
    storms = sorted(idx)
    out_mc, out_plug, t0 = [], [], time.time()
    for i, h in enumerate(storms):
        rest = [s for s in storms if s != h]
        val = [s for s in rest if zlib.crc32((h + s).encode()) % 9 == 0][:5] or rest[:5]
        fit = [s for s in rest if s not in val]
        tr = np.concatenate([idx[s] for s in fit])
        Xt = np.c_[XZ, GT]
        mu, sd = np.nanmean(Xt[tr], 0), np.nanstd(Xt[tr], 0) + 1e-6
        km = np.isnan(np.c_[XZ, GF][tr]).any(0) | np.isnan(Xt[tr]).any(0)

        def enc(X):
            z = (X - mu) / sd
            m = np.isnan(z)
            return np.concatenate([np.clip(np.nan_to_num(z), -5, 5), m[:, km]], 1).astype(np.float32)
        data = {s: {"rows": idx[s], "x": enc(Xt[idx[s]]), "pos": pos[s], "y": target[idx[s]]} for s in rest}
        r = idx[h]
        data[h] = {"rows": r, "x": enc(np.c_[XZ[r], GF[r]]), "pos": pos[h], "y": target[r]}
        if h in S:
            for k in range(len(S[h])):
                data[f"{h}#{k}"] = {"rows": r, "x": enc(np.c_[XZ[r], S[h][k]]), "pos": pos[h], "y": target[r]}
        plug, mc = [], []
        for sd_ in range(seeds):
            net, run = st.train_fold(data, data[h]["x"].shape[1], fit, val, "attn", 1000 * i + sd_, None)
            with torch.no_grad():
                p = np.clip(10 ** run(h, False)[0].numpy() - EPS, 0, 1)
                plug.append(p)
                mc.append(np.mean([np.clip(10 ** run(f"{h}#{k}", False)[0].numpy() - EPS, 0, 1) for k in range(len(S[h]))], 0)
                          if h in S else p)
        f = lambda p: pd.DataFrame({"storm_id": h, "fips": d.fips.values[r], "y": d.y.values[r], "pred": np.mean(p, 0)})
        out_plug.append(f(plug)); out_mc.append(f(mc))
        print(f"{i + 1}/{len(storms)} {h}: {time.time() - t0:.0f} s", flush=True)
    pd.concat(out_mc, ignore_index=True).to_parquet(LAB / f"pred_TFT-MC_{protocol}.parquet", index=False)
    pd.concat(out_plug, ignore_index=True).to_parquet(LAB / f"pred_TFT-PLUG_{protocol}.parquet", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=["storm", "county"], default="storm")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--stage", choices=["data", "train"], required=True)
    ap.add_argument("--extra", action="store_true", help="add the sharper history and GEFS gusts (outputs get '+X')")
    a = ap.parse_args()
    if a.stage == "data":
        stage_data(a.protocol, a.n, a.scale, a.extra)
    else:
        main(a.protocol + ("+X" if a.extra else ""), a.seeds)
