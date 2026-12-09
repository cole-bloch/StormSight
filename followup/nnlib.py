"""PyTorch-side helpers for the unified neural models (never import XGBoost here).

frames()   for every outage storm: the forecast-time picture (t0) and the pictures 6, 12, 18 and 24 h earlier, each cut
           on the pipeline's own centre reading for that time (as homemade/latents.py does), with the centre used.
encoder()  the satellite network trained on 2000-2015 only (homemade/data/model_2000_2015.pt): it never saw any of the
           46 outage storms, so one encoder gives one feature space for all of them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "satellite"))
from common import STEP, crop_path, samples  # noqa: E402
from train import DEV, PAD, SIZE, StormNet, decode, norm  # noqa: E402

LAGS = (0, 6, 12, 18, 24)
HALF_DEG = SIZE / 2 * STEP                      # half-width of the picture in degrees (6.72)
KM = 111.19


def readings():
    a = pd.read_parquet(ROOT / "homemade/data/readings_2016_2017.parquet")
    b = pd.read_parquet(ROOT / "data/satellite/test_predictions.parquet")
    return pd.concat([a, b], ignore_index=True)


def frames():
    """-> table (storm_id, lag, time, lat_c, lon_c, clipped, r_lat, r_lon, r_vmax, r_mslp) and uint8 pictures [n, 2, 192, 192]"""
    t = pd.read_parquet(HERE / "data/table.parquet", columns=["storm_id", "own_t0"]).drop_duplicates("storm_id")
    s = samples()
    idx = {(a, b): k for k, (a, b) in enumerate(zip(s.storm_id, s.time))}
    r = readings().set_index(["storm_id", "time"])
    rows, X = [], []
    for sid, t0 in zip(t.storm_id, t.own_t0):
        for lag in LAGS:
            tm = pd.Timestamp(t0) - pd.Timedelta(hours=lag)
            k = idx.get((sid, tm))
            if k is None or (sid, tm) not in r.index or not crop_path(sid, tm).exists():
                continue
            q = r.loc[(sid, tm)]
            di = int(np.rint((s.lat.iat[k] - q.lat) / STEP)); dj = int(np.rint((q.lon - s.lon.iat[k]) / STEP))
            clipped = abs(di) > PAD or abs(dj) > PAD
            di, dj = int(np.clip(di, -PAD, PAD)), int(np.clip(dj, -PAD, PAD))
            z = np.load(crop_path(sid, tm))
            x = np.stack([z["ir"], z["wv"]])[:, PAD + di:PAD + di + SIZE, PAD + dj:PAD + dj + SIZE]
            rows.append(dict(storm_id=sid, lag=lag, time=tm, lat_c=s.lat.iat[k] - di * STEP, lon_c=s.lon.iat[k] + dj * STEP,
                             clipped=clipped, r_lat=q.lat, r_lon=q.lon, r_vmax=q.vmax_kt, r_mslp=q.mslp_mb))
            X.append(x)
    return pd.DataFrame(rows), np.stack(X)


def encoder(pretrained=True):
    net = StormNet(cin=2)
    if pretrained:
        ck = torch.load(ROOT / "homemade/data/model_2000_2015.pt", map_location="cpu")
        assert ck["train_to"] == 2015
        net.load_state_dict(ck["state"])
    return net


def encode(net, xb, lat):
    """xb normalised pictures, lat = centre latitude / 30 -> feature map [b, 256, 12, 12], pooled [b, 512], hidden [b, 256], out [b, 16]"""
    f = net.body(net.stem(xb))
    pooled = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
    h = net.head[1](net.head[0](torch.cat([pooled, lat[:, None]], 1)))
    out = net.head[3](net.head[2](h))
    return f, pooled, h, out
