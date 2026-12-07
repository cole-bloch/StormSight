"""Run the trained U-Net on the 46 storms' frames, each storm by the fold model that never saw it in training.

Needs only the satellite frames (fetch_gridsat.py) and the five saved models, no labels and no NOAA record beyond the
list of frame times.

    .venv/bin/python boundary/predict.py   -> data/processed/boundary/pred_v4/YYYYMMDDHH.npz (four area maps + centre map)
"""
import numpy as np
import pandas as pd
import torch

from common import FRAMES, OUT, best_tracks, grid, storm_times
from train import DEV, H3, HEADS, UNet, predict

PRED = OUT / "pred_v4"


def main():
    PRED.mkdir(exist_ok=True)
    have = {pd.to_datetime(p.stem, format="%Y%m%d%H") for p in FRAMES.glob("*.npz")}
    tbs = {s: [t for t in ts if {t, t - H3, t - 2 * H3} <= have] for s, ts in storm_times(best_tracks()).items()}
    need = sorted({t - j * H3 for ts in tbs.values() for t in ts for j in range(3)})
    idx = {t: i for i, t in enumerate(need)}
    lat, lon, _ = grid()
    x = np.zeros((len(need), 2, len(lat), len(lon)), np.uint8)
    for t, i in idx.items():
        f = np.load(FRAMES / f"{t:%Y%m%d%H}.npz")
        x[i, 0], x[i, 1] = f["ir"], f["wv"]
    for k in range(5):
        ck = torch.load(OUT / f"model_v4_fold{k}.pt", map_location=DEV)
        assert not ck["static"]
        net = UNet(in_ch=6, width=ck["width"]).to(DEV)
        net.load_state_dict(ck["state"])
        times = sorted({t for s in ck["test_storms"] for t in tbs.get(s, [])})
        for t, p in predict(net, x, idx, times).items():
            np.savez_compressed(PRED / f"{t:%Y%m%d%H}.npz", **{hd: p[j] for j, hd in enumerate(HEADS)}, centre=p[len(HEADS)])
        print(f"fold {k}: {len(ck['test_storms'])} storms, {len(times)} frames", flush=True)


if __name__ == "__main__":
    main()
