"""Stage 2: the satellite network's hidden layer for every reading of the test storms (2018-2025, never seen in training).

For each 6-hourly reading the network already made (test_predictions.parquet), the picture is cut on the network's own
centre and run through the network once more; saved are the 256 numbers of its last hidden layer (what it "sees" in
the picture before turning it into wind, pressure and radii). No training here, and no NOAA value is read except the
stored crop's corner (the same as in satellite/train.py).

    .venv/bin/python homemade/latents.py     -> homemade/data/latents.parquet  (storm_id, time, z* = hidden units that vary, p000..p511 = pooled picture features)
Only PyTorch here; nothing loads XGBoost (the two crash in one process on this machine).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "satellite"))
from common import DATA, STEP  # noqa: E402
from train import DEV, StormNet, load, norm, px, window  # noqa: E402


@torch.no_grad()
def main():
    ck = torch.load(DATA / "model.pt", map_location=DEV)
    assert ck.get("frames", 1) == 1
    s, x = load(1)
    net = StormNet(cin=2).to(DEV)
    net.load_state_dict(ck["state"])
    net.eval()
    p = pd.read_parquet(DATA / "test_predictions.parquet")
    idx = {(a, b): k for k, (a, b) in enumerate(zip(s.storm_id, s.time))}
    rows, Z, P = [], [], []
    for start in range(0, len(p), 64):
        g = p.iloc[start:start + 64]
        ks, wins, lats = [], [], []
        for r in g.itertuples():
            k = idx.get((r.storm_id, r.time))
            if k is None:
                continue
            di, dj, _ = px(s, k, r.lat, r.lon)
            ks.append((r.storm_id, r.time))
            wins.append(window(x, s, k, di, dj))
            lats.append((s.lat.iat[k] - di * STEP) / 30.0)
        if not ks:
            continue
        xb = norm(torch.from_numpy(np.stack(wins)).to(DEV))
        lat = torch.tensor(np.array(lats, np.float32)).to(DEV)
        f = net.body(net.stem(xb))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3)), lat[:, None]], 1)
        z = net.head[1](net.head[0](f))
        rows += ks
        Z.append(z.cpu().numpy())
        P.append(f[:, :-1].cpu().numpy())
    Z = np.concatenate(Z)
    out = pd.DataFrame(rows, columns=["storm_id", "time"])
    out = pd.concat([out, pd.DataFrame(Z, columns=[f"z{i:03d}" for i in range(Z.shape[1])])], axis=1)
    keep = Z.std(0) > 1e-6
    out = out[["storm_id", "time"] + [c for c, k in zip([f"z{i:03d}" for i in range(Z.shape[1])], keep) if k]]
    P = np.concatenate(P)
    out = pd.concat([out, pd.DataFrame(P, columns=[f"p{i:03d}" for i in range(P.shape[1])])], axis=1)
    out.to_parquet(HERE / "data/latents.parquet", index=False)
    print(f"{len(out)} readings of {out.storm_id.nunique()} storms, {Z.shape[1]} hidden values each; "
          f"{(Z.std(0) > 1e-6).sum()} of them vary")


if __name__ == "__main__":
    main()
