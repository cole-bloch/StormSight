"""A second copy of the satellite network for the 2016-2017 storms.

The main network (satellite/train.py) is trained on 2000-2017 and tested on 2018-2025, so it cannot fairly read the
eight outage storms of 2016-2017. This script trains the SAME network, same code and settings, on 2000-2015 only and
follows every 2016-2017 storm with it. Answer key: HURDAT2 (NOAA's post-season record), as in the main network.
Nothing in the main repository is overwritten.

    .venv/bin/python homemade/sat_early.py     -> homemade/data/model_2000_2015.pt, readings_2016_2017.parquet
Only PyTorch here.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "satellite"))
from common import STEP  # noqa: E402
from train import DEV, SHIFT, StormNet, analyse, load, loss_fn, norm, targets, track, window  # noqa: E402

EPOCHS, BATCH, LR, SEED = 40, 64, 1e-3, 0


def main():
    s, x = load(1)
    y = targets(s)
    yr = s.time.dt.year.to_numpy()
    train, test = np.flatnonzero(yr <= 2015), (yr >= 2016) & (yr <= 2017)
    print(f"{len(train)} training samples ({s.storm_id[yr <= 2015].nunique()} storms, 2000-2015), {test.sum()} samples of "
          f"{s.storm_id[test].nunique()} storms of 2016-2017 to read, device {DEV}", flush=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = StormNet(cin=2).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * (len(train) // BATCH), pct_start=0.1)
    check, t0 = np.flatnonzero(test)[::5], time.time()
    for ep in range(EPOCHS):
        net.train()
        order = rng.permutation(train)
        for b in range(0, len(order) - BATCH + 1, BATCH):
            ks = order[b:b + BATCH]
            di, dj = rng.integers(-SHIFT, SHIFT + 1, len(ks)), rng.integers(-SHIFT, SHIFT + 1, len(ks))
            xb = norm(torch.from_numpy(np.stack([window(x, s, k, a, c) for k, a, c in zip(ks, di, dj)])).to(DEV))
            lat = torch.from_numpy(((s.lat.to_numpy()[ks] - di * STEP) / 30.0).astype(np.float32)).to(DEV)
            off = torch.from_numpy(np.column_stack([-di, -dj]).astype(np.float32) / SHIFT).to(DEV)
            loss, _ = loss_fn(net(xb, lat), off, torch.from_numpy(y[ks]).to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
        if (ep + 1) % 5 == 0:
            net.eval()
            z = np.zeros(64, int)
            a = [analyse(net, x, s, check[i:i + 64], z[:len(check[i:i + 64])], z[:len(check[i:i + 64])]) for i in range(0, len(check), 64)]
            mae = float(np.abs(np.concatenate([v["vmax_kt"] for v in a]) - s.vmax_kt.to_numpy()[check]).mean())
            print(f"epoch {ep + 1}: 2016-17 wind error {mae:.1f} kt ({(time.time() - t0) / 60:.1f} min)", flush=True)
    torch.save({"state": net.state_dict(), "train_to": 2015, "epochs": EPOCHS, "seed": SEED, "frames": 1}, HERE / "data/model_2000_2015.pt")
    pred = track(net, x, s, test)
    pred.to_parquet(HERE / "data/readings_2016_2017.parquet", index=False)
    m = pred.merge(s[["storm_id", "time", "lat", "lon", "vmax_kt"]], on=["storm_id", "time"], suffixes=("", "_true"))
    km = np.hypot((m.lat - m.lat_true) * 111.19, (m.lon - m.lon_true) * 111.19 * np.cos(np.radians(m.lat_true)))
    print(f"followed {pred.storm_id.nunique()} storms, {len(pred)} readings; position error mean {km.mean():.0f} km, "
          f"wind error {np.abs(m.vmax_kt - m.vmax_kt_true).mean():.1f} kt; lost the storm in {pred.lost.mean():.1%}")


if __name__ == "__main__":
    main()
