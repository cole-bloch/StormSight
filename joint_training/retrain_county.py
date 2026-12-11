"""Retrain the county U-Net from scratch, as cnn/train_pretext.py (same network, data, split, loss, optimiser, learning
rate schedule, 30 epochs, effective batch 16), with one change for this 8 GB laptop: each batch of 16 tiles is run as
two halves of 8 whose gradients are added before the update (half the GPU memory; BatchNorm sees 8 tiles, about 500k
pixels per channel, instead of 16). Anthony's best.pt was never committed, so the network has to be retrained here.

    env PYTHONPATH=joint_training/.torch .venv/bin/python joint_training/retrain_county.py
        -> data/processed/cnn/pretext/best.pt, last.pt (what joint training loads); joint_training/logs/pretext_history.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cnn"))
import train_pretext as TP  # noqa: E402

EPOCHS, BATCH, HALF, LR, WIDTH, WORKERS = 30, 16, 8, 2e-3, 32, 3


def main():
    TP.OUT.mkdir(parents=True, exist_ok=True)
    train_keys, val_keys = TP.split_keys()
    TP.band_stats(train_keys)                       # the committed band_stats.json (Anthony's) is reused
    print(f"device {TP.DEV}; {len(train_keys)} train tiles, {len(val_keys)} val tiles", flush=True)
    torch.manual_seed(0)
    tl = DataLoader(TP.Tiles(train_keys, True), BATCH, shuffle=True, num_workers=WORKERS, drop_last=True, persistent_workers=True)
    vl = DataLoader(TP.Tiles(val_keys, False), HALF, num_workers=WORKERS, persistent_workers=True)
    net = TP.UNet(width=WIDTH).to(TP.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * len(tl), pct_start=0.1)
    hist, best = [], float("inf")
    for ep in range(1, EPOCHS + 1):
        net.train()
        t0, run = time.time(), np.zeros(2)
        for i, (x, lc, chm) in enumerate(tl):
            opt.zero_grad(set_to_none=True)
            for a in range(0, BATCH, HALF):
                xb, lb, cb = x[a:a + HALF].to(TP.DEV), lc[a:a + HALF].to(TP.DEV), chm[a:a + HALF].to(TP.DEV)
                l_lc, l_chm, *_ = TP.losses(net, xb, lb, cb)
                ((l_lc + l_chm) * HALF / BATCH).backward()
                run += [l_lc.item() * HALF / BATCH, l_chm.item() * HALF / BATCH]
            opt.step()
            sched.step()
            if ep == 1 and i == 20:
                print(f"  {(time.time() - t0) / 21:.2f} s per batch of {BATCH}; epoch ~{(time.time() - t0) / 21 * len(tl) / 60:.0f} min", flush=True)
        ev = TP.evaluate(net, vl)
        row = {"epoch": ep, "train_lc_loss": run[0] / len(tl), "train_chm_loss": run[1] / len(tl),
               **{k: v for k, v in ev.items() if k != "iou"}, "minutes": (time.time() - t0) / 60}
        hist.append(row)
        pd.DataFrame(hist).to_csv(HERE / "logs/pretext_history.csv", index=False)
        ck = {"model": net.state_dict(), "config": net.config, "epoch": ep, "metrics": ev}
        torch.save(ck, TP.OUT / "last.pt")
        if ev["val_loss"] < best:
            best = ev["val_loss"]
            torch.save(ck, TP.OUT / "best.pt")
        print(f"epoch {ep:2d}: train lc {row['train_lc_loss']:.3f} chm {row['train_chm_loss']:.3f} | val acc {ev['val_acc']:.3f} "
              f"mIoU {ev['val_miou']:.3f} canopy MAE {ev['val_chm_mae_m']:.2f} m | {row['minutes']:.1f} min", flush=True)
    print("per-class IoU (last epoch):", ev["iou"])


if __name__ == "__main__":
    main()
