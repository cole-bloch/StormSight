"""Train a U-Net from scratch on free per-pixel labels (the "pretext" task).

Input: a 12-band Sentinel-2 L2A tile (256 x 256 at 10 m). Two outputs for every pixel:
    land cover   ESA WorldCover 2021, 11 classes (cross-entropy; no-data pixels ignored)
    tree height  Meta / WRI canopy height in metres (smooth L1 on height / 10; no-data ignored)

Every labelled pixel is a training example, so ~13k tiles give ~850M labelled pixels, which is
what makes training from scratch realistic. The trained encoder is later frozen and used to
describe tiles for the outage model (cnn/embed_tiles.py --model pretext).

Counties are split 85 / 15 into train / validation by a hash of the FIPS code, so a county's
tiles never appear in both. The checkpoint with the lowest validation loss is kept.

Outputs in data/processed/cnn/pretext/: best.pt, last.pt, history.csv, band_stats.json

    .venv/bin/python cnn/train_pretext.py [--epochs 30] [--batch 16]
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
CNN = ROOT / "data/processed/cnn"
OUT = CNN / "pretext"
LC_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
LC_NAMES = ["tree", "shrub", "grass", "crop", "built-up", "bare", "snow", "water", "wetland", "mangrove", "moss"]
IGNORE = 255
LUT = np.full(256, IGNORE, np.uint8)
for i, c in enumerate(LC_CODES):
    LUT[c] = i
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ data

def band_stats(keys, n=400):
    """Per-band mean / std of log1p(reflectance), from a random sample of training tiles."""
    path = OUT / "band_stats.json"
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng(0)
    vals = []
    for f, k in [keys[i] for i in rng.choice(len(keys), min(n, len(keys)), replace=False)]:
        x = np.load(CNN / f"tiles/{f}_{k}.npz")["x"][:, ::8, ::8].astype(np.float32)
        vals.append(np.log1p(x).reshape(12, -1))
    v = np.concatenate(vals, 1)
    stats = {"mean": v.mean(1).tolist(), "std": v.std(1).tolist()}
    path.write_text(json.dumps(stats))
    return stats


_STATS = None


def normalise(x):
    """x: (b, 12, H, W) tensor of reflectance x 10000 -> standardised log reflectance."""
    global _STATS
    if _STATS is None:
        _STATS = json.loads((OUT / "band_stats.json").read_text())
    m = torch.tensor(_STATS["mean"], device=x.device).view(1, -1, 1, 1)
    s = torch.tensor(_STATS["std"], device=x.device).view(1, -1, 1, 1)
    return (torch.log1p(x.clamp(min=0)) - m) / s


class Tiles(Dataset):
    def __init__(self, keys, augment):
        self.keys, self.augment = keys, augment

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        f, k = self.keys[i]
        x = np.load(CNN / f"tiles/{f}_{k}.npz")["x"].astype(np.float32)
        for attempt in range(5):               # tree-height labels may be being filled in right now
            try:
                with np.load(CNN / f"labels/{f}_{k}.npz") as lab:
                    lc_raw, chm_raw = lab["lc"], lab["chm"]
                break
            except Exception:
                time.sleep(0.2)
        lc = LUT[lc_raw]
        chm = chm_raw.astype(np.float32)
        chm[chm_raw == 255] = np.nan
        if self.augment:
            r = np.random.randint(4)
            x, lc, chm = (np.rot90(a, r, axes=(-2, -1)) for a in (x, lc, chm))
            if np.random.rand() < 0.5:
                x, lc, chm = (a[..., ::-1] for a in (x, lc, chm))
        return (torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(lc)).long(),
                torch.from_numpy(np.ascontiguousarray(chm)))


# ------------------------------------------------------------------ model

def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Plain U-Net: four downsampling stages and a bottleneck, mirrored decoder with skips."""

    def __init__(self, in_ch=12, width=32, n_classes=len(LC_CODES)):
        super().__init__()
        ch = [width * 2 ** i for i in range(5)]               # 32, 64, 128, 256, 512
        self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.head_lc = nn.Conv2d(ch[0], n_classes, 1)
        self.head_chm = nn.Conv2d(ch[0], 1, 1)
        self.config = {"in_ch": in_ch, "width": width, "n_classes": n_classes}

    def encode(self, x):
        feats = []
        for i, b in enumerate(self.enc):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        return feats

    def forward(self, x):
        feats = self.encode(x)
        y = feats[-1]
        for up, dec, skip in zip(self.up, self.dec, reversed(feats[:-1])):
            y = dec(torch.cat([up(y), skip], 1))
        return self.head_lc(y), self.head_chm(y).squeeze(1)


# ------------------------------------------------------------------ training

def losses(net, x, lc, chm):
    logit, h = net(normalise(x))
    l_lc = F.cross_entropy(logit, lc, ignore_index=IGNORE)
    ok = ~torch.isnan(chm)
    l_chm = F.smooth_l1_loss(h[ok], chm[ok] / 10.0) if ok.any() else h.sum() * 0
    return l_lc, l_chm, logit, h, ok


def evaluate(net, loader):
    net.eval()
    tot = {"lc": 0.0, "chm": 0.0, "n": 0}
    conf = torch.zeros(len(LC_CODES), len(LC_CODES), dtype=torch.long)
    abs_err, n_px = 0.0, 0
    with torch.no_grad():
        for x, lc, chm in loader:
            x, lc, chm = x.to(DEV), lc.to(DEV), chm.to(DEV)
            l_lc, l_chm, logit, h, ok = losses(net, x, lc, chm)
            tot["lc"] += l_lc.item() * len(x); tot["chm"] += l_chm.item() * len(x); tot["n"] += len(x)
            pred = logit.argmax(1)
            m = lc != IGNORE
            conf += torch.bincount(lc[m].cpu() * len(LC_CODES) + pred[m].cpu(),
                                   minlength=len(LC_CODES) ** 2).view(len(LC_CODES), -1)
            abs_err += (h[ok] * 10 - chm[ok]).abs().sum().item(); n_px += ok.sum().item()
    tp = conf.diag().float()
    present = conf.sum(1) > 0
    iou = tp / (conf.sum(0) + conf.sum(1) - tp).clamp(min=1)
    return {"val_loss": (tot["lc"] + tot["chm"]) / tot["n"], "val_lc_loss": tot["lc"] / tot["n"],
            "val_chm_loss": tot["chm"] / tot["n"], "val_acc": (tp.sum() / conf.sum()).item(),
            "val_miou": iou[present].mean().item(), "val_chm_mae_m": abs_err / max(n_px, 1),
            "iou": {LC_NAMES[i]: round(iou[i].item(), 3) for i in range(len(LC_CODES)) if present[i]}}


def split_keys():
    idx = pd.read_parquet(CNN / "tiles/index.parquet")
    have = [(f, k) for f, k in zip(idx.fips, idx.k) if (CNN / f"labels/{f}_{k}.npz").exists()]
    is_val = lambda f: zlib.crc32(f.encode()) % 100 < 15
    return [t for t in have if not is_val(t[0])], [t for t in have if is_val(t[0])]


def main(epochs, batch, lr, width, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    train_keys, val_keys = split_keys()
    band_stats(train_keys)
    print(f"device {DEV}; {len(train_keys)} train tiles, {len(val_keys)} val tiles", flush=True)
    tl = DataLoader(Tiles(train_keys, True), batch, shuffle=True, num_workers=workers, drop_last=True,
                    persistent_workers=workers > 0)
    vl = DataLoader(Tiles(val_keys, False), batch, num_workers=workers, persistent_workers=workers > 0)
    net = UNet(width=width).to(DEV)
    print(f"U-Net with {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters, trained from scratch",
          flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(tl), pct_start=0.1)
    hist, best = [], float("inf")
    for ep in range(1, epochs + 1):
        net.train()
        t0, run = time.time(), np.zeros(2)
        for i, (x, lc, chm) in enumerate(tl):
            x, lc, chm = x.to(DEV), lc.to(DEV), chm.to(DEV)
            l_lc, l_chm, *_ = losses(net, x, lc, chm)
            loss = l_lc + l_chm
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run += [l_lc.item(), l_chm.item()]
        ev = evaluate(net, vl)
        row = {"epoch": ep, "train_lc_loss": run[0] / len(tl), "train_chm_loss": run[1] / len(tl),
               **{k: v for k, v in ev.items() if k != "iou"}, "minutes": (time.time() - t0) / 60}
        hist.append(row)
        pd.DataFrame(hist).to_csv(OUT / "history.csv", index=False)
        ck = {"model": net.state_dict(), "config": net.config, "epoch": ep, "metrics": ev}
        torch.save(ck, OUT / "last.pt")
        if ev["val_loss"] < best:
            best = ev["val_loss"]
            torch.save(ck, OUT / "best.pt")
        print(f"epoch {ep:2d}: train lc {row['train_lc_loss']:.3f} chm {row['train_chm_loss']:.3f} | "
              f"val acc {ev['val_acc']:.3f} mIoU {ev['val_miou']:.3f} canopy MAE {ev['val_chm_mae_m']:.2f} m | "
              f"{row['minutes']:.1f} min", flush=True)
    print("per-class IoU (last epoch):", ev["iou"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    main(a.epochs, a.batch, a.lr, a.width, a.workers)
