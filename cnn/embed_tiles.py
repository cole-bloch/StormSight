"""Describe every Sentinel-2 tile with a frozen image encoder and save one vector per tile.

    --model ssl4eo   SSL4EO-S12 ResNet-50 (MoCo), pretrained on 13-band Sentinel-2 L1C. Our tiles
                     are L2A, which has no B10 (cirrus) band, so B10 is filled with zeros. Inputs
                     are reflectance / 10000, as in torchgeo's transforms for these weights.
    --model vit_dino / vit_moco / vit_mae   SSL4EO-S12 ViT-Small/16 vision transformers, pretrained on
                     the same Sentinel-2 data with three different self-supervised methods
    --model pretext  our own U-Net encoder trained from scratch on free map labels
                     (cnn/train_pretext.py); reads data/processed/cnn/pretext/best.pt.

Each tile gives the encoder's globally averaged final feature map (2048 numbers for SSL4EO,
512 for the pretext U-Net). Output: data/processed/cnn/emb_<model>.npz with arrays
    fips (n,), k (n,), emb (n, dim) float32

    .venv/bin/python cnn/embed_tiles.py --model ssl4eo
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op

TILES = op.PROC / "cnn/tiles"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def ssl4eo_encoder():
    from torchgeo.models import ResNet50_Weights, resnet50
    m = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO)
    m.fc = torch.nn.Identity()

    def prep(x):                                    # x: (b, 12, H, W) reflectance x 10000
        b10 = torch.zeros_like(x[:, :1])
        x = torch.cat([x[:, :10], b10, x[:, 10:]], 1)   # B01..B09, B10=0, B11, B12
        return x / 10000.0
    return m, prep


VIT = {"vit_dino": "SENTINEL2_ALL_DINO", "vit_moco": "SENTINEL2_ALL_MOCO", "vit_mae": "SENTINEL2_ALL_MAE"}


def vit_encoder(model):
    """SSL4EO-S12 ViT-Small/16 (a vision transformer), pretrained on 13-band Sentinel-2. Tiles are
    resized from 256 to 224 pixels; the output is the pooled class-token description (384 numbers)."""
    import torch.nn.functional as F
    from torchgeo.models import ViTSmall16_Weights, vit_small_patch16_224
    m = vit_small_patch16_224(weights=getattr(ViTSmall16_Weights, VIT[model]), num_classes=0)

    def prep(x):
        b10 = torch.zeros_like(x[:, :1])
        x = torch.cat([x[:, :10], b10, x[:, 10:]], 1) / 10000.0
        return F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    return m, prep


def pretext_encoder():
    from train_pretext import UNet, normalise
    ck = torch.load(op.PROC / "cnn/pretext/best.pt", map_location="cpu")
    net = UNet(**ck["config"])
    net.load_state_dict(ck["model"])

    class Enc(torch.nn.Module):
        def __init__(self, unet):
            super().__init__()
            self.unet = unet

        def forward(self, x):
            return self.unet.encode(x)[-1].mean((2, 3))
    return Enc(net), normalise


def main(model, batch):
    idx = pd.read_parquet(TILES / "index.parquet").sort_values(["fips", "k"]).reset_index(drop=True)
    net, prep = (ssl4eo_encoder() if model == "ssl4eo" else vit_encoder(model) if model in VIT
                 else pretext_encoder())
    net = net.eval().to(DEV)
    embs = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            rows = idx.iloc[s:s + batch]
            x = np.stack([np.load(TILES / f"{f}_{k}.npz")["x"] for f, k in zip(rows.fips, rows.k)])
            x = torch.from_numpy(x.astype(np.float32)).to(DEV)
            embs.append(net(prep(x)).float().cpu().numpy())
            if (s // batch) % 50 == 0:
                print(f"{s + len(rows)}/{len(idx)}", flush=True)
    emb = np.concatenate(embs)
    out = op.PROC / f"cnn/emb_{model}.npz"
    np.savez_compressed(out, fips=idx.fips.values, k=idx.k.values, emb=emb)
    print(f"{emb.shape} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ssl4eo", "pretext", "vit_dino", "vit_moco", "vit_mae"], default="ssl4eo")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main(a.model, a.batch)
