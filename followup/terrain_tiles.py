"""County U-Net: the share of every land type, per tile (PyTorch only).

cnn/land_features.py keeps nine summary measures. The follow-up needs every terrain type on its own, so this runs the
trained county U-Net (cnn/pretext/best.pt) over all Sentinel-2 tiles again and stores, per tile, the share of valid
pixels it labels as each of the 11 ESA WorldCover types, and its mean tree height. The same shares from the
WorldCover map itself (m_*) are stored for comparison only (the map is from 2021, after some storms).

    .venv/bin/python followup/terrain_tiles.py -> followup/data/terrain_tiles.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cnn")]
from train_pretext import DEV, LC_NAMES, LUT, UNet, normalise  # noqa: E402

CNN = ROOT / "data/processed/cnn"
BAD_SCL = [0, 1, 3, 8, 9, 10]
NAMES = [n.replace("-", "_") for n in LC_NAMES]


def shares(lc, valid):
    n = valid.sum((1, 2)).clamp(min=1).float()
    return {c: (((lc == i) & valid).sum((1, 2)) / n).numpy() for i, c in enumerate(NAMES)}


@torch.no_grad()
def main(batch=24):
    ck = torch.load(CNN / "pretext/best.pt", map_location="cpu")
    net = UNet(**ck["config"])
    net.load_state_dict(ck["model"])
    net = net.eval().to(DEV)
    idx = pd.read_parquet(CNN / "tiles/index.parquet").sort_values(["fips", "k"]).reset_index(drop=True)
    rows = []
    for s in range(0, len(idx), batch):
        r = idx.iloc[s:s + batch]
        zs = [np.load(CNN / f"tiles/{f}_{k}.npz") for f, k in zip(r.fips, r.k)]
        x = torch.from_numpy(np.stack([z["x"] for z in zs]).astype(np.float32)).to(DEV)
        scl = torch.from_numpy(np.stack([z["scl"] for z in zs]).astype(np.int64))
        valid = ~torch.isin(scl, torch.tensor(BAD_SCL))
        logits, chm = net(normalise(x))
        lc = logits.argmax(1).cpu()
        h = (chm.float().cpu() * 10).clamp(min=0)
        u = shares(lc, valid)
        u["height_all"] = ((h * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)).numpy()
        lc_m = []
        for f, k in zip(r.fips, r.k):
            lf = CNN / f"labels/{f}_{k}.npz"
            if lf.exists():
                with np.load(lf) as z:
                    lc_m.append(LUT[z["lc"]])
            else:
                lc_m.append(np.full((256, 256), 255, np.uint8))
        lc_m = torch.from_numpy(np.stack(lc_m).astype(np.int64))
        m = shares(lc_m, lc_m != 255)
        for i in range(len(r)):
            rows.append({"fips": r.fips.iloc[i], "k": int(r.k.iloc[i]), "valid": float(valid[i].float().mean()),
                         **{f"u_{c}": float(u[c][i]) for c in u}, **{f"m_{c}": float(m[c][i]) for c in m}})
        if (s // batch) % 100 == 0:
            print(f"{s + len(r)}/{len(idx)} tiles", flush=True)
    t = pd.DataFrame(rows)
    t.to_parquet(ROOT / "followup/data/terrain_tiles.parquet", index=False)
    print(len(t), "tiles;", "mean U-Net shares:", {c: round(float(t[f'u_{c}'].mean()), 4) for c in NAMES})


if __name__ == "__main__":
    main()
