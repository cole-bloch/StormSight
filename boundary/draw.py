"""Draw hurricane boundaries on any date from satellite pictures alone.

The only input is three consecutive GridSat-B1 infrared frames (t, t-3 h, t-6 h). No forecast, no
best track, no storm position: the model has to find the storm and outline it by itself. Pieces of
cloud shield with no storm centre inside are switched off (refine.py), and the centres the model
found are marked with a cross. The five fold models are averaged, so use this for storms outside the 46 (for the 46, train.py already
saves predictions from the one model that never saw each storm).

Outputs in data/processed/boundary/draw/: YYYYMMDDHH.npz (probability maps, uint8) and .png

    .venv/bin/python boundary/draw.py [--tag v4] 2025-10-28T12 [2025-10-28T15 ...]
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import s3fs
import torch
import torch.nn.functional as F

from common import FRAMES, OUT, grid, kelvin
from fetch_gridsat import fetch
import refine as R
from train import DEV, H3, HEADS, UNet, norm

DEST = OUT / "draw"
COLORS = {"shield": "#35d0ff", "wind34": "#ffd24a", "wind50": "#ff8a3c", "wind64": "#ff4d5e"}


def load_models(tag=""):
    nets = []
    for f in sorted(OUT.glob(f"model_{tag}_fold*.pt" if tag else "model_fold*.pt")):
        ck = torch.load(f, map_location=DEV)
        net = UNet(width=ck["width"]).to(DEV)
        net.load_state_dict(ck["state"])
        nets.append(net.eval())
    if not nets:
        sys.exit("No trained models found: run boundary/train.py first.")
    return nets


@torch.no_grad()
def draw(t, nets, fs):
    lat, lon, sl = grid()
    FRAMES.mkdir(parents=True, exist_ok=True)
    stack = []
    for j in range(3):
        tj = t - j * H3
        r = fetch(tj, sl, fs)
        if r not in ("ok", "have"):
            sys.exit(f"No satellite frame for {tj}: {r}")
        f = np.load(FRAMES / f"{tj:%Y%m%d%H}.npz")
        stack += [f["ir"], f["wv"]]
    x = norm(torch.from_numpy(np.stack(stack))[None].to(DEV))
    H, W = x.shape[2:]
    x = F.pad(x, (0, (-W) % 16, 0, (-H) % 16), mode="replicate")
    p = torch.stack([torch.sigmoid(n(x))[0, :, :H, :W] for n in nets]).mean(0).cpu().numpy()
    q = {hd: (p[i] * 255).round().astype(np.uint8) for i, hd in enumerate(HEADS)}
    q["centre"] = (p[len(HEADS)] * 255).round().astype(np.uint8)
    q["shield"] = R.clean_shield(q["shield"], q["centre"])
    np.savez_compressed(DEST / f"{t:%Y%m%d%H}.npz", **q)
    cands = [c for c in R.candidates(q["centre"]) if c[2] >= 128]

    fig, ax = plt.subplots(figsize=(12, 8.3))
    ax.imshow(kelvin(stack[0]), cmap="gray_r", vmin=195, vmax=300, extent=[lon[0], lon[-1], lat[-1], lat[0]], aspect="auto")
    for hd in HEADS:
        if (q[hd] >= 128).any():
            ax.contour(lon, lat, q[hd].astype(float), [127.5], colors=COLORS[hd], linewidths=2.2)
    for c in cands:
        ax.plot(c[1], c[0], "+", color="#8dff7a", ms=13, mew=2.2)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(DEST / f"{t:%Y%m%d%H}.png", dpi=130)
    plt.close(fig)
    print(t, {hd: f"{int((q[hd] >= 128).sum())} px" for hd in HEADS}, "centres:", [(round(c[0], 1), round(c[1], 1)) for c in cands])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    DEST.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    tag = args.pop(args.index("--tag") + 1) if "--tag" in args else ""
    args = [a for a in args if a != "--tag"]
    nets, fs = load_models(tag), s3fs.S3FileSystem(anon=True)
    for a in args:
        draw(pd.Timestamp(a).floor("3h"), nets, fs)
