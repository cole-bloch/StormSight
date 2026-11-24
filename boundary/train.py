"""Train the hurricane boundary model and predict every frame with a model that never saw its storm.

Modelled on Google's wildfire boundary tracker (CNN on geostationary images, the three most recent
frames of every band, a 1x1 convolution giving separate per-pixel classification heads, focal loss):

    input    6 channels: infrared window and water vapour at t, t-3 h and t-6 h (no track, no centre)
    network  the repo's plain U-Net (cnn/train_pretext.py), width 32
    heads    cloud shield (label: edge detection, see labels.py) and the 34, 50 and 64-kt wind fields
             (labels: HURDAT2 wind radii)
    centre   a fifth map: a soft spot (Gaussian, about 30 km wide) on the centre of every cyclone, so
             the model also says where each storm is; following the spot frame to frame gives a track
    loss     focal loss plus Dice loss on every head; pixels marked 255 are not scored. Dice is what
             makes the small targets (the 50 and 64-kt cores, a few pixels wide) learnable

Storms whose frame windows overlap or are less than two days apart are kept together, and these
groups are dealt into 5 folds. Each fold's model is trained on the other four and predicts its own
storms, so every prediction in the viewer is out-of-sample.

Outputs in data/processed/boundary/: pred/YYYYMMDDHH.npz (four probability maps and the centre map, uint8), folds.csv,
train_log.csv, model_fold{k}.pt

    .venv/bin/python boundary/train.py [--epochs 30] [--folds 5]
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import FRAMES, OUT, best_tracks, grid, storm_times

LAB, PRED = OUT / "labels", OUT / "pred"
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
CROP = 256
HEADS = ("shield", "wind34", "wind50", "wind64")
H3 = pd.Timedelta(hours=3)


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Plain U-Net, as in cnn/train_pretext.py, ending in a 1x1 convolution with one map per head."""

    def __init__(self, in_ch=6, width=32, heads=len(HEADS) + 1):
        super().__init__()
        ch = [width * 2 ** i for i in range(5)]
        self.enc = nn.ModuleList([block(in_ch, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(4)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(4))])
        self.dec = nn.ModuleList([block(ch[i] * 2, ch[i]) for i in reversed(range(4))])
        self.head = nn.Conv2d(ch[0], heads, 1)

    def forward(self, x):
        feats = []
        for i, b in enumerate(self.enc):
            x = b(x if i == 0 else F.max_pool2d(x, 2))
            feats.append(x)
        y = feats[-1]
        for up, dec, skip in zip(self.up, self.dec, reversed(feats[:-1])):
            y = dec(torch.cat([up(y), skip], 1))
        return self.head(y)


def focal_loss(logit, target, gamma=2.0, alpha=0.75):
    """Focal loss (Lin et al. 2017); target 255 is ignored."""
    ok = target != 255
    y = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    p_t = torch.exp(-bce)
    w = (alpha * y + (1 - alpha) * (1 - y)) * (1 - p_t) ** gamma
    return (w * bce * ok).sum() / ok.sum().clamp(min=1)


def dice_loss(logit, target):
    """Soft Dice per head over the batch: rewards overlap, so a small target counts as much as a big one."""
    ok = (target != 255).float()
    p, y = torch.sigmoid(logit) * ok, (target == 1).float()
    inter, tot = (p * y).sum((0, 2, 3)), p.sum((0, 2, 3)) + y.sum((0, 2, 3))
    return (1 - (2 * inter + 1) / (tot + 1)).mean()


def centre_loss(logit, target, ignore):
    """Cross-entropy against the soft centre spots, weighted up where a spot is (they are very rare)."""
    g = target.float() / 255.0
    bce = F.binary_cross_entropy_with_logits(logit, g, reduction="none")
    ok = (ignore != 255).float()
    return (bce * (1 + 50 * g) * ok).sum() / ok.sum().clamp(min=1)


def stamp_centres(y, idx, centres, sigma=4.0, r=14):
    """Write the centre spots into the last label channel."""
    H, W = y.shape[2:]
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    spot = (255 * np.exp(-(yy ** 2 + xx ** 2) / (2 * sigma ** 2))).astype(np.uint8)
    for t, c in centres.items():
        for ci, cj in c.astype(int):
            if not (r <= ci < H - r and r <= cj < W - r):
                continue
            view = y[idx[t], -1, ci - r:ci + r + 1, cj - r:cj + r + 1]
            np.maximum(view, spot, out=view)


def make_folds(times_by_storm, k):
    """Storms close in time share a group; groups are dealt into k folds in date order."""
    order = sorted(times_by_storm, key=lambda s: times_by_storm[s][0])
    group, g, last_end = {}, -1, None
    for s in order:
        ts = times_by_storm[s]
        if last_end is None or ts[0] - 2 * H3 > last_end + pd.Timedelta(days=2):
            g += 1
        group[s] = g
        last_end = ts[-1] if last_end is None else max(last_end, ts[-1])
    return {s: group[s] % k for s in order}


def load_all(times):
    """All frames and labels in memory, indexed by time."""
    idx = {t: i for i, t in enumerate(times)}
    lat, lon, _ = grid()
    x = np.zeros((len(times), 2, len(lat), len(lon)), np.uint8)
    y = np.zeros((len(times), len(HEADS) + 1, len(lat), len(lon)), np.uint8)
    for t, i in idx.items():
        f = np.load(FRAMES / f"{t:%Y%m%d%H}.npz")
        x[i, 0], x[i, 1] = f["ir"], f["wv"]
        l = np.load(LAB / f"{t:%Y%m%d%H}.npz")
        for j, hd in enumerate(HEADS):
            y[i, j] = l[hd]
    return idx, x, y


def norm(x):
    """uint8 codes to roughly unit-scale floats; missing data (0) becomes 0."""
    k = 180.0 + 0.5 * x.float()
    return torch.where(x == 0, torch.zeros_like(k), (k - 250.0) / 30.0)


def stack(x, idx, t):
    """6-channel input for time t: both bands at t, t-3 h, t-6 h."""
    return np.concatenate([x[idx[t - j * H3]] for j in range(3)], 0)


def static_maps():
    """Two fixed maps the model may be given: latitude (scaled) and land (1) or sea (0). Neither is a forecast."""
    import json
    from PIL import Image, ImageDraw
    from shapely.geometry import shape
    from common import natural_earth
    f = OUT / "static.npy"
    if f.exists():
        return np.load(f)
    lat, lon, _ = grid()
    img = Image.new("L", (len(lon), len(lat)), 0)
    d = ImageDraw.Draw(img)
    px = lambda ring: [((a - lon[0]) / 0.07, (lat[0] - b) / 0.07) for a, b in ring.coords]
    for ft in json.loads(natural_earth("ne_50m_land").read_text())["features"]:
        g = shape(ft["geometry"])
        for poly in getattr(g, "geoms", [g]):
            if poly.bounds[2] < lon[0] - 1 or poly.bounds[0] > lon[-1] + 1 or poly.bounds[3] < lat[-1] - 1 or poly.bounds[1] > lat[0] + 1:
                continue
            d.polygon(px(poly.exterior), fill=1)
            for hole in poly.interiors:
                d.polygon(px(hole), fill=0)
    out = np.stack([np.repeat(((lat - 27.5) / 22.5)[:, None], len(lon), 1), np.asarray(img, np.float32)]).astype(np.float32)
    np.save(f, out)
    return out


def batches(samples, centres, x, y, idx, batch, rng, static=None):
    H, W = x.shape[2:]
    order = rng.permutation(len(samples))
    for b in range(0, len(order) - batch + 1, batch):
        xs, ys, ss = [], [], []
        for i in order[b:b + batch]:
            t = samples[i]
            c = centres.get(t)
            if c is not None and len(c) and rng.random() < 0.7:  # most crops contain a cyclone
                ci, cj = c[rng.integers(len(c))]
                i0 = int(ci + rng.integers(-80, 81)) - CROP // 2
                j0 = int(cj + rng.integers(-80, 81)) - CROP // 2
            else:
                i0, j0 = rng.integers(0, H - CROP + 1), rng.integers(0, W - CROP + 1)
            i0, j0 = int(np.clip(i0, 0, H - CROP)), int(np.clip(j0, 0, W - CROP))
            xs.append(stack(x, idx, t)[:, i0:i0 + CROP, j0:j0 + CROP])
            ys.append(y[idx[t], :, i0:i0 + CROP, j0:j0 + CROP])
            if static is not None:
                ss.append(static[:, i0:i0 + CROP, j0:j0 + CROP])
        yield torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), (torch.from_numpy(np.stack(ss)) if ss else None)


@torch.no_grad()
def predict(net, x, idx, times, batch=4, static=None):
    """Full-frame probabilities (uint8, 0-255) for the given times."""
    net.eval()
    H, W = x.shape[2:]
    ph, pw = (-H) % 16, (-W) % 16
    out = {}
    for b in range(0, len(times), batch):
        ts = times[b:b + batch]
        xb = norm(torch.from_numpy(np.stack([stack(x, idx, t) for t in ts])).to(DEV))
        if static is not None:
            xb = torch.cat([xb, torch.from_numpy(static).to(DEV)[None].expand(len(ts), -1, -1, -1)], 1)
        p = torch.sigmoid(net(F.pad(xb, (0, pw, 0, ph), mode="replicate")))[:, :, :H, :W]
        p = (p * 255).round().byte().cpu().numpy()
        for t, pi in zip(ts, p):
            out[t] = pi
    return out


def iou(p, y):
    ok = y != 255
    a, b = (p >= 128) & ok, (y == 1) & ok
    return (a & b).sum() / max((a | b).sum(), 1)


def main(epochs, folds, batch, lr, width, tag="", only="", extra=False, static=False):
    """tag: write to pred_{tag}/ and model_{tag}_fold{k}.pt (experiments); only: comma list of folds to run;
    extra: also train on the frames in extra_times.csv; static: give the model latitude and land/sea maps."""
    PRED = OUT / (f"pred_{tag}" if tag else "pred")
    sfx = f"_{tag}" if tag else ""
    PRED.mkdir(parents=True, exist_ok=True)
    have = {pd.to_datetime(p.stem, format="%Y%m%d%H") for p in LAB.glob("*.npz")}
    tbs = {s: [t for t in ts if {t, t - H3, t - 2 * H3} <= have] for s, ts in storm_times(best_tracks()).items()}
    tbs = {s: ts for s, ts in tbs.items() if ts}
    fold_of = make_folds(tbs, folds)
    if not tag:
        pd.DataFrame({"storm_id": list(fold_of), "fold": list(fold_of.values()),
                      "frames": [len(tbs[s]) for s in fold_of]}).to_csv(OUT / "folds.csv", index=False)
    need = {t - j * H3 for ts in tbs.values() for t in ts for j in range(3)}
    extra_train = []
    if extra:
        ex = pd.read_csv(OUT / "extra_times.csv", parse_dates=["time"])
        extra_train = [t for t in ex.time[ex.use == 1] if {t, t - H3, t - 2 * H3} <= have]
        need |= {t - j * H3 for t in extra_train for j in range(3)}
    have = need & have
    idx, x, y = load_all(sorted(have))
    st = static_maps() if static else None
    lat, lon, _ = grid()
    lab = pd.read_parquet(OUT / "labels.parquet")
    lab["i"] = np.rint((lat[0] - lab.lat) / 0.07)
    lab["j"] = np.rint((lab.lon - lon[0]) / 0.07)
    lab = lab[lab.i.between(0, len(lat) - 1) & lab.j.between(0, len(lon) - 1)]
    centres = {t: g[["i", "j"]].to_numpy() for t, g in lab.groupby("time")}
    stamp_centres(y, idx, centres)
    print(f"{len(have)} frames in memory ({len(extra_train)} extra training frames), static={static}, device {DEV}", flush=True)

    log = []
    for k in ([int(v) for v in only.split(",")] if only else range(folds)):
        test = sorted({t for s, ts in tbs.items() if fold_of[s] == k for t in ts})
        train = sorted(({t for s, ts in tbs.items() if fold_of[s] != k for t in ts} | set(extra_train)) - set(test))
        torch.manual_seed(k)
        rng = np.random.default_rng(k)
        net = UNet(in_ch=6 + (2 if static else 0), width=width).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        steps = epochs * (len(train) // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
        t0 = time.time()
        for ep in range(epochs):
            net.train()
            tot, n_it, parts = 0.0, 0, np.zeros(3)
            for xb, yb, sb in batches(train, centres, x, y, idx, batch, rng, st):
                xb, yb = norm(xb.to(DEV)), yb.to(DEV)
                if sb is not None:
                    xb = torch.cat([xb, sb.to(DEV)], 1)
                out = net(xb)
                n = len(HEADS)
                parts_now = (10 * sum(focal_loss(out[:, j], yb[:, j]) for j in range(n)), dice_loss(out[:, :n], yb[:, :n]),
                             5 * centre_loss(out[:, n], yb[:, n], yb[:, 0]))
                loss = sum(parts_now)
                parts += np.array([v.item() for v in parts_now])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot, n_it = tot + loss.item(), n_it + 1
            row = {"fold": k, "epoch": ep + 1, "train_loss": tot / n_it, "focal": float(parts[0] / n_it), "dice": float(parts[1] / n_it),
                   "centre": float(parts[2] / n_it), "minutes": (time.time() - t0) / 60}
            if (ep + 1) % 5 == 0 or ep + 1 == epochs:
                p = predict(net, x, idx, test[::4], static=st)
                for j, hd in enumerate(HEADS):
                    row[f"test_iou_{hd}"] = float(np.mean([iou(p[t][j], y[idx[t], j]) for t in p]))
            log.append(row)
            print(" ".join(f"{a}={b:.4f}" if isinstance(b, float) else f"{a}={b}" for a, b in row.items()), flush=True)
            pd.DataFrame(log).to_csv(OUT / f"train_log{sfx}.csv", index=False)
        torch.save({"state": net.state_dict(), "width": width, "static": static, "test_storms": [s for s in fold_of if fold_of[s] == k]},
                   OUT / f"model{sfx}_fold{k}.pt")
        for t, p in predict(net, x, idx, test, static=st).items():
            np.savez_compressed(PRED / f"{t:%Y%m%d%H}.npz", **{hd: p[j] for j, hd in enumerate(HEADS)}, centre=p[len(HEADS)])
        del net, opt
        if DEV == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--extra", action="store_true")
    ap.add_argument("--static", action="store_true")
    main(**vars(ap.parse_args()))
