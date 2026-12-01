"""Train the satellite-only storm analysis network and analyse the test storms with it.

Input: two 192 x 192 pictures of the same piece of ocean (about 1500 km across), infrared and water vapour, taken at
the same moment, plus the latitude of the picture's centre. Nothing else: no aircraft, no weather model, no forecast.

Output, all for the present moment:
    where the storm centre is inside the picture (2 numbers)
    peak wind (kt) and central pressure (mb)
    how far 34, 50 and 64-kt winds reach in the NE, SE, SW and NW quadrants (12 radii, nautical miles)

Answer key: NOAA's post-season record (HURDAT2). Training storms: 2000-2017. Test storms: 2018-2025, never seen.
In training the picture is cut up to SHIFT pixels (about 150 km) off the storm, so the network learns to find the
centre from a rough first guess.

Loss: smooth-L1 (Huber) on scaled targets: centre offset + peak wind + 0.5 pressure + 0.5 mean of the available radii
(radii are learnt on a square-root scale; records without radii, before 2004, are skipped for that term). One analysis
every 6 hours.

After training, each test storm is followed the way it would be in real use ("tracking"): the first picture is cut
at the storm's known starting position (the only use of NOAA's record), and every later picture is cut where the
network's own previous positions say the storm should be. Each picture is analysed twice: once to find the centre,
once re-cut on that centre.

    .venv/bin/python satellite/train.py [--epochs 40] [--seed 0]
    -> data/satellite/model.pt, train_log.csv, test_predictions.parquet
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CROP, DATA, RADII, STEP, crop_path, samples

DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
SIZE, SHIFT = 192, 20
PAD = (CROP - SIZE) // 2                      # 32: how far a window can move inside a stored crop
TEST_FROM = 2018
V_SCALE, P_REF, P_SCALE, R_SCALE = 50.0, 1010.0, 30.0, 10.0


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                               nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = None if stride == 1 and cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.a(x) + (x if self.skip is None else self.skip(x)))


class StormNet(nn.Module):
    """Small residual network: 2 pictures in, 16 numbers out (offset 2, wind 1, pressure 1, radii 12)."""

    def __init__(self, width=32):
        super().__init__()
        w = [width, width * 2, width * 4, width * 8]
        self.stem = nn.Sequential(nn.Conv2d(2, w[0], 5, 2, 2, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU(inplace=True))
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            layers += [Block(cin, c, 1 if i == 0 else 2), Block(c, c, 1)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * w[-1] + 1, 256), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(256, 16))

    def forward(self, x, lat):
        f = self.body(self.stem(x))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3)), lat[:, None]], 1)
        return self.head(f)


def norm(x):
    """uint8 codes to roughly unit-scale floats; missing data (0) becomes 0."""
    k = 180.0 + 0.5 * x.float()
    return torch.where(x == 0, torch.zeros_like(k), (k - 250.0) / 30.0)


def load():
    """Sample table (only samples whose crop exists) and all crops in memory: uint8 [N, 2, 256, 256]."""
    s = samples()
    s = s[[crop_path(a, b).exists() for a, b in zip(s.storm_id, s.time)]].reset_index(drop=True)

    def read(k):
        z = np.load(crop_path(s.storm_id[k], s.time[k]))
        return np.stack([z["ir"], z["wv"]])

    with ThreadPoolExecutor(8) as ex:
        x = np.stack(list(ex.map(read, range(len(s)))))
    return s, x


def window(x, s, k, di, dj):
    """2-channel picture for sample k, cut (di, dj) pixels south/east of the storm."""
    r0, c0 = PAD + di, PAD + dj
    return x[k, :, r0:r0 + SIZE, c0:c0 + SIZE]


def targets(s):
    """[N, 14] scaled targets (wind, pressure, 12 radii); NaN where the record has no value."""
    y = np.column_stack([s.vmax_kt / V_SCALE, (P_REF - s.mslp_mb) / P_SCALE, np.sqrt(s[RADII].to_numpy(float)) / R_SCALE])
    return y.astype(np.float32)


def decode(out, lat_c, lon_c):
    """Network output [n, 16] and picture centres -> dict of physical values."""
    o = out.cpu().numpy()
    d = {"lat": lat_c - o[:, 0] * SHIFT * STEP, "lon": lon_c + o[:, 1] * SHIFT * STEP,
         "vmax_kt": o[:, 2] * V_SCALE, "mslp_mb": P_REF - o[:, 3] * P_SCALE}
    d.update({c: (np.clip(o[:, 4 + q], 0, None) * R_SCALE) ** 2 for q, c in enumerate(RADII)})
    return d


def loss_fn(out, off, y):
    out = out.contiguous()
    l_off = F.smooth_l1_loss(out[:, :2].contiguous(), off)
    ok = ~torch.isnan(y)
    yz = torch.where(ok, y, torch.zeros_like(y))
    e = F.smooth_l1_loss(out[:, 2:].contiguous(), yz, reduction="none", beta=0.2) * ok
    l_v = e[:, 0].sum() / ok[:, 0].sum().clamp(min=1)
    l_p = e[:, 1].sum() / ok[:, 1].sum().clamp(min=1)
    l_r = e[:, 2:].sum() / ok[:, 2:].sum().clamp(min=1)
    return l_off + l_v + 0.5 * l_p + 0.5 * l_r, (l_off.item(), l_v.item(), l_p.item(), l_r.item())


@torch.no_grad()
def analyse(net, x, s, ks, di, dj):
    """Run the network on samples ks cut at offsets (di, dj) from the true centre. Returns decoded dict."""
    xb = norm(torch.from_numpy(np.stack([window(x, s, k, a, b) for k, a, b in zip(ks, di, dj)])).to(DEV))
    lat_c = s.lat.to_numpy()[ks] - np.asarray(di) * STEP           # south is positive di
    lon_c = s.lon.to_numpy()[ks] + np.asarray(dj) * STEP
    out = net(xb, torch.from_numpy((lat_c / 30.0).astype(np.float32)).to(DEV))
    return decode(out, lat_c, lon_c)


def px(s, k, lat, lon):
    """Offset in pixels (south, east) of a point from the true centre of sample k, limited to what the stored crop allows."""
    di, dj = int(np.rint((s.lat.iat[k] - lat) / STEP)), int(np.rint((lon - s.lon.iat[k]) / STEP))
    return int(np.clip(di, -PAD, PAD)), int(np.clip(dj, -PAD, PAD)), abs(di) > PAD or abs(dj) > PAD


def track(net, x, s, test):
    """Follow each test storm from its starting position using only the network's own positions (see module docstring)."""
    net.eval()
    rows = []
    for sid, g in s[test].groupby("storm_id"):
        ks = list(g.sort_values("time").index)
        est = []                                               # (time, lat, lon) of our own fixes in this stretch
        for n, k in enumerate(ks):
            t = s.time.iat[k]
            fresh = n == 0 or t - s.time.iat[ks[n - 1]] > pd.Timedelta(hours=6)      # start, or the record has a gap
            if fresh:
                est, guess = [], (s.lat.iat[k], s.lon.iat[k])
            elif len(est) >= 2:
                guess = (2 * est[-1][1] - est[-2][1], 2 * est[-1][2] - est[-2][2])   # keep moving as over the last 6 h
            else:
                guess = est[-1][1:]
            di, dj, lost = px(s, k, *guess)
            first = analyse(net, x, s, [k], [di], [dj])
            di2, dj2, _ = px(s, k, first["lat"][0], first["lon"][0])
            a = analyse(net, x, s, [k], [di2], [dj2])
            est.append((t, float(a["lat"][0]), float(a["lon"][0])))
            rows.append({"storm_id": sid, "time": t, "seeded": fresh, "lost": lost, **{c: float(v[0]) for c, v in a.items()}})
    return pd.DataFrame(rows)


def main(epochs, batch, lr, seed):
    s, x = load()
    y = targets(s)
    test = (s.time.dt.year >= TEST_FROM).to_numpy()
    train = np.flatnonzero(~test)
    print(f"{len(s)} samples in memory: {len(train)} train ({s.storm_id[~test].nunique()} storms), "
          f"{test.sum()} test ({s.storm_id[test].nunique()} storms), device {DEV}", flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = StormNet().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(train) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    check = np.flatnonzero(test)[::10]
    log, t0 = [], time.time()
    for ep in range(epochs):
        net.train()
        order, parts, n_it = rng.permutation(train), np.zeros(4), 0
        for b in range(0, len(order) - batch + 1, batch):
            ks = order[b:b + batch]
            di, dj = rng.integers(-SHIFT, SHIFT + 1, len(ks)), rng.integers(-SHIFT, SHIFT + 1, len(ks))
            xb = norm(torch.from_numpy(np.stack([window(x, s, k, a, c) for k, a, c in zip(ks, di, dj)])).to(DEV))
            lat = torch.from_numpy(((s.lat.to_numpy()[ks] - di * STEP) / 30.0).astype(np.float32)).to(DEV)
            off = torch.from_numpy(np.column_stack([-di, -dj]).astype(np.float32) / SHIFT).to(DEV)
            loss, p = loss_fn(net(xb, lat), off, torch.from_numpy(y[ks]).to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            parts, n_it = parts + np.array(p), n_it + 1
        row = {"epoch": ep + 1, "offset": parts[0] / n_it, "wind": parts[1] / n_it, "pressure": parts[2] / n_it, "radii": parts[3] / n_it,
               "minutes": (time.time() - t0) / 60}
        if (ep + 1) % 5 == 0 or ep + 1 == epochs:
            net.eval()
            a = [analyse(net, x, s, check[i:i + 64], np.zeros(len(check[i:i + 64]), int), np.zeros(len(check[i:i + 64]), int)) for i in range(0, len(check), 64)]
            row["test_wind_mae_kt"] = float(np.abs(np.concatenate([v["vmax_kt"] for v in a]) - s.vmax_kt.to_numpy()[check]).mean())
        log.append(row)
        print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        pd.DataFrame(log).to_csv(DATA / "train_log.csv", index=False)
    torch.save({"state": net.state_dict(), "test_from": TEST_FROM, "epochs": epochs, "seed": seed}, DATA / "model.pt")
    pred = track(net, x, s, test)
    pred.to_parquet(DATA / "test_predictions.parquet", index=False)
    print(f"tracked {pred.storm_id.nunique()} test storms, {len(pred)} analyses, lost the storm in {pred.lost.mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    main(**vars(ap.parse_args()))
