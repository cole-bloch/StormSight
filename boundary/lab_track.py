"""Lab: better ways to turn the model's centre map into a storm path (no retraining).

Trackers compared (all read only the model's centre map after being told once where the storm starts):
    old      what the viewer used: nearest spot to the previous fix; before the first fix, the best
             track was consulted again at every frame until a spot appeared within 300 km
    seed     told the storm's position once, at the first frame only; then nearest spot
    motion   seed + expect the storm to keep moving as it did between its last two fixes
    global   seed + choose the whole path at once (dynamic programming): strong spots, steady motion,
             gaps allowed. Uses later frames to settle earlier ones, so it is an after-the-fact path.

    .venv/bin/python boundary/lab_track.py
"""
import pickle

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import labels as L
from common import OUT, active, best_tracks, storm_times

PRED = OUT / "pred"
CACHE = OUT / "lab_track_cache.pkl"


def km(a, b):
    p1, p2 = np.radians(a[0]), np.radians(b[0])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(b[1] - a[1]) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))


def candidates(c, floor=16, win=5):
    c = ndi.gaussian_filter(c.astype(np.float32), 1.0)
    out = []
    for i, j in np.argwhere((c == ndi.maximum_filter(c, size=21)) & (c >= floor)):
        i0, i1, j0, j1 = max(i - win, 0), i + win + 1, max(j - win, 0), j + win + 1
        w = c[i0:i1, j0:j1]
        ii, jj = np.mgrid[i0:i0 + w.shape[0], j0:j0 + w.shape[1]]
        out.append((float(L.LAT[0] - 0.07 * (ii * w).sum() / w.sum()), float(L.LON[0] + 0.07 * (jj * w).sum() / w.sum()), float(c[i, j])))
    return out


def build(save=True, folds_keep=None):
    tracks = best_tracks()
    folds = pd.read_csv(OUT / "folds.csv").set_index("storm_id").fold
    data = {}
    for sid, times in storm_times(tracks).items():
        if folds_keep is not None and int(folds[sid]) not in folds_keep:
            continue
        seq = []
        for t in times:
            f = PRED / f"{t:%Y%m%d%H}.npz"
            me = [s for s in active(tracks, t) if s["storm_id"] == sid]
            if f.exists() and me:
                seq.append({"t": t, "truth": (me[0]["lat"], me[0]["lon"]), "cands": candidates(np.load(f)["centre"])})
        data[sid] = {"fold": int(folds[sid]), "seq": seq}
    if save:
        pickle.dump(data, open(CACHE, "wb"))
    return data


def old(seq, floor=64):
    last, missed, out = None, 0, []
    for fr in seq:
        cs = [c for c in fr["cands"] if c[2] >= floor]
        ref, reach = (fr["truth"], 300.0) if last is None else (last, min(200.0 + 100.0 * missed, 500.0))
        best = min(cs, key=lambda q: km(ref, q), default=None)
        if best is None or km(ref, best) > reach:
            missed += 1; out.append(None)
        else:
            last, missed = best[:2], 0; out.append(last)
    return out


def online(seq, floor=64, reach0=200.0, grow=100.0, cap=500.0, motion=0.0, w_str=0.0):
    last, prev, missed, out = seq[0]["truth"], None, 0, []      # told once where the storm starts
    for fr in seq:
        cs = [c for c in fr["cands"] if c[2] >= floor]
        ref = last
        if motion and prev is not None:
            ref = (last[0] + motion * (missed + 1) * prev[0], last[1] + motion * (missed + 1) * prev[1])
        reach = min(reach0 + grow * missed, cap)
        best = min(cs, key=lambda q: km(ref, q) - w_str * q[2], default=None)
        if best is None or km(ref, best) > reach:
            missed += 1; out.append(None)
        else:
            if out and any(o is not None for o in out):
                step = missed + 1
                prev = ((best[0] - last[0]) / step, (best[1] - last[1]) / step)
            last, missed = best[:2], 0; out.append(last)
    return out


def global_path(seq, floor=32, reward=3.0, miss=1.0, scale=120.0, max_gap=8):
    """Best whole path by dynamic programming over the spots; node 0 is the starting position."""
    nodes = [(-1, seq[0]["truth"], 0.0)]
    for k, fr in enumerate(seq):
        nodes += [(k, c[:2], c[2]) for c in fr["cands"] if c[2] >= floor]
    n = len(nodes)
    best, back = np.full(n, -np.inf), np.full(n, -1)
    best[0] = 0.0
    for b in range(1, n):
        kb, pb, sb = nodes[b]
        for a in range(b):
            ka, pa, _ = nodes[a]
            gap = kb - ka
            if gap <= 0 or gap > max_gap or best[a] == -np.inf:
                continue
            d = km(pa, pb)
            if d > 250.0 * gap + 100.0:
                continue
            v = best[a] + reward * sb / 255.0 - (d / gap / scale) ** 2 * gap - miss * (gap - 1)
            if v > best[b]:
                best[b], back[b] = v, a
    out = [None] * len(seq)
    b = int(np.argmax(best))
    while b > 0:
        out[nodes[b][0]] = nodes[b][1]
        b = back[b]
    return out


def score(data, fn, **kw):
    rows = []
    for sid, d in data.items():
        for fr, fix in zip(d["seq"], fn(d["seq"], **kw)):
            rows.append({"sid": sid, "fold": d["fold"], "err": km(fr["truth"], fix) if fix else np.nan})
    df = pd.DataFrame(rows)
    per = df.groupby("sid").err.mean()
    return {"found": df.err.notna().mean(), "median_km": df.err.median(), "storm_mean_km": per.mean(),
            "within100_of_all": (df.err < 100).mean(), "within200_of_all": (df.err < 200).mean(),
            "lost_500": (df.err > 500).mean(), "storms_no_fix": int(per.isna().sum())}, df


if __name__ == "__main__":
    data = pickle.load(open(CACHE, "rb")) if CACHE.exists() else build()
    res = {"old": score(data, old)[0], "seed": score(data, online)[0]}
    for fl in (32, 48):
        res[f"seed floor{fl}"] = score(data, online, floor=fl)[0]
    for m in (0.5, 1.0):
        for fl in (48, 64):
            res[f"motion{m} floor{fl}"] = score(data, online, motion=m, floor=fl)[0]
    res["motion1 floor48 reach150"] = score(data, online, motion=1.0, floor=48, reach0=150.0)[0]
    res["motion1 floor48 str0.5"] = score(data, online, motion=1.0, floor=48, w_str=0.5)[0]
    for fl in (24, 32, 48):
        for rw in (2.0, 4.0):
            res[f"global floor{fl} reward{rw}"] = score(data, global_path, floor=fl, reward=rw)[0]
    out = pd.DataFrame(res).T
    out.round(3).to_csv(OUT / "lab_track.csv")
    print(out.round(3).to_string())
