"""Lab: improvements that need no retraining, tested on the existing out-of-sample predictions.

Builds a cache of crops around every scored storm-frame (the 1000 km scoring circle plus a margin),
then scores variants of post-processing. Thresholds are always chosen on the storms of the OTHER
folds, so the number reported for a storm never used that storm.

    .venv/bin/python boundary/lab_post.py
"""
import pickle

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import labels as L
from common import OUT, active, best_tracks, storm_times, storms

PRED = OUT / "pred"
HEADS = ("shield", "wind34", "wind50", "wind64")
CACHE = OUT / "lab_cache.pkl"
PAD = 60
H3 = pd.Timedelta(hours=3)


def build(save=True, folds_keep=None):
    tracks = best_tracks()
    folds = pd.read_csv(OUT / "folds.csv").set_index("storm_id").fold
    items = []
    for sid, times in storm_times(tracks).items():
        if folds_keep is not None and int(folds[sid]) not in folds_keep:
            continue
        for t in times:
            f = PRED / f"{t:%Y%m%d%H}.npz"
            me = [s for s in active(tracks, t) if s["storm_id"] == sid]
            if not f.exists() or not me:
                continue
            dist, _ = L.polar(me[0]["lat"], me[0]["lon"])
            win = dist < 1000.0
            ii, jj = np.where(win.any(1))[0], np.where(win.any(0))[0]
            sl = np.s_[max(ii[0] - PAD, 0):ii[-1] + 1 + PAD, max(jj[0] - PAD, 0):jj[-1] + 1 + PAD]
            p, y = np.load(f), np.load(L.LAB / f"{t:%Y%m%d%H}.npz")
            fp = PRED / f"{t - H3:%Y%m%d%H}.npz"
            pp = np.load(fp) if fp.exists() else p
            items.append({"sid": sid, "t": t, "fold": int(folds[sid]), "win": win[sl],
                          "p": np.stack([p[h][sl] for h in (*HEADS, "centre")]),
                          "pp": np.stack([pp[h][sl] for h in HEADS]),
                          "y": np.stack([y[h][sl] for h in HEADS])})
    if save:
        pickle.dump(items, open(CACHE, "wb"), protocol=4)
    return items


def iou(a, y, win):
    ok = win & (y != 255)
    a, b = a & ok, (y == 1) & ok
    u = (a | b).sum()
    return (a & b).sum() / u if u else np.nan


def gate(mask, centre, floor, grow=3):
    """Keep only the connected pieces of a mask that contain a centre spot the model itself drew."""
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    seed = ndi.binary_dilation(centre >= floor, iterations=grow)
    keep = np.unique(lab[seed & mask])
    return np.isin(lab, keep[keep > 0])


def variant(it, thr, nest=False, smooth=0.0, gate_floor=None, gate_heads=()):
    p = it["p"][:4].astype(np.float32)
    if smooth:
        p = (1 - smooth) * p + smooth * it["pp"].astype(np.float32)
    if nest:
        p[2] = np.minimum(p[2], p[1]); p[3] = np.minimum(p[3], p[2])
    out = []
    for j in range(4):
        m = p[j] >= thr[j]
        if gate_floor is not None and j in gate_heads:
            m = gate(m, it["p"][4], gate_floor)
        out.append(m)
    return out


def table(items, fn):
    rows = [{"sid": it["sid"], **{h: iou(m, it["y"][j], it["win"]) for j, (h, m) in enumerate(zip(HEADS, fn(it)))}} for it in items]
    return pd.DataFrame(rows).groupby("sid").mean().mean()


def fit_thresholds(items, grid=(64, 80, 96, 112, 128, 144, 160, 176, 192), **kw):
    """Per fold: the per-head threshold that is best on the storms of the other folds."""
    rows = []
    for g in grid:
        for it in items:
            ms = variant(it, [g] * 4, **kw)
            rows.append({"sid": it["sid"], "fold": it["fold"], "g": g, **{h: iou(m, it["y"][j], it["win"]) for j, (h, m) in enumerate(zip(HEADS, ms))}})
    d = pd.DataFrame(rows).groupby(["fold", "sid", "g"]).mean().reset_index()
    thr = {}
    for k in sorted(d.fold.unique()):
        other = d[d.fold != k].groupby("g")[list(HEADS)].mean()
        thr[k] = [int(other[h].idxmax()) for h in HEADS]
    allf = d.groupby("g")[list(HEADS)].mean()
    return thr, [int(allf[h].idxmax()) for h in HEADS], allf


if __name__ == "__main__":
    items = pickle.load(open(CACHE, "rb")) if CACHE.exists() else build()
    print(len(items), "storm-frames")
    res = {}
    res["base"] = table(items, lambda it: variant(it, [128] * 4))
    res["nest"] = table(items, lambda it: variant(it, [128] * 4, nest=True))
    for s in (0.3, 0.5):
        res[f"smooth{s}"] = table(items, lambda it: variant(it, [128] * 4, smooth=s))
    for fl in (32, 64, 128):
        res[f"gate_all@{fl}"] = table(items, lambda it: variant(it, [128] * 4, gate_floor=fl, gate_heads=(0, 1, 2, 3)))
        res[f"gate_wind@{fl}"] = table(items, lambda it: variant(it, [128] * 4, gate_floor=fl, gate_heads=(1, 2, 3)))
    thr, thr_all, curve = fit_thresholds(items)
    print("threshold curve (mean IoU by cut-off):\n", curve.round(3).to_string())
    print("cross-fitted thresholds per fold:", thr, "all storms:", thr_all)
    res["thr_cv"] = table(items, lambda it: variant(it, thr[it["fold"]]))
    pd.DataFrame(res).T.round(3).to_csv(OUT / "lab_post.csv")
    print(pd.DataFrame(res).T.round(3).to_string())
