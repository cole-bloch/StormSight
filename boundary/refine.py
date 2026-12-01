"""Two finishing steps applied to the model's raw maps. Neither uses anything but the model's own output.

clean_shield   The raw cloud-shield map also lights up cold cloud that belongs to no cyclone (fronts,
               thunderstorm clusters). A piece of shield is kept only if the model itself placed a
               storm centre inside it; the rest is switched off.
global_path    Turns the per-frame centre maps of one storm into a path. The tracker is told the
               storm's position once, at the first frame, so it knows which cyclone to follow. It
               then picks the whole path at once (dynamic programming): strong centre spots, steady
               motion, gaps allowed where the model sees no centre. With live=True (what evaluate.py
               uses) the fix at each frame is the end of the best chain through the frames up to that
               moment, so no later picture is used. With live=False later frames help settle earlier
               ones (an after-the-fact path); kept only for comparison in lab_live.py.
"""
import numpy as np
from scipy import ndimage as ndi

import labels as L

GATE_FLOOR = 64          # centre probability 0.25
FLOOR, REWARD, MISS, SCALE, MAX_GAP = 32, 8.0, 1.0, 120.0, 8


def clean_shield(shield, centre, thr=128):
    """uint8 maps in, uint8 shield out: pieces without a centre spot are capped just below the cut-off."""
    mask = shield >= thr
    lab, n = ndi.label(mask)
    if n == 0:
        return shield
    seed = ndi.binary_dilation(centre >= GATE_FLOOR, iterations=3)
    keep = np.unique(lab[seed & mask])
    drop = mask & ~np.isin(lab, keep[keep > 0])
    out = shield.copy()
    out[drop] = np.minimum(out[drop], thr - 28)
    return out


def km(a, b):
    p1, p2 = np.radians(a[0]), np.radians(b[0])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(b[1] - a[1]) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))


def candidates(c, floor=FLOOR, win=5):
    """Peaks of the centre map as (lat, lon, strength), refined to sub-pixel by a local weighted mean."""
    c = ndi.gaussian_filter(c.astype(np.float32), 1.0)
    out = []
    for i, j in np.argwhere((c == ndi.maximum_filter(c, size=21)) & (c >= floor)):
        i0, i1, j0, j1 = max(i - win, 0), i + win + 1, max(j - win, 0), j + win + 1
        w = c[i0:i1, j0:j1]
        ii, jj = np.mgrid[i0:i0 + w.shape[0], j0:j0 + w.shape[1]]
        out.append((float(L.LAT[0] - 0.07 * (ii * w).sum() / w.sum()), float(L.LON[0] + 0.07 * (jj * w).sum() / w.sum()), float(c[i, j])))
    return out


def global_path(start, cands_by_frame, live=False):
    """start: (lat, lon) at the first frame. cands_by_frame: list of candidate lists. Returns a fix or None per frame."""
    nodes = [(-1, start, 0.0)]
    for k, cs in enumerate(cands_by_frame):
        nodes += [(k, c[:2], c[2]) for c in cs if c[2] >= FLOOR]
    n = len(nodes)
    best, back = np.full(n, -np.inf), np.full(n, -1)
    best[0] = 0.0
    for b in range(1, n):
        kb, pb, sb = nodes[b]
        for a in range(b):
            ka, pa, _ = nodes[a]
            gap = kb - ka
            if gap <= 0 or gap > MAX_GAP or best[a] == -np.inf:
                continue
            d = km(pa, pb)
            if d > 250.0 * gap + 100.0:
                continue
            v = best[a] + REWARD * sb / 255.0 - (d / gap / SCALE) ** 2 * gap - MISS * (gap - 1)
            if v > best[b]:
                best[b], back[b] = v, a
    out = [None] * len(cands_by_frame)
    if live:
        # the fix at frame k is the end of the best chain that uses frames up to k only
        frame = np.array([nd[0] for nd in nodes])
        for k in range(len(cands_by_frame)):
            b = int(np.argmax(np.where(frame <= k, best, -np.inf)))
            if frame[b] == k:
                out[k] = nodes[b][1]
        return out
    b = int(np.argmax(best))
    while b > 0:
        out[nodes[b][0]] = nodes[b][1]
        b = back[b]
    return out
