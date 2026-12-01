"""Score the out-of-sample boundary predictions, frame by frame and storm by storm.

Everything is scored inside a 1000 km circle around the storm of interest (the rest of the box is
mostly empty and would flatter every number). For each head (cloud shield and the 34, 50 and 64-kt wind fields):

    iou, precision, recall   of the predicted area (probability >= 0.5) against the label
    edge_km                  mean distance between the predicted outline and the label outline,
                             averaged in both directions (the "how far off is the boundary" number)
    max_km                   the worst miss: largest distance from a wrongly predicted or missed pixel
                             to the nearest correct one, the severity measure used in Google's
                             wildfire tracker evaluation

Finishing steps (refine.py), both using only the model's own maps: pieces of cloud shield with no
storm centre inside are switched off, and the storm path is chosen from the centre maps by the
global tracker. The tracker is told the storm's position once, at the first frame, so it knows which
cyclone to follow; everything after that comes from the pictures, and the fix at each frame uses
only the pictures up to that frame (live mode), never later ones. track_err_km is the distance of
the path from the best track; frames where the model sees no centre have no fix.

Reference for the shield: "all cold cloud" (the same hysteresis threshold as the labels, but with no
knowledge of where the storm is). It shows how much of the model's skill is knowing which cloud is
the hurricane, not just which cloud is cold.

Outputs in data/processed/boundary/: metrics.parquet (per storm and frame), metrics_storm.csv

    .venv/bin/python boundary/evaluate.py
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters

import sys

import labels as L
import refine as R
from common import FRAMES, OUT, active, best_tracks, storm_times, storms

PRED = OUT / "pred"
HEADS = ("shield", "wind34", "wind50", "wind64")
KM = 111.19 * 0.07   # one pixel, north-south
R_EVAL = 1000.0


def edge(m):
    return m & ~ndi.binary_erosion(m)


def scores(p, y, win):
    ok = win & (y != 255)
    a, b = p & ok, (y == 1) & ok
    tp = (a & b).sum()
    out = {"iou": tp / max((a | b).sum(), 1) if (a | b).any() else np.nan,
           "precision": tp / a.sum() if a.any() else np.nan,
           "recall": tp / b.sum() if b.any() else np.nan,
           "pred_km2": float(L.CELL_KM2[a].sum()), "label_km2": float(L.CELL_KM2[b].sum()),
           "edge_km": np.nan, "max_km": np.nan}
    if a.any() and b.any():
        ea, eb = edge(a), edge(b)
        da, db = ndi.distance_transform_edt(~ea), ndi.distance_transform_edt(~eb)
        out["edge_km"] = KM * (db[ea].mean() + da[eb].mean()) / 2
        if tp:
            wrong = a ^ b
            out["max_km"] = KM * ndi.distance_transform_edt(~(a & b))[wrong].max() if wrong.any() else 0.0
    return out


def main(pred="pred", raw=False):
    """pred: folder of predictions to score. raw: skip the finishing steps and use the old frame-by-frame tracker inputs."""
    PRED = OUT / pred
    sfx = "" if pred == "pred" else "_" + pred.replace("pred_", "")
    tracks = best_tracks()
    names = storms().set_index("storm_id")
    rows = []
    for sid, times in storm_times(tracks).items():
        first = len(rows)
        cands = []
        for t in times:
            f = PRED / f"{t:%Y%m%d%H}.npz"
            if not f.exists():
                continue
            me = [s for s in active(tracks, t) if s["storm_id"] == sid]
            if not me:
                continue
            me = me[0]
            dist, _ = L.polar(me["lat"], me["lon"])
            win = dist < R_EVAL
            p, y = np.load(f), np.load(L.LAB / f"{t:%Y%m%d%H}.npz")
            ts, _ = L.smooth_ir(np.load(FRAMES / f"{t:%Y%m%d%H}.npz")["ir"])
            cold = filters.apply_hysteresis_threshold(-ts, -L.T_GROW, -L.T_SEED)
            r = {"storm_id": sid, "name": names.name[sid], "time": t, "lat": me["lat"], "lon": me["lon"],
                 "vmax_kt": me["vmax_kt"], "status": me["status"],
                 "hours_to_landfall": (t - names.landfall_time[sid]).total_seconds() / 3600}
            cands.append(R.candidates(p["centre"]))
            for head in HEADS:
                m = p[head] if (raw or head != "shield") else R.clean_shield(p["shield"], p["centre"])
                r.update({f"{head}_{k}": v for k, v in scores(m >= 128, y[head], win).items()})
            r.update({f"cold_{k}": v for k, v in scores(cold, y["shield"], win).items() if k in ("iou", "precision", "recall", "edge_km")})
            rows.append(r)
        if len(rows) > first:
            for r, fix in zip(rows[first:], R.global_path((rows[first]["lat"], rows[first]["lon"]), cands, live=True)):
                r.update(track_lat=fix[0] if fix else np.nan, track_lon=fix[1] if fix else np.nan,
                         track_err_km=R.km((r["lat"], r["lon"]), fix) if fix else np.nan)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / f"metrics{sfx}.parquet")
    cols = [c for c in df.columns if c.split("_", 1)[0] in (*HEADS, "cold") and not c.endswith("km2")]
    per = df.groupby(["storm_id", "name"])[cols].mean()
    per.insert(0, "frames", df.groupby(["storm_id", "name"]).size())
    per["track_err_km"] = df.groupby(["storm_id", "name"]).track_err_km.mean()
    per["track_found"] = df.groupby(["storm_id", "name"]).track_err_km.apply(lambda v: v.notna().mean())
    per.round(3).to_csv(OUT / f"metrics_storm{sfx}.csv")
    print(f"{len(df)} frames, {len(per)} storms. Mean over storms (each storm counts once):")
    print(per[cols].mean().round(3).to_string())
    print(f"\nstorm path: mean error {per.track_err_km.mean():.0f} km, median {per.track_err_km.median():.0f} km, "
          f"fix found in {df.track_err_km.notna().mean():.0%} of frames")
    print(per.sort_values("track_err_km")[["frames", "track_err_km", "track_found"]].round(2).tail(6).to_string())
    print("\nmedian over storms:")
    print(per[cols].median().round(3).to_string())
    print("\nworst and best storms by shield IoU:")
    s = per.sort_values("shield_iou")[["frames", "shield_iou", "shield_edge_km", "wind34_iou", "wind50_iou", "wind64_iou"]].round(2)
    print(pd.concat([s.head(5), s.tail(5)]).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pred", raw="--raw" in sys.argv)
