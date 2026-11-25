"""Pack the frames, labels and out-of-sample predictions of every storm for the interactive viewer.

For each of the 46 storms the map is cut to a box around its track, and four files are written to
boundary/viewer/data/:
    {id}_ir.jpg   all infrared frames in one sheet (grey level = temperature code, 180 K + 0.5 K steps)
    {id}_ov.png   same layout, model probabilities: red = cloud shield, green = 34-kt wind, blue = 50-kt wind
    {id}_lb.png   same layout: red = model's 64-kt wind probability, green = labels as bits
                  (16 shield, 32 wind 34, 64 wind 50, 128 wind 64)
    {id}.json     frame times, best track, per-frame scores, coastlines and borders in pixel units
and index.json with one row per storm and the overall scores.

    .venv/bin/python boundary/export_viewer.py
"""
import json

import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import box, shape

import sys

import labels as L
import refine as R
from common import FRAMES, OUT, ROOT, STEP, active, best_tracks, natural_earth, storm_times, storms

PRED = OUT / "pred"
DEST = ROOT / "boundary/viewer/data"
COLS = 8
PAD_LAT, PAD_LON = 8.5, 10.0
HEADS = ("shield", "wind34", "wind50", "wind64")


def outlines(lat_top, lon_left, h, w):
    """Coastlines and borders inside the box, as flat [x0, y0, x1, y1, ...] pixel polylines."""
    view = box(lon_left - 1, lat_top - h * STEP - 1, lon_left + w * STEP + 1, lat_top + 1)

    def lines(name, boundary):
        out = []
        for f in json.loads(natural_earth(name).read_text())["features"]:
            g = shape(f["geometry"])
            if not g.intersects(view):
                continue
            g = (g.boundary if boundary else g).intersection(view)
            for part in getattr(g, "geoms", [g]):
                if part.geom_type != "LineString" or part.length < 0.15:
                    continue
                xy = np.asarray(part.simplify(0.02).coords)
                px = np.column_stack([(xy[:, 0] - lon_left) / STEP, (lat_top - xy[:, 1]) / STEP])
                out.append(np.round(px, 1).ravel().tolist())
        return out

    return (lines("ne_50m_land", True),
            lines("ne_50m_admin_1_states_provinces_lines", False) + lines("ne_50m_admin_0_boundary_lines_land", False))


def quant(p):
    """Probabilities in 16 steps (keeps the PNG small; the viewer interpolates between steps)."""
    return np.minimum((p.astype(np.uint16) + 8) // 17 * 17, 255).astype(np.uint8)


def num(v, nd=1):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def main(pred="pred"):
    PRED = OUT / pred
    sfx = "" if pred == "pred" else "_" + pred.replace("pred_", "")
    DEST.mkdir(parents=True, exist_ok=True)
    tracks = best_tracks()
    met = pd.read_parquet(OUT / f"metrics{sfx}.parquet").set_index(["storm_id", "time"])
    folds = pd.read_csv(OUT / "folds.csv").set_index("storm_id").fold
    index, total = [], 0
    for s in storms().itertuples():
        sid = s.storm_id
        times = [t for t in storm_times(tracks)[sid] if (sid, t) in met.index]
        if not times:
            continue
        m = met.loc[sid].loc[times]
        i0 = int(np.clip(np.floor((L.LAT[0] - (m.lat.max() + PAD_LAT)) / STEP), 0, len(L.LAT) - 1))
        i1 = int(np.clip(np.ceil((L.LAT[0] - (m.lat.min() - PAD_LAT)) / STEP), 0, len(L.LAT)))
        j0 = int(np.clip(np.floor((m.lon.min() - PAD_LON - L.LON[0]) / STEP), 0, len(L.LON) - 1))
        j1 = int(np.clip(np.ceil((m.lon.max() + PAD_LON - L.LON[0]) / STEP), 0, len(L.LON)))
        h, w = i1 - i0, j1 - j0
        rows = int(np.ceil(len(times) / COLS))
        ir = np.zeros((rows * h, COLS * w), np.uint8)
        ov = np.zeros((rows * h, COLS * w, 3), np.uint8)
        lb = np.zeros((rows * h, COLS * w, 3), np.uint8)
        frames = []
        for k, t in enumerate(times):
            r, c = divmod(k, COLS)
            sl = np.s_[r * h:(r + 1) * h, c * w:(c + 1) * w]
            ir[sl] = np.load(FRAMES / f"{t:%Y%m%d%H}.npz")["ir"][i0:i1, j0:j1]
            p, y = np.load(PRED / f"{t:%Y%m%d%H}.npz"), np.load(L.LAB / f"{t:%Y%m%d%H}.npz")
            maps = {hd: p[hd] for hd in HEADS}
            maps["shield"] = R.clean_shield(p["shield"], p["centre"])
            for ch, hd in enumerate(HEADS[:3]):
                ov[sl + (ch,)] = quant(maps[hd][i0:i1, j0:j1])
            lb[sl + (0,)] = quant(p["wind64"][i0:i1, j0:j1])
            lb[sl + (1,)] = sum((16 << b) * (y[hd][i0:i1, j0:j1] == 1) for b, hd in enumerate(HEADS))
            q = m.loc[t]
            cyc = active(tracks, t)
            frames.append({
                "t": f"{t:%Y-%m-%dT%H:%MZ}", "h": num(q.hours_to_landfall, 0), "lat": num(q.lat, 2), "lon": num(q.lon, 2),
                "kt": num(q.vmax_kt, 0), "status": q.status,
                "m": {hd: [num(q[f"{hd}_iou"], 3), num(q[f"{hd}_edge_km"], 0), num(q[f"{hd}_pred_km2"] / 1e3, 1),
                           num(q[f"{hd}_label_km2"] / 1e3, 1)] for hd in HEADS},
                "c": [num(q.track_lat, 2), num(q.track_lon, 2), num(q.track_err_km, 0)],
                "others": [[a["name"].title(), num(a["lat"], 2), num(a["lon"], 2)] for a in cyc if a["storm_id"] != sid],
            })
        Image.fromarray(ir).save(DEST / f"{sid}_ir.jpg", quality=74, optimize=True)
        Image.fromarray(ov).save(DEST / f"{sid}_ov.png", optimize=True)
        Image.fromarray(lb).save(DEST / f"{sid}_lb.png", optimize=True)
        tr = tracks[tracks.storm_id == sid].sort_values("time")
        land, borders = outlines(float(L.LAT[i0]), float(L.LON[j0]), h, w)
        doc = {"id": sid, "name": s.name.title(), "year": int(s.landfall_time.year),
               "landfall": f"{s.landfall_time:%Y-%m-%dT%H:%MZ}",
               "box": {"lat": round(float(L.LAT[i0]), 3), "lon": round(float(L.LON[j0]), 3), "step": STEP, "w": w, "h": h},
               "cols": COLS, "frames": frames,
               "track": [[round(a, 2), round(b, 2), num(c, 0), f"{t:%Y-%m-%dT%H:%MZ}"] for a, b, c, t in zip(tr.lat, tr.lon, tr.vmax_kt, tr.time)],
               "land": land, "borders": borders}
        (DEST / f"{sid}.json").write_text(json.dumps(doc, separators=(",", ":")))
        size = sum((DEST / f"{sid}{e}").stat().st_size for e in ("_ir.jpg", "_ov.png", "_lb.png", ".json"))
        total += size
        index.append({"id": sid, "name": s.name.title(), "year": int(s.landfall_time.year),
                      "landfall": f"{s.landfall_time:%Y-%m-%d}", "peak_kt": num(s.lifetime_vmax_kt, 0),
                      "landfall_kt": num(tr.vmax_kt[tr.time <= s.landfall_time].iloc[-1], 0),
                      "frames": len(times), "fold": int(folds[sid]),
                      "track_err_km": num(m.track_err_km.mean(), 0), "track_found": num(m.track_err_km.notna().mean(), 2),
                      **{f"{hd}_iou": num(m[f"{hd}_iou"].mean(), 3) for hd in HEADS},
                      **{f"{hd}_edge_km": num(m[f"{hd}_edge_km"].mean(), 0) for hd in HEADS}})
        print(f"{sid} {s.name:10s} {len(times):3d} frames {w}x{h} {size / 1e6:.2f} MB", flush=True)
    per = met.groupby(level=0).mean(numeric_only=True)
    keys = [f"{hd}_{k}" for hd in HEADS for k in ("iou", "precision", "recall", "edge_km")] + ["cold_iou", "cold_edge_km"]
    summary = {k: num(per[k].mean(), 0 if k.endswith("km") else 3) for k in keys}
    summary.update(frames=int(len(met)), storms=int(len(per)), track_err_km=num(per.track_err_km.mean(), 0),
                   track_found=num(met.track_err_km.notna().mean(), 2))
    (DEST / "index.json").write_text(json.dumps({"storms": index, "summary": summary}, separators=(",", ":")))
    print(f"total {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pred")
