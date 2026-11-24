"""Figures and numbers for the slide deck. Run after evaluate.py.

    .venv/bin/python boundary/report/make_figures.py [pred_folder]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import labels as L  # noqa: E402
import refine as R  # noqa: E402
from common import FRAMES, OUT, best_tracks, kelvin, natural_earth  # noqa: E402

FIG = Path(__file__).parent / "fig"
INK, MUTED, GRID = "#1b2733", "#5c6b7a", "#dfe5ea"
C = {"shield": "#35d0ff", "wind34": "#ffd24a", "wind50": "#ff8a3c", "wind64": "#ff4d5e"}
NAMES = {"shield": "Cloud shield", "wind34": "Winds of 34 knots or more", "wind50": "Winds of 50 knots or more", "wind64": "Winds of 64 knots or more"}
SHORT = {"shield": "Cloud shield", "wind34": "34 knot winds", "wind50": "50 knot winds", "wind64": "64 knot winds"}
HEADS = list(C)
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 15, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def coast(ax):
    for f in json.loads(natural_earth("ne_50m_land").read_text())["features"]:
        g = f["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:
            xy = np.asarray(poly[0])
            ax.plot(xy[:, 0], xy[:, 1], color="#9fb3c4", lw=0.6, zorder=2)


def frame_figure(pred, met, sid, t, name, out, pad=9.0):
    """One satellite frame with the model's outlines (solid), the reference outlines (dashed) and both paths."""
    p, y = np.load(OUT / pred / f"{t:%Y%m%d%H}.npz"), np.load(L.LAB / f"{t:%Y%m%d%H}.npz")
    ir = kelvin(np.load(FRAMES / f"{t:%Y%m%d%H}.npz")["ir"])
    m = met[met.storm_id == sid].sort_values("time")
    now = m[m.time == t].iloc[0]
    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    ax.imshow(ir, cmap="gray_r", vmin=195, vmax=300, extent=[L.LON[0], L.LON[-1], L.LAT[-1], L.LAT[0]], aspect="auto", zorder=0)
    coast(ax)
    for hd in HEADS:
        pm = (R.clean_shield(p["shield"], p["centre"]) if hd == "shield" else p[hd]).astype(float)
        if (pm >= 128).any():
            ax.contour(L.LON, L.LAT, pm, [127.5], colors=C[hd], linewidths=2.4, zorder=4)
        ym = (y[hd] == 1).astype(float)
        if ym.any():
            ax.contour(L.LON, L.LAT, ym, [0.5], colors="white", linewidths=1.1, linestyles="--", zorder=5)
    ax.plot(m.lon, m.lat, color="white", lw=2.2, zorder=6)
    ax.plot(m.track_lon, m.track_lat, color="#8dff7a", lw=2.2, zorder=7)
    ax.set_xlim(now.lon - pad * 1.25, now.lon + pad * 1.25)
    ax.set_ylim(now.lat - pad, now.lat + pad)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def bars_versions(vers, out):
    """Overlap with the reference for each boundary, version by version."""
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cols = ["#c3ccd6", "#8fb4d9", "#2f6fb5"][-len(vers):]
    w = 0.8 / len(vers)
    for k, (lab, per) in enumerate(vers.items()):
        v = [per[f"{h}_iou"].mean() for h in HEADS]
        x = np.arange(4) + (k - (len(vers) - 1) / 2) * w
        ax.bar(x, v, w * 0.92, color=cols[k], label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=13, color=INK)
    ax.set_xticks(np.arange(4), [SHORT[h] for h in HEADS])
    ax.set_ylim(0, 0.8); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_ylabel("Overlap with the reference outline")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def paths_figure(met, sids, names, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, sid in zip(axes.ravel(), sids):
        m = met[met.storm_id == sid].sort_values("time")
        ax.set_facecolor("#0e1620")
        coast(ax)
        ax.plot(m.lon, m.lat, color="white", lw=2.4, label="NOAA best track")
        ax.plot(m.track_lon, m.track_lat, color="#8dff7a", lw=2.0, marker="o", ms=2.5, label="Our model")
        cx, cy = (m.lon.min() + m.lon.max()) / 2, (m.lat.min() + m.lat.max()) / 2
        r = max(m.lon.max() - m.lon.min(), (m.lat.max() - m.lat.min()) * 1.3, 8) / 2 + 2.5
        ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy - r / 1.3, cy + r / 1.3)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{names[sid]}: {m.track_err_km.mean():.0f} km average gap", fontsize=14, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def bars_strength(met, out):
    cat = pd.cut(met.vmax_kt, [0, 63, 95, 200], labels=["Tropical storm\nor weaker", "Category 1 or 2\nhurricane", "Category 3 to 5\nhurricane"])
    d = met.copy()
    for h in HEADS:      # score a boundary only where the reference has one
        d.loc[d[f"{h}_label_km2"] <= 0, f"{h}_iou"] = np.nan
    g = d.groupby(cat, observed=True)[[f"{h}_iou" for h in HEADS]].mean()
    g[d.groupby(cat, observed=True)[[f"{h}_iou" for h in HEADS]].count() < 20] = np.nan
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    w = 0.2
    for k, h in enumerate(HEADS):
        x = np.arange(3) + (k - 1.5) * w
        v = g[f"{h}_iou"].to_numpy()
        ax.bar(x, np.nan_to_num(v), w * 0.92, color=C[h], edgecolor="#1b2733", linewidth=0.4, label=SHORT[h])
        for xi, vi in zip(x, v):
            if np.isfinite(vi):
                ax.text(xi, vi + 0.012, f"{vi:.2f}", ha="center", fontsize=12)
    ax.set_xticks(np.arange(3), g.index)
    ax.set_ylim(0, 1); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.set_ylabel("Overlap with the reference outline")
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return g


def main(pred):
    FIG.mkdir(exist_ok=True)
    sfx = "" if pred == "pred" else "_" + pred.replace("pred_", "")
    met = pd.read_parquet(OUT / f"metrics{sfx}.parquet")
    per = pd.read_csv(OUT / f"metrics_storm{sfx}.csv")
    names = met.drop_duplicates("storm_id").set_index("storm_id").name.str.title().to_dict()
    vers = {"First model": pd.read_csv(OUT / "v1/metrics_storm.csv"), "Second model": pd.read_csv(OUT / "v3/metrics_storm.csv"), "Final model": per}
    bars_versions(vers, FIG / "versions.png")
    frame_figure(pred, met, "AL092022", pd.Timestamp("2022-09-28 03:00"), "Ian", FIG / "ian.png")
    frame_figure(pred, met, "AL142018", pd.Timestamp("2018-10-10 12:00"), "Michael", FIG / "michael.png")
    order = per.sort_values("track_err_km").storm_id.tolist()
    pick = ["AL092022", "AL142018", "AL092017", "AL172022", order[len(order) // 2], order[-1]]
    paths_figure(met, pick, names, FIG / "paths.png")
    g = bars_strength(met, FIG / "strength.png")

    # numbers for the deck
    num = {"frames": int(len(met)), "storms": int(len(per))}
    for h in HEADS:
        has = met[f"{h}_label_km2"] > 0
        rm, rn = np.sqrt(met.loc[has, f"{h}_pred_km2"] / np.pi), np.sqrt(met.loc[has, f"{h}_label_km2"] / np.pi)
        num[h] = {"iou": round(per[f"{h}_iou"].mean(), 3), "edge_km": round(per[f"{h}_edge_km"].mean()), "precision": round(per[f"{h}_precision"].mean(), 2),
                  "recall": round(per[f"{h}_recall"].mean(), 2), "max_km": round(per[f"{h}_max_km"].mean()),
                  "radius_noaa_km": round(rn.mean()), "radius_model_km": round(rm.mean()), "radius_abs_diff_km": round((rm - rn).abs().median()),
                  "area_ratio": round(met.loc[has, f"{h}_pred_km2"].sum() / met.loc[has, f"{h}_label_km2"].sum(), 2),
                  "drew_nothing": round(float((met.loc[has, f"{h}_pred_km2"] == 0).mean()), 2), "storms_with_label": int(met[has].storm_id.nunique())}
        for lab, v in vers.items():
            num[h][lab] = round(v[f"{h}_iou"].mean(), 3)
    num["cold_iou"] = round(per.cold_iou.mean(), 3)
    e = met.track_err_km
    num["path"] = {"found": round(float(e.notna().mean()), 3), "median_km": round(float(e.median())), "storm_mean_km": round(float(per.track_err_km.mean())),
                   "within100": round(float((e.dropna() < 100).mean()), 2), "within200": round(float((e.dropna() < 200).mean()), 2)}
    cat = pd.cut(met.vmax_kt, [0, 63, 95, 200], labels=["ts", "c12", "c35"])
    num["path_by_strength"] = {k: round(float(v)) for k, v in met.groupby(cat, observed=True).track_err_km.median().items()}
    num["found_by_strength"] = {k: round(float(v), 2) for k, v in met.groupby(cat, observed=True).track_err_km.apply(lambda s: s.notna().mean()).items()}
    num["strength"] = {str(k).split("\n")[0]: {h: (None if pd.isna(v[f"{h}_iou"]) else round(float(v[f"{h}_iou"]), 2)) for h in HEADS} for k, v in g.iterrows()}
    w = per.sort_values("shield_iou")
    num["worst"] = [[r["name"].title(), round(r.shield_iou, 2)] for _, r in w.head(4).iterrows()]
    num["best"] = [[r["name"].title(), round(r.shield_iou, 2)] for _, r in w.tail(4).iterrows()]
    (FIG / "numbers.json").write_text(json.dumps(num, indent=1))
    print(json.dumps(num, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "pred")
