"""Visual guide to the storm models: real inputs and outputs of StormNet and the U-Net boundary tracker.
Reads only saved files (pictures, saved predictions, logs). Run with the project's .venv python.
"""
import json, sys, traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path("/Users/anthony/StormSight")
SAT, BND = ROOT / "data/satellite", ROOT / "data/processed/boundary"
OUT = ROOT / "side_projects/presentations/StormSight storm models - visual guide.pdf"
STEP, NM = 0.07, 1.852
WINDS, QUADS = (34, 50, 64), ("ne", "se", "sw", "nw")
WCOL = {34: "#ffd24a", 50: "#ff8a3c", 64: "#ff2d55"}
INK, MUTED, BG = "#1A1F24", "#56616B", "#F4F6F8"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "figure.facecolor": "white", "axes.edgecolor": "#9AA4AE"})

glat, glon = -70.0 + STEP * np.arange(2000), -180.0 + STEP * np.arange(5143)
i0, i1 = np.searchsorted(glat, [5.0, 50.0]); j0, j1 = np.searchsorted(glon, [-110.0, -45.0])
ULAT, ULON = glat[i0:i1][::-1].copy(), glon[j0:j1].copy()          # U-Net map grid (north to south)
UEXT = [ULON[0], ULON[-1], ULAT[-1], ULAT[0]]

S = pd.read_parquet(SAT / "samples.parquet")
P = pd.read_parquet(SAT / "test_predictions.parquet")
D = P.merge(S, on=["storm_id", "time"], suffixes=("", "_true"))
D["err_km"] = np.hypot((D.lat - D.lat_true) * 111.19, (D.lon - D.lon_true) * 111.19 * np.cos(np.radians(D.lat_true)))
M = pd.read_parquet(BND / "metrics_v4.parquet")

try:
    import requests
    f = ROOT / "data/raw/naturalearth/ne_50m_coastline.geojson"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(requests.get("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_coastline.geojson", timeout=60).content)
    COAST = [np.array(g["geometry"]["coordinates"]) for g in json.loads(f.read_text())["features"] if g["geometry"]["type"] == "LineString"]
except Exception as e:
    print("no coastline:", e); COAST = []


def coast(ax, color="#00c2a8", lw=0.7):
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for c in COAST:
        ax.plot(c[:, 0], c[:, 1], color=color, lw=lw, zorder=3)
    ax.set_xlim(xl); ax.set_ylim(yl)


def kel(code):
    return np.where(code == 0, np.nan, 180.0 + 0.5 * code.astype(np.float32))


def crop(sid, t):
    z = np.load(SAT / "crops" / f"{sid}_{t:%Y%m%d%H}.npz")
    return kel(z["ir"]), kel(z["wv"])


def crop_ext(lat, lon):
    h = 128 * STEP
    return [lon - h, lon + h, lat - h, lat + h]


def ring(lat, lon, r4):
    """Outline of a wind area from four quadrant radii (nm), the way the answer key draws it."""
    r = np.nan_to_num(np.asarray(r4, float)) * NM
    b = np.arange(0, 361, 3.0)
    rad = np.interp(b, [-45, 45, 135, 225, 315, 405], [r[3], r[0], r[1], r[2], r[3], r[0]])
    return lon + rad * np.sin(np.radians(b)) / (111.19 * np.cos(np.radians(lat))), lat + rad * np.cos(np.radians(b)) / 111.19


def radii(row, kt, true=False):
    return [row[f"r{kt}_{q}{'_true' if true else ''}"] for q in QUADS]


def show_ir(ax, img, ext, cmap="gray_r", vmin=195, vmax=300):
    im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, extent=ext, aspect="auto", origin="upper")
    ax.set_xticks([]); ax.set_yticks([])
    return im


def page(pdf, title, sub, n=[0]):
    n[0] += 1
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.04, 0.945, title, fontsize=20, fontweight="bold", color=INK, va="center")
    fig.text(0.04, 0.895, sub, fontsize=11, color=MUTED, va="center", wrap=True)
    fig.text(0.96, 0.025, str(n[0]), fontsize=9, color=MUTED, ha="right")
    return fig


def note(fig, text, y=0.045):
    fig.text(0.04, y, text, fontsize=10.5, color=INK, va="center")


def overlay(ax, row, lw=1.8):
    """Predicted (solid) and recorded (dashed) wind areas and centers of one StormNet reading."""
    for kt in WINDS:
        if np.nanmax(np.nan_to_num(radii(row, kt))) > 0:
            ax.plot(*ring(row.lat, row.lon, radii(row, kt)), color=WCOL[kt], lw=lw, zorder=5)
        if np.nanmax(np.nan_to_num(radii(row, kt, True))) > 0:
            ax.plot(*ring(row.lat_true, row.lon_true, radii(row, kt, True)), color=WCOL[kt], lw=lw, ls=(0, (4, 3)), zorder=5)
    ax.plot(row.lon, row.lat, "x", color="#00e5ff", ms=10, mew=2.5, zorder=6)
    ax.plot(row.lon_true, row.lat_true, "o", mfc="none", mec="white", ms=11, mew=2, zorder=6)


# ---------- pick the example storm (Ian 2022) and time
SID = "AL092022"
ian = D[D.storm_id == SID].sort_values("time").reset_index(drop=True)
have = [t for t in ian.time if all((BND / "frames" / f"{t - pd.Timedelta(hours=h):%Y%m%d%H}.npz").exists() for h in (0, 3, 6))
        and (BND / "pred_v4" / f"{t:%Y%m%d%H}.npz").exists()]
T0 = ian[ian.time.isin(have)].sort_values("vmax_kt_true").time.iloc[-1]
R0 = ian[ian.time == T0].iloc[0]
NAME = f"Hurricane Ian, {T0:%d %b %Y %H:%M} UTC"
print("example:", SID, T0, "true wind", R0.vmax_kt_true)


def p_pipeline(pdf):
    fig = page(pdf, "The whole process on one page", "Boxes are steps. Arrows show what each step passes to the next. Blue boxes are the two neural networks explained in this guide.")
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.8]); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")

    def box(x, y, w, h, head, body, fc="#FFFFFF", ec="#9AA4AE"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h - 1.7, head, ha="center", va="top", fontsize=11, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top", fontsize=9, color=INK, linespacing=1.35)

    def arrow(a, b, text="", dy=1.2):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#2B5C8A"))
        if text:
            ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, text, ha="center", fontsize=8.5, color="#2B5C8A")

    blue = "#DCE9F5"
    ax.text(1, 58, "A. Storm forecast (this guide)", fontsize=12, fontweight="bold", color="#2B5C8A")
    box(1, 38, 16, 16, "Satellite pictures", "GridSat-B1 archive\ninfrared + water vapour\nevery 3 hours, 8 km pixels", BG)
    box(22, 38, 19, 16, "U-Net boundary tracker", "IN: whole-Atlantic map,\n3 times (6 pictures)\nOUT: 5 maps: cloud shield,\n34/50/64-kt areas, center", blue, "#2B5C8A")
    box(46, 38, 19, 16, "StormNet", "IN: 1,500 km crop around\nthe storm (2 pictures) + latitude\nOUT: 16 numbers: center,\nwind, pressure, 12 radii", blue, "#2B5C8A")
    box(70, 38, 13, 16, "Boosted trees", "XGBoost\n15 small models\ncorrect a first guess", "#FFFFFF")
    box(87, 38, 12, 16, "12-hour forecast", "position\npeak wind\nwind radii", "#E8F3E8", "#3C8A4B")
    arrow((17.5, 46), (21.6, 46)); arrow((41.5, 46), (45.6, 46), "first\ndetection", 1.6); arrow((65.5, 46), (69.6, 46), "storm now"); arrow((83.5, 46), (86.6, 46))
    box(62, 21, 21, 11, "12 weather models", "GFS, ECMWF, HWRF, ...\nposition and wind, now and +12 h", BG)
    arrow((76.5, 32.5), (76.5, 37.6))
    box(87, 21, 12, 11, "Scored against", "NOAA's record,\nand NOAA's\nofficial forecast", BG)
    arrow((93, 37.6), (93, 32.5))
    ax.text(1, 31, "How the two networks differ", fontsize=11, fontweight="bold", color=INK)
    ax.text(1, 29.3, "U-Net: looks at the whole ocean, is not told where the storm is, and outputs maps (one value per pixel).\n"
                     "StormNet: looks at a close-up of one storm and outputs 16 numbers that describe it.\n"
                     "Combined: the U-Net detects the storm, StormNet then tracks and measures it every 6 hours.", fontsize=9.5, va="top", color=INK, linespacing=1.5)
    ax.plot([1, 99], [16.5, 16.5], color="#C9D1D9", lw=1)
    ax.text(1, 14, "B. Land around each county (tested for outages, no gain)", fontsize=12, fontweight="bold", color=MUTED)
    box(1, 1, 16, 10.5, "Sentinel-2 tiles", "13,416 pictures, 10 m pixels\n8 per county, before the storm", BG)
    box(22, 1, 19, 10.5, "Land-cover U-Net", "OUT: land type and tree height\nfor every pixel", "#FFFFFF")
    box(46, 1, 19, 10.5, "County tree measures", "trees near buildings,\ntall trees, x chance of wind", "#FFFFFF")
    box(70, 1, 29, 10.5, "Best outage model (XGBoost)", "ranking 0.570 without, 0.570 with:\nno measurable change", "#FFFFFF")
    arrow((17.5, 6), (21.6, 6)); arrow((41.5, 6), (45.6, 6)); arrow((65.5, 6), (69.6, 6))
    pdf.savefig(fig); plt.close(fig)


def p_sn_input(pdf):
    ir, wv = crop(SID, T0)
    ext = crop_ext(R0.lat_true, R0.lon_true)
    fig = page(pdf, "StormNet, step 1: what goes in", f"{NAME}. Two pictures of the same square, about 2,000 km wide, plus one number (latitude). Nothing else.")
    for k, (img, name, cm, lim) in enumerate([(ir, "Input 1: infrared (cloud-top temperature, K)", "gray_r", (195, 300)), (wv, "Input 2: water vapour (K)", "bone_r", (200, 260))]):
        ax = fig.add_axes([0.04 + 0.35 * k, 0.12, 0.31, 0.7])
        im = show_ir(ax, img, ext, cm, *lim); coast(ax)
        h = 96 * STEP
        ax.add_patch(Rectangle((R0.lon - h, R0.lat - h), 2 * h, 2 * h, fill=False, ec="#00e5ff", lw=2))
        ax.set_title(name); fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax = fig.add_axes([0.75, 0.12, 0.22, 0.7]); ax.axis("off")
    ax.text(0, 0.98, "Input 3: latitude", fontsize=11, fontweight="bold", va="top")
    ax.text(0, 0.91, f"{R0.lat:.1f}° N", fontsize=26, fontweight="bold", color="#2B5C8A", va="top")
    ax.text(0, 0.76, "How to read the pictures", fontsize=11, fontweight="bold", va="top")
    ax.text(0, 0.70, "Dark = cold = high cloud tops.\nA strong hurricane has a ring of\nvery cold cloud around a warm eye.\n\n"
                     "The blue square is the 192 x 192\npixel window (1,500 km) that the\nnetwork actually reads. It is cut\naround the network's own estimate\nof the center, not the true center.\n\n"
                     "Green lines are coastlines, drawn\nhere for orientation only. The\nnetwork does not see them.", fontsize=10, va="top", linespacing=1.4)
    pdf.savefig(fig); plt.close(fig)


def p_sn_output(pdf):
    ir, _ = crop(SID, T0)
    ext = crop_ext(R0.lat_true, R0.lon_true)
    fig = page(pdf, "StormNet, step 2: what comes out", f"{NAME}. The network outputs 16 numbers. Here they are drawn on the picture and listed next to NOAA's record.")
    ax = fig.add_axes([0.04, 0.1, 0.42, 0.74]); show_ir(ax, ir, ext); coast(ax); overlay(ax, R0, 2.2)
    ax.set_title("The 16 numbers drawn on the infrared picture")
    hs = [plt.Line2D([], [], color=WCOL[k], lw=2.2, label=f"{k}-kt wind area, StormNet") for k in WINDS] + \
         [plt.Line2D([], [], color="white", lw=2, ls="--", label="same areas, NOAA record (dashed)"),
          plt.Line2D([], [], marker="x", color="#00e5ff", ls="", mew=2.5, ms=9, label="center, StormNet"),
          plt.Line2D([], [], marker="o", mfc="none", mec="white", ls="", mew=2, ms=9, label="center, NOAA record")]
    ax.legend(handles=hs, loc="lower left", fontsize=8, facecolor="#30363d", labelcolor="white", framealpha=0.85)
    ax = fig.add_axes([0.5, 0.52, 0.47, 0.32]); ax.axis("off")
    rows = [("Center (2 numbers)", f"{R0.lat:.2f}° N, {abs(R0.lon):.2f}° W", f"{R0.lat_true:.2f}° N, {abs(R0.lon_true):.2f}° W", f"{R0.err_km:.0f} km apart"),
            ("Peak wind (1)", f"{R0.vmax_kt:.0f} kt", f"{R0.vmax_kt_true:.0f} kt", f"{R0.vmax_kt - R0.vmax_kt_true:+.0f} kt"),
            ("Central pressure (1)", f"{R0.mslp_mb:.0f} mb", f"{R0.mslp_mb_true:.0f} mb", f"{R0.mslp_mb - R0.mslp_mb_true:+.0f} mb")]
    tb = ax.table(cellText=rows, colLabels=["Output", "StormNet", "NOAA record", "Difference"], loc="upper center", cellLoc="left", colWidths=[0.3, 0.27, 0.27, 0.16])
    tb.auto_set_font_size(False); tb.set_fontsize(10.5); tb.scale(1, 2.0)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#B5BABE")
        if r == 0: cell.set_facecolor("#CBD6E0"); cell.set_text_props(fontweight="bold")
    ax = fig.add_axes([0.54, 0.12, 0.43, 0.34])
    lab = [f"{k} {q.upper()}" for k in WINDS for q in QUADS]
    pr = [R0[f"r{k}_{q}"] for k in WINDS for q in QUADS]; tr = [R0[f"r{k}_{q}_true"] for k in WINDS for q in QUADS]
    x = np.arange(12)
    ax.bar(x - 0.2, pr, 0.4, color=[WCOL[k] for k in WINDS for _ in QUADS], label="StormNet")
    ax.bar(x + 0.2, tr, 0.4, color="#8C96A0", label="NOAA record")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("radius (nautical miles)")
    ax.set_title("Wind radii (12 numbers): how far each wind speed reaches in each quadrant"); ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    pdf.savefig(fig); plt.close(fig)


def p_sn_gallery(pdf):
    fig = page(pdf, "StormNet on eight other storms it was not trained on", "Solid lines and the blue cross are StormNet. Dashed lines and the white circle are NOAA's record. Yellow 34 kt, orange 50 kt, red 64 kt.")
    picks = []
    pool = D[(~D.seeded) & D.r34_ne_true.notna() & (D.storm_id != SID)]
    for lo, hi in [(35, 45), (45, 60), (60, 75), (75, 90), (90, 105), (105, 120), (120, 140), (140, 200)]:
        g = pool[(pool.vmax_kt_true >= lo) & (pool.vmax_kt_true < hi) & ~pool.storm_id.isin([p.storm_id for p in picks])]
        if len(g):
            picks.append(g.sample(1, random_state=3).iloc[0])
    for k, r in enumerate(picks[:8]):
        ax = fig.add_axes([0.04 + 0.235 * (k % 4), 0.47 - 0.4 * (k // 4), 0.215, 0.35])
        ir, _ = crop(r.storm_id, r.time); show_ir(ax, ir, crop_ext(r.lat_true, r.lon_true)); coast(ax); overlay(ax, r, 1.5)
        ax.set_title(f"{r['name'].title()} {r.time:%d %b %Y %H}Z\nwind: StormNet {r.vmax_kt:.0f} kt, record {r.vmax_kt_true:.0f} kt · center {r.err_km:.0f} km off", fontsize=8.8)
    pdf.savefig(fig); plt.close(fig)


def p_sn_track(pdf):
    fig = page(pdf, "StormNet tracking one storm for its whole life", "Hurricane Ian, 2022. StormNet is given the position once, at the first picture. After that, each picture is cut where its own earlier estimates point.")
    ax = fig.add_axes([0.04, 0.1, 0.4, 0.74])
    ax.plot(ian.lon_true, ian.lat_true, "-o", color="#1A1F24", ms=3.5, lw=1.5, label="NOAA record")
    ax.plot(ian.lon, ian.lat, "-o", color="#2B6CB0", ms=3.5, lw=1.5, label="StormNet")
    for a in ian.itertuples():
        ax.plot([a.lon, a.lon_true], [a.lat, a.lat_true], color="#C53030", lw=0.6)
    ax.set_xlim(ian.lon_true.min() - 4, ian.lon_true.max() + 4); ax.set_ylim(ian.lat_true.min() - 3, ian.lat_true.max() + 3)
    coast(ax, "#6B7780", 0.8); ax.set_aspect(1.1); ax.set_title(f"Center every 6 hours (mean distance {ian.err_km.mean():.0f} km; red = the gap)")
    ax.legend(frameon=False); ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    for k, (c, lab) in enumerate([("vmax_kt", "Peak wind (kt)"), ("mslp_mb", "Central pressure (mb)")]):
        ax = fig.add_axes([0.52, 0.52 - 0.42 * k, 0.45, 0.32])
        ax.plot(ian.time, ian[c + "_true"], color="#1A1F24", lw=2, label="NOAA record"); ax.plot(ian.time, ian[c], color="#2B6CB0", lw=2, label="StormNet")
        ax.axvline(T0, color="#C53030", lw=1, ls=":"); ax.set_title(lab + f"  (mean error {np.abs(ian[c] - ian[c + '_true']).mean():.1f})")
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", labelsize=8)
        if k == 0: ax.legend(frameon=False)
    note(fig, "The dotted red line marks the time used on the previous pages.", 0.03)
    pdf.savefig(fig); plt.close(fig)


def p_sn_all(pdf):
    fig = page(pdf, "StormNet on all 156 test storms (3,162 readings, 2018–2025)", "Each dot is one reading. A perfect model would put every dot on the diagonal line. Means here are over readings. The slides average per storm (7.7 kt, 60 km).")
    ax = fig.add_axes([0.05, 0.12, 0.27, 0.7])
    ax.scatter(D.vmax_kt_true, D.vmax_kt, s=4, alpha=0.25, color="#2B6CB0"); ax.plot([15, 165], [15, 165], color="#C53030", lw=1)
    ax.set_xlabel("NOAA record, peak wind (kt)"); ax.set_ylabel("StormNet (kt)"); ax.set_title(f"Peak wind: mean error {np.abs(D.vmax_kt - D.vmax_kt_true).mean():.1f} kt")
    ax = fig.add_axes([0.38, 0.12, 0.27, 0.7])
    k = D.dropna(subset=["mslp_mb_true"])
    ax.scatter(k.mslp_mb_true, k.mslp_mb, s=4, alpha=0.25, color="#2B6CB0"); ax.plot([900, 1015], [900, 1015], color="#C53030", lw=1)
    ax.set_xlabel("NOAA record, pressure (mb)"); ax.set_ylabel("StormNet (mb)"); ax.set_title(f"Pressure: mean error {np.abs(k.mslp_mb - k.mslp_mb_true).mean():.1f} mb")
    ax = fig.add_axes([0.71, 0.12, 0.26, 0.7])
    ax.hist(D.err_km.clip(upper=300), bins=40, color="#2B6CB0"); ax.axvline(D.err_km.mean(), color="#C53030", lw=1.5)
    ax.set_xlabel("distance between StormNet's center and the record (km)"); ax.set_ylabel("readings")
    ax.set_title(f"Center: mean {D.err_km.mean():.0f} km, median {D.err_km.median():.0f} km")
    for a in fig.axes: a.spines[["top", "right"]].set_visible(False)
    note(fig, "The wind plot shows the main weakness: StormNet under-estimates the strongest hurricanes (dots below the line on the right).")
    pdf.savefig(fig); plt.close(fig)


def uframe(t):
    z = np.load(BND / "frames" / f"{t:%Y%m%d%H}.npz"); return kel(z["ir"]), kel(z["wv"])


def p_un_input(pdf):
    fig = page(pdf, "U-Net boundary tracker, step 1: what goes in", f"{NAME}. Six pictures of the same fixed map (5–50° N, 110–45° W). The model is not told where the storm is.")
    for j, h in enumerate((0, 3, 6)):
        t = T0 - pd.Timedelta(hours=h); ir, wv = uframe(t)
        for i, (img, nm, cm, lim) in enumerate([(ir, "infrared", "gray_r", (195, 300)), (wv, "water vapour", "bone_r", (200, 260))]):
            ax = fig.add_axes([0.04 + 0.315 * j, 0.47 - 0.4 * i, 0.3, 0.36]); show_ir(ax, img, UEXT, cm, *lim); coast(ax, lw=0.5)
            ax.set_title(f"{nm}, {'now' if h == 0 else f'{h} hours earlier'} ({t:%d %b %H}Z)", fontsize=10)
    note(fig, "Three times are given so that the model can see rotation and movement. Coastlines are drawn for orientation only.")
    pdf.savefig(fig); plt.close(fig)


def p_un_raw(pdf):
    q = np.load(BND / "pred_v4" / f"{T0:%Y%m%d%H}.npz"); ir, _ = uframe(T0)
    fig = page(pdf, "U-Net boundary tracker, step 2: what comes out", f"{NAME}. Five maps the same size as the input. Each pixel is a probability from 0 to 1.")
    names = [("shield", "Cloud shield"), ("wind34", "34-kt wind area"), ("wind50", "50-kt wind area"), ("wind64", "64-kt (hurricane-force) area"), ("centre", "Storm center")]
    ax = fig.add_axes([0.04, 0.47, 0.3, 0.36]); show_ir(ax, ir, UEXT); coast(ax, lw=0.5); ax.set_title("for reference: the infrared input, now", fontsize=10)
    for k, (key, nm) in enumerate(names):
        kk = k + 1
        ax = fig.add_axes([0.04 + 0.305 * (kk % 3), 0.47 - 0.4 * (kk // 3), 0.29, 0.36])
        im = ax.imshow(q[key] / 255.0, cmap="magma", vmin=0, vmax=1, extent=UEXT, aspect="auto"); coast(ax, "#7fdfff", 0.4)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"output {k + 1}: {nm}", fontsize=10)
    cax = fig.add_axes([0.95, 0.07, 0.008, 0.76]); fig.colorbar(im, cax=cax)
    note(fig, "Bright = the model is confident that the pixel belongs to that area. A pixel counts as inside when the probability is above 0.5.", 0.035)
    pdf.savefig(fig); plt.close(fig)


def uzoom(ax, t, row, half=9.0, legend=False):
    q = np.load(BND / "pred_v4" / f"{t:%Y%m%d%H}.npz"); ir, _ = uframe(t)
    show_ir(ax, ir, UEXT)
    ax.contour(ULON, ULAT, q["shield"].astype(float), [127.5], colors="#35d0ff", linewidths=1.6)
    for kt in WINDS:
        if (q[f"wind{kt}"] >= 128).any():
            ax.contour(ULON, ULAT, q[f"wind{kt}"].astype(float), [127.5], colors=WCOL[kt], linewidths=1.8)
        rr = [row[f"r{kt}_{qd}"] for qd in QUADS]
        if np.nanmax(np.nan_to_num(rr)) > 0:
            ax.plot(*ring(row.lat, row.lon, rr), color=WCOL[kt], lw=1.4, ls=(0, (4, 3)))
    c = q["centre"].astype(float)
    win = (np.abs(ULAT[:, None] - row.lat) < half) & (np.abs(ULON[None, :] - row.lon) < half)
    if (c * win).max() >= 32:
        i, j = np.unravel_index(np.argmax(c * win), c.shape); ax.plot(ULON[j], ULAT[i], "+", color="#8dff7a", ms=14, mew=2.5)
    ax.plot(row.lon, row.lat, "o", mfc="none", mec="white", ms=11, mew=2)
    ax.set_xlim(row.lon - half * 1.25, row.lon + half * 1.25); ax.set_ylim(row.lat - half, row.lat + half); coast(ax, lw=0.6)


def p_un_overlay(pdf):
    row = S[(S.storm_id == SID) & (S.time == T0)].iloc[0]
    fig = page(pdf, "U-Net output compared with NOAA's record", f"{NAME}, zoomed in. The probability maps are turned into outlines at probability 0.5.")
    ax = fig.add_axes([0.04, 0.1, 0.58, 0.74]); uzoom(ax, T0, row)
    hs = [plt.Line2D([], [], color="#35d0ff", lw=2, label="cloud shield, U-Net")] + [plt.Line2D([], [], color=WCOL[k], lw=2, label=f"{k}-kt wind area, U-Net") for k in WINDS] + \
         [plt.Line2D([], [], color="white", lw=1.6, ls="--", label="wind areas, NOAA record (dashed)"),
          plt.Line2D([], [], marker="+", color="#8dff7a", ls="", mew=2.5, ms=11, label="center, U-Net (peak of the center map)"),
          plt.Line2D([], [], marker="o", mfc="none", mec="white", ls="", mew=2, ms=9, label="center, NOAA record")]
    ax.legend(handles=hs, loc="lower left", fontsize=8.5, facecolor="#30363d", labelcolor="white", framealpha=0.85)
    m = M[(M.storm_id == SID) & (M.time == T0)]
    ax = fig.add_axes([0.66, 0.1, 0.31, 0.74]); ax.axis("off")
    txt = "How this frame was scored\n\n"
    if len(m):
        m = m.iloc[0]
        txt += "Overlap with the record (1 = identical, 0 = none):\n" + "".join(f"   {k}-kt area: {m[f'wind{k}_iou']:.2f}\n" for k in WINDS if pd.notna(m[f"wind{k}_iou"]))
        txt += f"   cloud shield: {m.shield_iou:.2f}\n\nCenter: {m.track_err_km:.0f} km from the record\n\n"
    txt += ("Overlap = shared area divided by the area\ncovered by either outline.\n\n"
            "Difference from StormNet: the U-Net outputs\nthe actual shape of each area, pixel by pixel.\nStormNet outputs only four radii per wind\nspeed, so its areas are always four joined arcs.\n\n"
            "The cloud shield has no NOAA record. Its\ntraining labels were made from the infrared\npicture by image processing.")
    ax.text(0, 1, txt, va="top", fontsize=10.5, linespacing=1.45)
    pdf.savefig(fig); plt.close(fig)


def p_un_time(pdf):
    fig = page(pdf, "U-Net outlines over three days", "Hurricane Ian, one frame every 12 hours. Solid = U-Net, dashed = NOAA record, green + = U-Net center, white circle = recorded center.")
    ts = [t for t in sorted(S[S.storm_id == SID].time) if (BND / "pred_v4" / f"{t:%Y%m%d%H}.npz").exists() and t.hour in (0, 12)][-6:]
    for k, t in enumerate(ts):
        row = S[(S.storm_id == SID) & (S.time == t)].iloc[0]
        ax = fig.add_axes([0.04 + 0.315 * (k % 3), 0.47 - 0.4 * (k // 3), 0.3, 0.36]); uzoom(ax, t, row, 8.0)
        ax.set_title(f"{t:%d %b %H}Z · recorded wind {row.vmax_kt:.0f} kt", fontsize=10)
    pdf.savefig(fig); plt.close(fig)


def p_handoff(pdf):
    H = pd.read_parquet(SAT / "handoff_predictions.parquet"); seeds = pd.read_csv(SAT / "handoff_seeds.csv", parse_dates=["seed_time"])
    fig = page(pdf, "Combining them: the U-Net detects the storm, StormNet tracks it", "The U-Net's first detection replaces NOAA's starting position. After that StormNet uses only its own estimates.")
    sids = [SID] + [s for s in ["AL142018", "AL092021", "AL142024"] if s in set(H.storm_id)]
    for k, sid in enumerate(sids[:4]):
        h = H[H.storm_id == sid].sort_values("time"); tr = S[S.storm_id == sid].sort_values("time"); sd = seeds[seeds.storm_id == sid].iloc[0]
        ax = fig.add_axes([0.045 + 0.24 * k, 0.14, 0.215, 0.68])
        ax.plot(tr.lon, tr.lat, "-", color="#1A1F24", lw=1.6, label="NOAA record")
        ax.plot(h.lon, h.lat, "-o", color="#2B6CB0", ms=3, lw=1.4, label="StormNet after hand-off")
        ax.plot(h.lon.iloc[0], h.lat.iloc[0], "*", color="#E8590C", ms=16, label="U-Net first detection", zorder=6)
        ax.set_xlim(min(tr.lon.min(), h.lon.min()) - 3, max(tr.lon.max(), h.lon.max()) + 3); ax.set_ylim(min(tr.lat.min(), h.lat.min()) - 2, max(tr.lat.max(), h.lat.max()) + 2)
        coast(ax, "#6B7780", 0.7); ax.set_title(f"{tr['name'].iloc[0].title()} {tr.time.dt.year.iloc[0]}\nfirst detection {sd.seed_error_km:.0f} km from the record", fontsize=10)
        ax.tick_params(labelsize=8)
        if k == 0: ax.legend(fontsize=8, frameon=False, loc="upper left")
    note(fig, "Over the 38 shared storms, the mean position error is 51 km with this start and 51 km when StormNet starts from NOAA's recorded position.")
    pdf.savefig(fig); plt.close(fig)


def p_forecast(pdf):
    F = pd.read_parquet(SAT / "forecast_predictions.parquet").merge(pd.read_parquet(SAT / "forecast_cases.parquet")[["storm_id", "time", "y_lat", "y_lon", "y_vmax", "noaa_lat", "noaa_lon", "noaa_vmax"]], on=["storm_id", "time"])
    f = F[F.storm_id == SID].sort_values("time")
    fig = page(pdf, "The 12-hour forecast: StormNet's reading plus 12 weather models", "Hurricane Ian. Each point is a forecast of where the storm will be 12 hours after the picture was taken.")
    ax = fig.add_axes([0.04, 0.1, 0.36, 0.74])
    ax.plot(f.y_lon, f.y_lat, "-o", color="#1A1F24", ms=5, lw=2, label="what happened (NOAA record)")
    for key, col, lab in [("pictures_only", "#E8590C", "StormNet alone"), ("weather_models_only", "#8C96A0", "weather models alone"),
                          ("pictures_and_weather_models", "#2B6CB0", "StormNet + weather models")]:
        ax.plot(f[key + "__lon"], f[key + "__lat"], "o", color=col, ms=4.5, alpha=0.9, label=lab)
        if key != "weather_models_only":
            for a in f.itertuples():
                ax.plot([getattr(a, "y_lon"), f.loc[a.Index, key + "__lon"]], [a.y_lat, f.loc[a.Index, key + "__lat"]], color=col, lw=0.6, alpha=0.7)
    ax.plot(f.noaa_lon, f.noaa_lat, "x", color="#2F9E44", ms=6, mew=1.8, label="NOAA official forecast")
    ax.set_xlim(f.y_lon.min() - 5, f.y_lon.max() + 5); ax.set_ylim(f.y_lat.min() - 3, f.y_lat.max() + 3); coast(ax, "#6B7780", 0.8)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left"); ax.set_title("Forecast positions (lines join each forecast to the truth)")
    ax = fig.add_axes([0.46, 0.52, 0.51, 0.32])
    ax.plot(f.time, f.y_vmax, color="#1A1F24", lw=2.2, label="what happened"); ax.plot(f.time, f["pictures_only__vmax"], color="#E8590C", lw=1.3, label="StormNet alone")
    ax.plot(f.time, f["pictures_and_weather_models__vmax"], color="#2B6CB0", lw=1.8, label="StormNet + weather models"); ax.plot(f.time, f.noaa_vmax, color="#2F9E44", lw=1.3, ls="--", label="NOAA official")
    ax.set_title("Forecast peak wind 12 hours ahead, Ian (kt)"); ax.legend(fontsize=8, frameon=False, ncol=2); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="x", labelsize=8)
    sc = pd.read_csv(SAT / "forecast_scores.csv").set_index("forecast")
    order = ["pictures only", "weather models only", "pictures + weather models", "GFS alone", "NOAA official forecast"]
    labs = ["StormNet\nalone", "weather models\nalone", "StormNet +\nweather models", "GFS model\nalone", "NOAA\nofficial"]; cols = ["#E8590C", "#8C96A0", "#2B6CB0", "#B0B8C0", "#2F9E44"]
    for k, (c, lab) in enumerate([("position_km", "Mean position error (km)"), ("wind_kt", "Mean peak wind error (kt)")]):
        ax = fig.add_axes([0.46 + 0.265 * k, 0.1, 0.245, 0.32]); v = [sc.loc[o, c] for o in order]
        ax.bar(range(5), v, color=cols); ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=6.3); ax.set_title(lab + ", all 153 storms", fontsize=10)
        for i, x in enumerate(v): ax.text(i, x, f"{x:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    pdf.savefig(fig); plt.close(fig)


def p_training(pdf):
    fig = page(pdf, "How the two networks learned", "Loss is the quantity training reduces. Each line is one part of the loss, per pass through the training data.")
    a = pd.read_csv(SAT / "train_log.csv"); ax = fig.add_axes([0.06, 0.13, 0.4, 0.68])
    for c, lab in [("offset", "center offset"), ("wind", "peak wind"), ("pressure", "pressure (weight 0.5)"), ("radii", "wind radii (weight 0.5)")]:
        ax.plot(a.epoch, a[c], lw=2, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("pass through the training data"); ax.set_ylabel("loss (log scale)"); ax.set_title("StormNet: four parts of the loss"); ax.legend(frameon=False)
    b = pd.read_csv(BND / "train_log_v4.csv"); b = b[b.fold == 0]; ax = fig.add_axes([0.56, 0.13, 0.4, 0.68])
    for c, lab in [("focal", "focal loss x 10 (every pixel)"), ("dice", "Dice loss (overlap)"), ("centre", "center map x 5")]:
        ax.plot(b.epoch, b[c], lw=2, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("pass through the training data"); ax.set_title("U-Net boundary tracker: three parts of the loss"); ax.legend(frameon=False)
    for x in fig.axes: x.spines[["top", "right"]].set_visible(False)
    pdf.savefig(fig); plt.close(fig)


with PdfPages(OUT) as pdf:
    for fn in [p_pipeline, p_sn_input, p_sn_output, p_sn_gallery, p_sn_track, p_sn_all, p_un_input, p_un_raw, p_un_overlay, p_un_time, p_handoff, p_forecast, p_training]:
        try:
            fn(pdf); print("ok", fn.__name__)
        except Exception:
            print("FAILED", fn.__name__); traceback.print_exc(); plt.close("all")
print("wrote", OUT)
