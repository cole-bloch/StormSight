"""Figures for the poster (36 x 24 in). Every figure is drawn at the size it is placed, so font sizes are real.

    .venv/bin/python poster/make_figures.py [name ...]   -> poster/figures/*.png (300 dpi)
Numbers are read from the result tables in homemade/results/ and data/; nothing is typed in.
Mark's coverage numbers come from m2/out/metrics.csv on branch model-fixes (copied to poster/data/m2_metrics.csv).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
RES = ROOT / "homemade/results"

INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a9a8a2"
LAND, LAND_EDGE, SEA = "#efeee9", "#c9c8c0", "#ffffff"
HEAT = LinearSegmentedColormap.from_list("heat", ["#fdf3ee", "#f9cdb9", "#f09e7c", "#e06a3c", "#b8431c", "#7a2608"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "Times New Roman",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 15, "legend.fontsize": 14, "legend.frameon": False, "lines.linewidth": 3, "lines.markersize": 10,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
V = "pictures_global_unet"
OURS, NOAA, WEATHER = "+ county U-Net land measures (final)", "NOAA's hurricane forecast (recommended model)", "weather only (no storm information)"
IAN = "AL092022"
FIGS = {}


def fig(fn):
    FIGS[fn.__name__] = fn
    return fn


def save(f, name):
    f.savefig(OUT / f"{name}.png")
    plt.close(f)
    print("wrote", name)


def land(ax, extent, states=True):
    """Grey land with state outlines, in plain longitude / latitude."""
    import geopandas as gpd
    c = gpd.read_file(f"zip://{ROOT / 'data/raw/census/cb_2021_us_county_500k.zip'}")
    c = c[~c.STATEFP.isin(["02", "15", "60", "66", "69", "72", "78"])].to_crs(4326)
    st = c.dissolve("STATEFP")
    st.plot(ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.8, zorder=0)
    clean(ax, extent)
    return c


def clean(ax, extent):
    """Call again after the last thing is drawn: geopandas resets limits and labels."""
    ax.set_xlim(extent[0], extent[1]), ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(1 / np.cos(np.radians((extent[2] + extent[3]) / 2)))
    ax.grid(False), ax.set_xticks([]), ax.set_yticks([]), ax.set_xlabel(""), ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)


def hurdat_tracks():
    sys.path.insert(0, str(ROOT / "satellite"))
    from common import hurdat
    return hurdat()


@fig
def tracks():
    """The 46 storms: where they went, coloured by peak wind along the track."""
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "name", "year", "landfall_vmax_kt"]).drop_duplicates("storm_id")
    h = hurdat_tracks()
    h = h[h.storm_id.isin(mt.storm_id)]
    f, ax = plt.subplots(figsize=(7.2, 4.75))
    land(ax, (-100, -64, 17, 46))
    for sid, g in h.groupby("storm_id"):
        g = g.sort_values("time")
        major = mt.set_index("storm_id").landfall_vmax_kt[sid] >= 96
        ax.plot(g.lon, g.lat, color=ORANGE if major else BLUE, lw=2.2 if major else 1.4, alpha=0.85 if major else 0.55, zorder=3 if major else 2)
    ax.plot([], [], color=ORANGE, lw=3, label="Major hurricane at landfall (111 mph or more)")
    ax.plot([], [], color=BLUE, lw=2, label="Weaker hurricane or tropical storm")
    ax.legend(loc="lower right", fontsize=13, facecolor="white", frameon=True, framealpha=0.9, edgecolor="none")
    clean(ax, (-100, -64, 17, 46))
    save(f, "tracks")


def _ian_frame():
    p = pd.read_parquet(RES / f"pred2_{V}.parquet")
    return p[p.storm_id == IAN].copy()


@fig
def ian_maps():
    """Hurricane Ian: what happened, our forecast, the NOAA-fed forecast."""
    p = _ian_frame()
    f, axes = plt.subplots(1, 3, figsize=(7.85, 3.75), gridspec_kw={"wspace": 0.02})
    h = hurdat_tracks()
    h = h[h.storm_id == IAN].sort_values("time")
    pts = pd.read_pickle(ROOT / f"homemade/data/points_{V}.pkl")[IAN]
    for ax, (col, title) in zip(axes, (("y", "What really happened"), (OURS, "StormSight forecast"), (NOAA, "NOAA-fed forecast"))):
        E = (-88.5, -75, 24.3, 37.2)
        c = land(ax, E)
        g = c.merge(p[["fips", col]], left_on="GEOID", right_on="fips")
        g.plot(ax=ax, column=col, cmap=HEAT, vmin=0, vmax=0.8, edgecolor="white", linewidth=0.15, zorder=1)
        if col == OURS:
            ax.plot(pts["lon"], pts["lat"], color=BLUE, lw=2.2, zorder=4, label="StormSight path")
        elif col == "y":
            ax.plot(h.lon, h.lat, color=INK, lw=1.8, zorder=4, label="Real path")
        if col in ("y", OURS):
            ax.legend(loc="lower left", fontsize=11.5, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", handlelength=1.2, borderpad=0.2)
        clean(ax, E)
        ax.set_title(title, fontsize=13.5, loc="center", pad=5)
    cb = f.colorbar(plt.cm.ScalarMappable(cmap=HEAT, norm=plt.Normalize(0, 80)), ax=axes, orientation="horizontal", fraction=0.05, pad=0.03, aspect=45)
    cb.set_label("Share of customers without power at the worst moment (%)", fontsize=13)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=12)
    save(f, "ian_maps")


@fig
def paths_ian():
    """Our forecast path for Ian, 200 simulated paths around it, and the real path."""
    sys.path.insert(0, str(ROOT / "homemade"))
    import build as B
    p = pd.read_parquet(ROOT / "homemade/data/paths_v2.parquet")
    p = p[p.variant == V]
    c = pd.read_parquet(ROOT / "homemade/data/cases_v2.parquet", columns=["storm_id", "time", "s_lat", "s_lon", "s_vmax", "now_lat", "now_lon", "now_vmax"])
    d_sid, D = B.donors(p, c)
    t0 = pd.read_parquet(ROOT / f"homemade/data/own_{V}.parquet", columns=["storm_id", "own_t0"]).set_index("storm_id").own_t0[IAN].iloc[0]
    q = p[(p.storm_id == IAN) & (p.time == t0)].set_index("lead").reindex(B.LEADS).dropna(subset=["lat"])
    s = q.iloc[0]
    print("Ian t0", t0, "now", round(s.s_lat, 1), round(s.s_lon, 1), "leads", list(q.index), "end", round(q.lat.iloc[-1], 1), round(q.lon.iloc[-1], 1))
    hn, he = B.heading(s.s_lat, s.s_lon, q.lat.get(24, q.lat.iloc[-1]), q.lon.get(24, q.lon.iloc[-1]))
    lead_ix = [0] + [1 + B.LEADS.index(L) for L in q.index]
    pool = np.flatnonzero(d_sid != IAN)
    rng = np.random.default_rng(0)
    f, ax = plt.subplots(figsize=(4.4, 4.75))
    land(ax, (-90.5, -73.5, 20.3, 36.8))
    for _ in range(200):
        e = D[rng.choice(pool)][lead_ix]
        dn, de = e[:, 0] * hn - e[:, 1] * he, e[:, 0] * he + e[:, 1] * hn
        la = np.r_[s.s_lat, q.lat] + dn / B.KM
        lo = np.r_[s.s_lon, q.lon] + de / (B.KM * np.cos(np.radians(np.r_[s.s_lat, q.lat])))
        ax.plot(lo, la, color=BLUE, lw=0.6, alpha=0.2, zorder=2)
    h = hurdat_tracks()
    h = h[(h.storm_id == IAN) & (h.time >= t0 - pd.Timedelta(hours=36)) & (h.time <= t0 + pd.Timedelta(hours=78))].sort_values("time")
    ax.plot(h.lon, h.lat, color=INK, lw=2.4, zorder=4, label="Ian's real path")
    ax.plot(np.r_[s.s_lon, q.lon], np.r_[s.s_lat, q.lat], color=BLUE, lw=3.2, zorder=5, label="StormSight forecast path")
    ax.plot([], [], color=BLUE, lw=1.5, alpha=0.5, label="200 simulated paths")
    ax.scatter([s.s_lon], [s.s_lat], s=110, color="white", edgecolor=BLUE, linewidth=2.6, zorder=6)
    ax.annotate("Storm now", (s.s_lon, s.s_lat), xytext=(-90.2, 24.6), fontsize=12, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1.0), va="center")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=11.5, handlelength=1.3, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    clean(ax, (-90.5, -73.5, 20.3, 36.8))
    save(f, "paths_ian")


def _rows(name=f"outage2_{V}.csv"):
    return pd.read_csv(RES / name).set_index("model")


@fig
def headline():
    """Scores with 95% storm-bootstrap intervals (poster/checks.py), and the paired gap StormSight minus NOAA-fed."""
    c = pd.read_csv(HERE / "data/ci.csv")
    c = c[c.lead == 12].set_index("model")
    names = [("Weather +\ncounty data", "weather", AQUA), ("StormSight", "stormsight", BLUE), ("NOAA-fed", "noaa", ORANGE)]
    f, axes = plt.subplots(1, 3, figsize=(7.85, 3.9), gridspec_kw={"wspace": 0.5, "width_ratios": [1, 1, 0.95]})
    for ax, (col, title) in zip(axes, (("removed", "Error removed"), ("hit", "Hit rate"))):
        v = np.array([c.loc[k, col] for _, k, _ in names])
        lo, hi = np.array([c.loc[k, col + "_lo"] for _, k, _ in names]), np.array([c.loc[k, col + "_hi"] for _, k, _ in names])
        ax.bar(range(3), v, color=[k for *_, k in names], width=0.7)
        ax.errorbar(range(3), v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, elinewidth=2.2, capsize=7, capthick=2.2, zorder=3)
        for i, x in enumerate(v):
            ax.text(i, hi[i] + 0.6, f"{x:.1f}%", ha="center", va="bottom", fontsize=12.5, fontweight="bold")
        ax.set_ylim(40, 84)
        ax.set_xticks([])
        ax.set_title(title, fontsize=16)
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="y", labelsize=12.5)
    ax, g = axes[2], c.loc["stormsight-noaa"]
    for y, col, lab in ((1, "removed", "Error\nremoved"), (0, "hit", "Hit\nrate")):
        ax.plot([g[col + "_lo"], g[col + "_hi"]], [y, y], color=BLUE, lw=3.5, solid_capstyle="butt")
        ax.plot([g[col + "_lo"], g[col + "_hi"]], [y, y], "|", color=BLUE, ms=16, mew=3.5)
        ax.plot(g[col], y, "o", color=BLUE, ms=13, mec="white", mew=2)
        ax.text(g[col + "_hi"] + 0.7, y, f"+{g[col]:.1f}", ha="left", va="center", fontsize=14.5, fontweight="bold")
    ax.axvline(0, color=ORANGE, lw=2.2, ls=(0, (4, 3)))
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(-3.2, 13.5)
    ax.set_yticks([1, 0], ["Error\nremoved", "Hit\nrate"], fontsize=12.5)
    ax.set_xticks([0, 4, 8], ["0", "+4", "+8"], fontsize=12.5)
    ax.set_xlabel("percentage points", fontsize=12.5)
    ax.set_title("Gap to NOAA-fed", fontsize=16)
    ax.xaxis.set_label_coords(0.5, -0.085)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color=k, label=n.replace("\n", " ")) for n, _, k in names], loc="lower left", bbox_to_anchor=(0.08, -0.03), ncol=3,
             fontsize=12.5, columnspacing=1.0, handlelength=1.1)
    save(f, "headline")


def _box(ax, x, y, w, h, title, body, fc, ec, tsize=12.5, bsize=10.8):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h - 0.09, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.34, body, ha="center", va="top", fontsize=bsize, color="#2b2b2b", linespacing=1.22)


@fig
def diagram():
    """Box diagram of the whole chain, in the style of the visual guide's process chart, for the final pipeline."""
    from matplotlib.patches import FancyArrowPatch
    Wd, Ht = 9.4, 3.72
    f, ax = plt.subplots(figsize=(Wd, Ht))
    ax.set_xlim(-0.04, Wd - 0.04), ax.set_ylim(-0.04, Ht - 0.04), ax.axis("off")
    f.subplots_adjust(0, 0, 1, 1)
    DATA, DL, ML, OUTC = ("#f1f0ec", "#a9a8a2"), ("#d6e6f8", "#1f5f8b"), ("#fde3d6", "#c8542a"), ("#d8f0e3", "#1a8a5f")
    y1, h1, y2, h2, y3, h3 = 2.9, 0.74, 1.3, 1.38, 0.0, 1.1
    # row 1: public data
    _box(ax, 0.0, y1, 3.56, h1, "Satellite pictures of the storm", "infrared and water vapor, every 3 hours", *DATA)
    _box(ax, 3.74, y1, 1.86, h1, "7 weather models", "everyday global forecasts\n(GFS, ECMWF, UK, ...)", *DATA)
    _box(ax, 5.78, y1, 1.86, h1, "Weather + county data", "gusts, soil, grid, trees,\ncustomers, past outages", *DATA)
    _box(ax, 7.82, y1, 1.5, h1, "Land photos", "Sentinel-2, taken\nbefore the storms", *DATA)
    # row 2: deep learning
    _box(ax, 0.0, y2, 1.72, h2, "1  Satellite network", "CNN\nIN: 2 pictures, 1,500 km\nOUT: center, peak wind,\npressure, wind reach\nLoss: Huber", *DL)
    _box(ax, 1.84, y2, 1.72, h2, "2  Boundary tracker", "U-Net\nIN: 6 pictures (3 times)\nOUT: maps of the cloud\nshield and wind zones\nLoss: focal + Dice", *DL)
    _box(ax, 7.82, y2, 1.5, h2, "5  County U-Net", "U-Net\nIN: 12-band photo\nOUT: land type and\ntree height per pixel\nLoss: cross-entropy\n+ Huber", *DL, bsize=10)
    # row 3: boosted trees and the output
    _box(ax, 0.0, y3, 5.6, h3, "3  Storm forecast", "Gradient-boosted trees correct the weather models' average, 6 to 72 hours ahead\nOUT: the storm's path, peak wind and wind reach, then 200 simulated paths\nand each county's chance of 39, 58 and 74 mph winds\nLoss: squared error", *ML)
    _box(ax, 5.78, y3, 2.2, h3, "4  Outage model", "Average of 4 XGBoost models\nOUT: share of customers\nwithout power, per county\nLoss: squared error (logit)", *ML)
    _box(ax, 8.2, y3 + 0.12, 1.12, h3 - 0.24, "Outage\nforecast", "\none number\nper county", *OUTC, tsize=12.5)
    arr = lambda a, b: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=17, lw=2, color="#444444", shrinkA=0, shrinkB=0))  # noqa: E731
    for a, b in (((0.86, y1), (0.86, y2 + h2)), ((2.7, y1), (2.7, y2 + h2)), ((0.86, y2), (0.86, y3 + h3)), ((2.7, y2), (2.7, y3 + h3)),
                 ((5.36, y1), (5.36, y3 + h3)), ((6.5, y1), (6.5, y3 + h3)), ((8.57, y1), (8.57, y2 + h2)),
                 ((5.6, y3 + h3 / 2), (5.78, y3 + h3 / 2)), ((7.98, y3 + h3 / 2), (8.2, y3 + h3 / 2))):
        arr(a, b)
    # the county U-Net feeds the outage model: down from box 5, then left into box 4's top
    ax.plot([8.05, 8.05], [y2, y2 - 0.17], color="#444444", lw=2, solid_capstyle="butt")
    ax.plot([8.05, 7.5], [y2 - 0.17, y2 - 0.17], color="#444444", lw=2, solid_capstyle="butt")
    arr((7.5, y2 - 0.17), (7.5, y3 + h3))
    for x, (fc, ec), lab in ((3.78, DL, "deep learning"), (3.78, ML, "boosted trees"), (3.78, DATA, "public data")):
        pass
    for i, ((fc, ec), lab) in enumerate(((DL, "Deep learning"), (ML, "Boosted trees"), (DATA, "Public data"))):
        yy = y2 + h2 - 0.3 - i * 0.3
        ax.add_patch(plt.Rectangle((3.8, yy - 0.09), 0.26, 0.18, fc=fc, ec=ec, lw=1.4))
        ax.text(4.14, yy, lab, va="center", fontsize=10.8, color=INK2)
    f.savefig(OUT / "diagram.png", bbox_inches=None, pad_inches=0)
    plt.close(f)
    print("wrote diagram")


@fig
def overfit():
    """Error removed on the training storms and under three ways of holding storms out (poster/overfit.py, homemade/results)."""
    o = pd.read_csv(HERE / "data/overfit.csv").set_index(["model", "test"]).removed
    r = pd.read_csv(RES / f"realtime_{V}.csv").set_index("model").removed_w
    h = _rows().removed_w
    rows = [("Storms the model trained on", o["StormSight", "in-sample"], o["NOAA-fed", "in-sample"]),
            ("Leave-one-storm-out\n(the scores reported)", h[OURS], h[NOAA]),
            ("Leave-one-season-out", o["StormSight", "leave-one-year-out"], o["NOAA-fed", "leave-one-year-out"]),
            ("Later storms of the same\nseason also left out", r["ours + county U-Net land measures (final)"], r["NOAA's hurricane forecast"])]
    f, ax = plt.subplots(figsize=(6.3, 3.3))
    y = np.arange(len(rows))[::-1] * 1.0
    for k, (c, lab, dy) in enumerate(((BLUE, "StormSight", 0.19), (ORANGE, "NOAA-fed", -0.19))):
        v = [q[1 + k] for q in rows]
        ax.barh(y + dy, v, height=0.36, color=[c] + [c] * 3, alpha=1, label=lab)
        ax.barh(y[0] + dy, v[0], height=0.36, color="white", alpha=0.45)
        for yy, x in zip(y, v):
            ax.text(x - 0.15, yy + dy, f"{x:.1f}%", va="center", ha="right", fontsize=11.5, fontweight="bold", color="white")
    ax.set_yticks(y, [q[0] for q in rows], fontsize=12)
    ax.set_xlim(60, 77.5)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.tick_params(axis="x", labelsize=12)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Error removed (higher is better)", fontsize=13)
    ax.legend(loc="lower right", fontsize=12, handlelength=1.1, bbox_to_anchor=(1.02, 0.0))
    save(f, "overfit")


@fig
def formulas():
    """Definitions of the prediction target and the two scores, typeset by LaTeX."""
    F = {
        "target": r"y_{s,c} \;=\; \max_{t \,\in\, W_s} \; \frac{\text{customers without power}_{c,t}}{\text{customers}_{c}}",
        "metric1": r"\text{Error removed} \;=\; 1 - \frac{\sum_i w_i\,|\hat{y}_i - y_i|}{\sum_i w_i\,|\bar{y}_{-s} - y_i|}",
        "metric2": r"\text{Hit rate} \;=\; \frac{\sum_{i \in S} w_i\,\mathbf{1}\{y_i > 0.2\}}{\sum_{i \in S} w_i}",
        "chance": r"\hat{P}_c(v) \;=\; \frac{1}{200}\sum_{j=1}^{200} \mathbf{1}\{\text{county } c \text{ is inside the } v\text{ mph wind zone of path } j\}",
    }
    rc = {"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{newtxtext,newtxmath}"}
    with plt.rc_context(rc):
        for name, tex in F.items():
            f = plt.figure(figsize=(1, 1))
            f.text(0, 0, r"$\displaystyle " + tex + "$", fontsize=15.5 if name != "chance" else 14.5, color=INK)
            f.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
            plt.close(f)
    print("wrote formulas")


@fig
def timeline():
    """When the forecast is made, what it may see, and what it predicts."""
    f, ax = plt.subplots(figsize=(7.1, 1.5))
    f.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 10), ax.set_ylim(0, 2.1), ax.axis("off")
    ax.axvspan(0, 3.6, ymin=0.33, ymax=0.62, color="#d6e6f8", lw=0)
    ax.axvspan(3.6, 10, ymin=0.33, ymax=0.62, color="#f1f0ec", lw=0)
    ax.annotate("", xy=(10, 1.0), xytext=(0, 1.0), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=INK2, mutation_scale=18))
    for x, c in ((3.6, BLUE), (5.2, INK), (7.9, ORANGE)):
        ax.plot(x, 1.0, "o", ms=13, color=c, mec="white", mew=2, zorder=3)
    ax.text(1.8, 1.0, "what the models may see", ha="center", va="center", fontsize=11.5, color="#1f5f8b", style="italic", bbox=dict(fc="#d6e6f8", ec="none", pad=1.5))
    ax.text(8.95, 1.0, "used only to\ntrain and grade", ha="center", va="center", fontsize=10, color=INK2, style="italic", linespacing=0.95, bbox=dict(fc="#f1f0ec", ec="none", pad=1))
    ax.text(1.8, 1.42, "Satellite pictures and\nweather forecasts so far", ha="center", va="bottom", fontsize=11.5, linespacing=1.05)
    ax.text(3.6, 0.58, "Forecast made:\nthe information cutoff\n(about 15 h before landfall)", ha="center", va="top", fontsize=11.5, color=BLUE, fontweight="bold", linespacing=1.05)
    ax.text(5.2, 1.42, "Landfall", ha="center", va="bottom", fontsize=11.5, fontweight="bold")
    ax.text(7.9, 1.42, "Peak outage: the target", ha="center", va="bottom", fontsize=11.5, color="#c8542a", fontweight="bold")
    ax.text(7.2, 0.58, "window: 1 day before\nto 7 days after landfall", ha="center", va="top", fontsize=11, color=INK2, linespacing=1.05)
    ax.plot([4.55, 9.6], [0.68, 0.68], color=INK2, lw=1.3)
    for x in (4.55, 9.6):
        ax.plot([x, x], [0.62, 0.74], color=INK2, lw=1.3)
    f.savefig(OUT / "timeline.png", bbox_inches=None, pad_inches=0)
    plt.close(f)
    print("wrote timeline")


@fig
def models_table():
    """What each of the three compared models is given."""
    rows = [("County, grid and outage-history data", 1, 1, 1), ("Everyday weather forecasts (gusts, rain, soil)", 1, 1, 1),
            ("StormSight storm forecast (steps 1 to 3)", 0, 1, 0), ("County U-Net land maps (step 5)", 0, 1, 0),
            ("NOAA's official hurricane forecast", 0, 0, 1), ("Outage model (step 4)", "same", "same", "same")]
    cols = [("Weather\nonly", AQUA), ("StormSight", BLUE), ("NOAA-fed", ORANGE)]
    f, ax = plt.subplots(figsize=(7.1, 2.25))
    f.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 7.1), ax.set_ylim(0, 2.25), ax.axis("off")
    x0, cw, rh, top = 4.1, 1.0, 0.27, 1.68
    for j, (n, c) in enumerate(cols):
        ax.add_patch(plt.Rectangle((x0 + j * cw + 0.03, top), cw - 0.06, 0.52, fc=c, ec="none"))
        ax.text(x0 + (j + 0.5) * cw, top + 0.26, n, ha="center", va="center", color="white", fontsize=12, fontweight="bold", linespacing=0.95)
    ax.text(0.05, top + 0.26, "Given to the model", va="center", fontsize=12, fontweight="bold")
    for i, (lab, *v) in enumerate(rows):
        y = top - (i + 1) * rh
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y), 7.1, rh, fc="#f1f0ec", ec="none"))
        ax.text(0.05, y + rh / 2, lab, va="center", fontsize=11.5)
        for j, q in enumerate(v):
            t = q if isinstance(q, str) else ("yes" if q else "–")
            ax.text(x0 + (j + 0.5) * cw, y + rh / 2, t, ha="center", va="center", fontsize=11.5,
                    fontweight="bold" if q == 1 else "normal", color=INK if q else AXIS)
    f.savefig(OUT / "models_table.png", bbox_inches=None, pad_inches=0)
    plt.close(f)
    print("wrote models_table")


@fig
def losses():
    """One formula image per model, typeset by LaTeX in Times (newtx)."""
    F = {
        "loss1": r"\mathcal{L}_1 \;=\; H(\hat{c}-c) \;+\; H(\hat{v}-v) \;+\; \tfrac{1}{2}\,H(\hat{p}-p) \;+\; \tfrac{1}{2}\,H(\hat{r}-r)",
        "loss1b": r"H(e) \;=\; \begin{cases} \tfrac{1}{2}\,e^{2}/\delta, & |e| \le \delta \\[2pt] |e| - \tfrac{1}{2}\,\delta, & |e| > \delta \end{cases}",
        "loss2": r"\mathcal{L}_2 \;=\; 10\,\mathcal{L}_{\mathrm{focal}} \;+\; \mathcal{L}_{\mathrm{Dice}} \;+\; 5\,\mathcal{L}_{\mathrm{center}}",
        "loss2b": r"\mathcal{L}_{\mathrm{focal}} \;=\; -\,\alpha\,(1-p_t)^{2}\,\log p_t \qquad\quad \mathcal{L}_{\mathrm{Dice}} \;=\; 1-\frac{2\sum_i p_i\,y_i}{\sum_i p_i+\sum_i y_i}",
        "loss3": r"\mathcal{L}_3 \;=\; \sum_{i}\,\bigl(\,y_i - g_i - f(x_i)\,\bigr)^{2}",
        "loss4": r"\mathcal{L}_4 \;=\; \sum_{i}\, w_i \left(\,\log\frac{y_i}{1-y_i} \;-\; f(x_i)\right)^{\!2}",
        "loss5": r"\mathcal{L}_5 \;=\; -\sum_{k}\, y_k \log \hat{p}_k \;+\; H(\hat{h}-h)",
    }
    rc = {"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{newtxtext,newtxmath}"}
    with plt.rc_context(rc):
        for name, tex in F.items():
            f = plt.figure(figsize=(1, 1))
            f.text(0, 0, r"$\displaystyle " + tex + "$", fontsize=16.5 if name not in ("loss1b",) else 15, color=INK)
            f.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.03)
            plt.close(f)
    print("wrote losses")


@fig
def leads():
    fs = {12: f"outage2_{V}.csv", **{L: f"outage2_{V}_L{L}.csv" for L in (6, 24, 36, 48)}}
    d = pd.concat([pd.read_csv(RES / f).assign(lead=L) for L, f in fs.items()])
    L = sorted(d.lead.unique())
    f, axes = plt.subplots(1, 2, figsize=(7.85, 4.0), gridspec_kw={"wspace": 0.25})
    for ax, (col, title) in zip(axes, (("removed_w", "Error removed"), ("hit_w", "Hit rate"))):
        for key, name, c, mk in ((NOAA, "Fed NOAA's hurricane forecast", ORANGE, "s"), (OURS, "StormSight", BLUE, "o"), (WEATHER, "Weather and county data only", AQUA, "^")):
            g = d[d.model == key].set_index("lead").reindex(L)
            ax.plot(L, g[col], color=c, marker=mk, label=name)
        ax.set_title(title)
        ax.set_xticks(L)
        ax.invert_xaxis()
        ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
        ax.tick_params(labelsize=13)
    f.supxlabel("Hours before landfall that the forecast is made", fontsize=15, y=-0.04)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.05, 1.12), ncol=3, columnspacing=1.0, handlelength=1.4, fontsize=12.5)
    save(f, "leads")


def _hbars(rows, name, xlim, ref=None, size=(8.2, 4.2)):
    f, ax = plt.subplots(figsize=size)
    y = np.arange(len(rows))[::-1]
    b = ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.66)
    for r, yy in zip(rows, y):
        ax.text(r[1] - 0.15, yy, f"{r[1]:.1f}%", va="center", ha="right", fontsize=15, fontweight="bold", color="white" if r[2] not in ("#9ec5f4",) else INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=14)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Error removed (higher is better)")
    if ref:
        ax.axvline(ref[0], color=ORANGE, lw=2, ls=(0, (4, 3)), zorder=0.5)
        ax.text(ref[0] + 0.15, len(rows) - 1, ref[1], color=ORANGE, fontsize=13, ha="left", va="center")
    save(f, name)


@fig
def checks():
    k = pd.read_csv(RES / f"leakcheck2_{V}.csv").set_index("model").removed_w
    _hbars([("Give each storm a different\nstorm's path", k["check 1: another storm's path"], GREY),
            ("Scramble which county gets\nwhich part of the path", k["check 2: our path shuffled among the storm's counties"], GREY),
            ("No storm information at all", k["weather only"], AQUA),
            ("StormSight, one forecast path", k["our path, single forecast"], "#6da7ec"),
            ("StormSight, full chain\n(200 paths + land maps)", _rows().removed_w[OURS], BLUE),
            ("The storm's real path\n(known only afterwards)", k["check 3: the true track (not a forecast)"], INK2)], "checks", (58, 71.5), size=(7.85, 3.9))


@fig
def ingredients():
    o = _rows()
    g = lambda f, row: pd.read_csv(RES / f).set_index("model").removed_w[row]  # noqa: E731
    W = "+ our own wind chances"
    _hbars([("Weather and county data only", o.removed_w[WEATHER], AQUA),
            ("+ storm forecast from satellite\npictures alone", g("outage2_pictures.csv", W), "#9ec5f4"),
            ("+ one everyday weather model", g("outage2_pictures_gfs_unet.csv", W), "#6da7ec"),
            ("+ seven everyday weather models", o.removed_w[W], "#3987e5"),
            ("+ county U-Net (full pipeline)", o.removed_w[OURS], "#184f95")], "ingredients", (60, 71.5),
           ref=(o.removed_w[NOAA], "fed NOAA's\nhurricane\nforecast"), size=(9.2, 3.5))


@fig
def track_error():
    p = pd.read_parquet(ROOT / "homemade/data/paths_v2.parquet")
    p = p[p.variant.isin(["pictures", V])].dropna(subset=["lat", "y_lat"])
    km = 111.19
    p["err"] = np.hypot((p.lat - p.y_lat) * km, (p.lon - p.y_lon) * km * np.cos(np.radians(p.y_lat)))
    m = p.groupby(["variant", "lead"]).err.mean().unstack(0)
    f, ax = plt.subplots(figsize=(4.75, 3.0))
    ax.plot(m.index, m["pictures"], color=AQUA, marker="^", ms=7, lw=2.4, label="Satellite pictures alone")
    ax.plot(m.index, m[V], color=BLUE, marker="o", ms=7, lw=2.4, label="Pictures + weather models")
    ax.set_xticks([6, 12, 24, 36, 48, 60, 72])
    ax.set_xlabel("Hours ahead", fontsize=12.5)
    ax.set_ylabel("Average miss in\nstorm position (km)", fontsize=12.5)
    ax.set_ylim(0, None)
    ax.tick_params(labelsize=12)
    ax.legend(loc="upper left", fontsize=11.5, handlelength=1.4)
    ax.annotate(f"{m[V][72]:.0f} km", (72, m[V][72]), xytext=(-2, 9), textcoords="offset points", ha="center", color=BLUE, fontsize=12.5, fontweight="bold")
    ax.annotate(f"{m['pictures'][72]:.0f} km", (72, m["pictures"][72]), xytext=(-16, -12), textcoords="offset points", ha="right", va="top", color=AQUA, fontsize=12.5, fontweight="bold")
    save(f, "track_error")
    print(m.round(0).to_string())


@fig
def mark_coverage():
    m = pd.read_csv(HERE / "data/m2_metrics.csv")
    L = [72, 48, 24, 12]
    f, ax = plt.subplots(figsize=(4.9, 3.0))
    w = 0.36
    for i, (mod, name, c) in enumerate((("sim", "Storm-scenario simulation", BLUE), ("qxgb", "Standard method", ORANGE))):
        v = m[m.model == mod].set_index("lead").cov80.reindex(L) * 100
        b = ax.bar(np.arange(4) + (i - 0.5) * (w + 0.03), v, width=w, color=c, label=name)
        for r, x in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, x - 0.6, f"{x:.0f}%", ha="center", va="top", fontsize=11.5, fontweight="bold", color="white")
    ax.axhline(80, color=INK2, lw=2, ls=(0, (4, 3)))
    ax.text(-0.52, 80.6, "goal: 80%", color=INK2, fontsize=11.5, ha="left", va="bottom")
    ax.set_xticks(range(4), [f"{x} h" for x in L])
    ax.set_xlabel("Hours before landfall", fontsize=12.5)
    ax.tick_params(labelsize=12)
    ax.set_ylim(55, 90)
    ax.yaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    ax.set_ylabel("Real outcome inside\nthe forecast range", fontsize=12.5)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(-0.22, 1.2), fontsize=11.5, handlelength=1.2, columnspacing=1.0)
    save(f, "mark_coverage")


@fig
def sat_inputs():
    """What the satellite network sees: the infrared and water-vapour pictures of Hurricane Ian."""
    z = np.load(ROOT / "data/satellite/crops/AL092022_2022092812.npz")
    f, axes = plt.subplots(1, 2, figsize=(8.2, 4.2), gridspec_kw={"wspace": 0.03})
    for ax, k, t, cm in zip(axes, ("ir", "wv"), ("Infrared: cloud-top temperature", "Water vapour"), ("gray_r", "bone_r")):
        ax.imshow(z[k], cmap=cm)
        ax.set_title(t, fontsize=15, loc="center", pad=6)
        ax.axis("off")
    save(f, "sat_inputs")


@fig
def calibration():
    """Forecast against reality, counties grouped by forecast size."""
    p = pd.read_parquet(RES / f"pred2_{V}.parquet")
    bins = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.01]
    f, ax = plt.subplots(figsize=(8.2, 4.4))
    for col, name, c, mk in ((NOAA, "Fed NOAA's hurricane forecast", ORANGE, "s"), (OURS, "StormSight", BLUE, "o")):
        g = p.groupby(pd.cut(p[col], bins), observed=True).agg(x=(col, "mean"), y=("y", "mean"))
        ax.plot(g.x * 100, g.y * 100, color=c, marker=mk, label=name)
    ax.plot([0, 75], [0, 75], color=INK2, lw=1.5, ls=(0, (4, 3)))
    ax.text(60, 57.5, "perfect forecast", color=INK2, fontsize=13, rotation=27, ha="center")
    ax.set_xlabel("Forecast share of customers without power (%)")
    ax.set_ylabel("What really happened (%)")
    ax.set_xlim(0, 75), ax.set_ylim(0, 75)
    ax.legend(loc="upper left")
    save(f, "calibration")


@fig
def model_pictures():
    """Square pictures for the three deep-learning models, and crops of Mark's figures."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    z = np.load(ROOT / "data/satellite/crops/AL092022_2022092812.npz")
    f, ax = plt.subplots(figsize=(2.95, 2.95))
    ax.imshow(z["ir"], cmap="gray_r")
    ax.axis("off")
    f.subplots_adjust(0, 0, 1, 1)
    f.savefig(OUT / "sat_ir.png", bbox_inches=None, pad_inches=0)
    plt.close(f)
    b = Image.open(ROOT / "boundary/report/fig/ian.png").convert("RGB")
    b.crop((180, 0, 1260, 1080)).save(OUT / "boundary_ian.png")
    u = Image.open(ROOT / "figures/cnn/11_unet_examples.png").convert("RGB")
    xs, ys, n, g = (286, 1037), (266, 1814), 313, 14            # columns: satellite picture, U-Net land cover; rows: counties 12015, 55059
    t = Image.new("RGB", (2 * n + g, 2 * n + g), "white")
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            t.paste(u.crop((x, y, x + n, y + n)), (j * (n + g), i * (n + g)))
    t = t.resize((1280, 1280), Image.LANCZOS)
    t.save(OUT / "unet_examples.png")
    M = ROOT / "figures/MARK_FIGURES/1_NEW_poster_figures"
    m = Image.open(M / "01_mark_M2/m2_track_scenarios_ian.png").convert("RGB")
    m.crop((0, int(0.065 * m.height), m.width, m.height)).save(OUT / "mark_scenarios.png")
    s = Image.open(M / "03_GTA6_Leonida/leonida_storm_league.png").convert("RGB")
    s.crop((0, int(0.075 * s.height), s.width, s.height)).save(OUT / "gta_league.png")
    k = Image.open(M / "03_GTA6_Leonida/raw_game_data/leonida_community_2400_poster.jpg").convert("RGB")
    k.crop((0, 0, k.width, int(0.965 * k.height))).resize((900, int(900 * 0.965 * k.height / k.width)), Image.LANCZOS).save(OUT / "gta_map.jpg", quality=90)
    print("wrote model pictures")


@fig
def background():
    """Soft vertical blue gradient behind the poster cards."""
    from PIL import Image
    t = np.linspace(0, 1, 1200)[:, None, None]
    g = (np.array([232, 240, 248]) * (1 - t) + np.array([168, 196, 222]) * t).astype(np.uint8)
    Image.fromarray(np.repeat(g, 1800, axis=1)).save(OUT / "bg.png")


def sizes():
    import json
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    out = {q.name: Image.open(q).size for q in sorted(OUT.glob("*.*")) if q.suffix in (".png", ".jpg")}
    (OUT / "sizes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    for n in (sys.argv[1:] or FIGS):
        FIGS[n]()
    sizes()
