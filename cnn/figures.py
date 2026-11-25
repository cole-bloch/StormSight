"""Figures for cnn/REPORT.md. Each figure is skipped if its inputs do not exist yet.

    .venv/bin/python cnn/figures.py [--only name1,name2]

Writes PNGs to figures/cnn/.
"""
import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

CNN = op.PROC / "cnn"
FIG = op.ROOT / "figures/cnn"
FIG.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7"
BLUE_RAMP = ["#f2f7fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
WARM = LinearSegmentedColormap.from_list("seq_warm", ["#fdf3ee", "#f8c9b3", "#f19a74", "#eb6834", "#b8451a", "#7a2a0c"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
    "legend.frameon": False, "savefig.dpi": 180, "savefig.bbox": "tight",
})
STORMS = {"AL092022": "Ian (2022)", "AL092024": "Helene (2024)", "AL092021": "Ida (2021)", "AL142018": "Michael (2018)"}
LABELS = {
    # after the fact (upper bounds)
    "A": "Best track (after the fact)", "A+NDVI": "Best track + vegetation index",
    "A+HRRR": "Best track + real weather maps", "A+NHC": "Best track + NHC probabilities",
    "A+COUNTY": "Best track + county data", "ALL": "Everything after the fact",
    "CNN_hrrr": "Storm-map CNN on real weather (after the fact)",
    # honest (forecast time)
    "F0": "Forecast track only (honest baseline)", "F0+NHC": "Forecast track + NHC wind probabilities",
    "F0+COUNTY": "Forecast track + county data", "F": "All honest data",
    "F+SSL4EO": "All honest data + satellite (SSL4EO)", "F+PRETEXT": "All honest data + satellite (our U-Net)",
    "F calibrated": "All honest data, recalibrated", "F raw-scale": "All honest data, trained on raw scale",
    "F weighted": "All honest data, severe counties weighted",
    "CNN_forecast": "Storm-map CNN on forecast maps", "CNN_forecast+PRETEXT": "Storm-map CNN + our U-Net",
    "F+HRRRFC": "All honest data + HRRR weather forecast", "F [HRRR-forecast storms]": "All honest data (36 storms)",
    "F+HRRRFC [HRRR-forecast storms]": "All honest data + HRRR weather forecast (36 storms)",
}


def summary():
    return pd.read_csv(CNN / "eval_summary.csv")


def best_set(family="honest", exclude=("F calibrated", "F raw-scale", "F weighted")):
    s = summary()
    s = s[(s.family == family) & ~s.features.isin(exclude) & ~s.features.str.contains("storms]", regex=False)]
    return s.sort_values("spearman_mean").features.iloc[-1]


_counties = None


def counties():
    global _counties
    if _counties is None:
        _counties = op.load_counties()
    return _counties


def states_outline(c):
    return c.dissolve("state").boundary


def clean_map_axes(fig):
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        ax.set_xlabel("")
        if not ax.get_ylabel().startswith(("storm", "target", "honest", "best", "actual")):
            ax.set_ylabel("")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


# ------------------------------------------------------------------ 1. pipeline diagram

def fig_pipeline():
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_axis_off(); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6)

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=color, lw=1.6))
        ax.text(x + 0.12, y + h - 0.2, title, fontsize=9.5, weight="bold", color=INK, va="top")
        ax.text(x + 0.12, y + h - 0.55, body, fontsize=8, color=INK2, va="top", linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    box(0.1, 3.0, 2.5, 1.45, "Sentinel-2 tiles", "8 per county, 2.56 km,\n12 bands, before the\ncounty's first storm", BLUE)
    box(0.1, 1.45, 2.5, 1.35, "Free map labels", "ESA WorldCover land cover\nMeta canopy height\n(every pixel labelled)", AQUA)
    box(0.1, 0.05, 2.5, 1.2, "Storm and county data", "NHC forecast track + wind\nprobabilities, EIA utilities,\nSVI, grid, coast, elevation", ORANGE)
    box(3.3, 2.2, 2.4, 2.25, "U-Net (from scratch)", "learns to draw land cover\nand tree height from the\nimage alone; its encoder\nbecomes a tile describer\n(512 numbers per tile)", BLUE)
    box(3.3, 0.05, 2.4, 1.9, "Storm-map CNN", "48 x 48 window of the\nforecast maps around the\ncounty + county features\n-> peak outage share", ORANGE)
    box(6.4, 2.2, 2.0, 2.25, "County summary", "average the 8 tile\ndescriptions, keep 16\nprincipal components\n(fitted on training\nstorms only)", VIOLET)
    box(9.0, 1.0, 1.9, 2.6, "Outage model", "XGBoost or CNN,\nleave-one-storm-out:\ntrain on 45 storms,\npredict the 46th", INK)
    arrow(2.6, 3.7, 3.3, 3.5); arrow(2.6, 2.1, 3.3, 2.8); arrow(5.7, 3.3, 6.4, 3.3)
    arrow(8.4, 3.3, 9.0, 2.9); arrow(2.6, 0.65, 3.3, 0.9); arrow(5.7, 1.0, 9.0, 1.6)
    arrow(2.6, 0.45, 9.0, 1.3)
    ax.set_title("How the pieces fit together", loc="left")
    save(fig, "01_pipeline")


def _box_color_fix():
    pass


# ------------------------------------------------------------------ 2. model comparison

def _comparison(fam, ref, name, title):
    s = summary()
    s = s[(s.family == fam) & (s.ref == ref)].copy()
    if s.empty:
        return
    s["label"] = s.features.map(LABELS).fillna(s.features)
    s = s.sort_values("spearman_diff")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.45 * len(s) + 1.8), sharey=True)
    for ax, m, t, sign in [(axes[0], "spearman", "Ranking skill: change in Spearman ρ", 1),
                           (axes[1], "mae", "Error: change in mean absolute error", -1)]:
        y = np.arange(len(s))
        good = (s[f"{m}_ci_lo"] > 0) if sign > 0 else (s[f"{m}_ci_hi"] < 0)
        bad = (s[f"{m}_ci_hi"] < 0) if sign > 0 else (s[f"{m}_ci_lo"] > 0)
        col = np.where(good, BLUE, np.where(bad, ORANGE, MUTED))
        ax.hlines(y, s[f"{m}_ci_lo"], s[f"{m}_ci_hi"], color=col, lw=2.2)
        ax.scatter(s[f"{m}_diff"], y, color=col, s=46, zorder=3, edgecolor=SURFACE, linewidth=1.5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y, s.label)
        ax.set_title(t, loc="left")
        ax.grid(axis="y", visible=False)
        span = s[f"{m}_ci_hi"].max() - s[f"{m}_ci_lo"].min()
        for yi, v, hi in zip(y, s[f"{m}_diff"], s[f"{m}_ci_hi"]):
            ax.text(hi + 0.02 * span, yi, f"{v:+.3f}" if m == "spearman" else f"{v:+.4f}", va="center",
                    fontsize=7.5, color=INK2)
        ax.set_xlim(s[f"{m}_ci_lo"].min() - 0.05 * span, s[f"{m}_ci_hi"].max() + 0.22 * span)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    axes[0].set_xlabel("higher is better"); axes[1].set_xlabel("lower is better")
    fig.legend(handles=[Patch(color=BLUE, label="better than the baseline (95% interval excludes zero)"),
                        Patch(color=MUTED, label="cannot be told apart from the baseline"),
                        Patch(color=ORANGE, label="worse than the baseline")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=8.5)
    fig.suptitle(title + f"\n(each compared with: {LABELS[ref]}; scored on 46 held-out storms)",
                 x=0.01, y=1.06, ha="left", fontweight="bold")
    save(fig, name)


def fig_comparison():
    if not (CNN / "eval_summary.csv").exists():
        return
    _comparison("honest", "F0", "02_honest_comparison", "Honest models: what each kind of data adds at forecast time")
    _comparison("after the fact", "A", "02b_after_the_fact_comparison",
                "After-the-fact models (upper bounds that use information from after the storm)")


def fig_scoreboard():
    if not (CNN / "eval_summary.csv").exists():
        return
    s = summary()
    s = s[~s.features.str.contains("storms]", regex=False)].sort_values("spearman_mean")
    s["label"] = s.features.map(LABELS).fillna(s.features)
    fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(s) + 1.2))
    y = np.arange(len(s))
    col = [BLUE if f == "honest" else AXIS for f in s.family]
    ax.barh(y, s.spearman_mean, color=col, height=0.64, edgecolor=SURFACE, linewidth=2)
    for yi, v, mae in zip(y, s.spearman_mean, s.mae_mean):
        ax.text(v + 0.005, yi, f"ρ {v:.3f}   MAE {mae:.4f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, s.label); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, s.spearman_mean.max() * 1.35)
    ax.set_xlabel("mean Spearman ρ over 46 held-out storms (higher is better)")
    ax.legend(handles=[Patch(color=BLUE, label="honest (forecast time)"),
                       Patch(color=AXIS, label="after the fact (upper bound)")], loc="upper center",
              bbox_to_anchor=(0.4, -0.08), ncol=2)
    ax.set_title("Scoreboard of every model", loc="left")
    save(fig, "03_scoreboard")


def fig_honesty_gap():
    """How much skill do we lose by refusing to peek? Paired per storm: best track vs forecast track."""
    p = CNN / "eval_per_storm.parquet"
    if not p.exists():
        return
    per = pd.read_parquet(p)
    pairs = [("A", "F0", "storm track only"), ("ALL", best_set(), "best model")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (cheat, honest, lab) in enumerate(pairs):
        w = per.pivot(index="held_out", columns="features", values="spearman")
        if cheat not in w or honest not in w:
            continue
        for x, f, c in [(i - 0.17, cheat, AXIS), (i + 0.17, honest, BLUE)]:
            ax.bar(x, w[f].mean(), width=0.32, color=c, edgecolor=SURFACE, lw=2)
            ax.text(x, w[f].mean() + 0.01, f"{w[f].mean():.3f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(range(len(pairs)), [p[2] for p in pairs])
    ax.set_ylabel("mean Spearman ρ")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=[Patch(color=AXIS, label="after the fact (best track, real weather)"),
                       Patch(color=BLUE, label="honest (forecast 36 h before landfall)")], loc="upper left")
    ax.set_title("The price of honesty: skill lost when the model may not peek", loc="left")
    save(fig, "03b_honesty_gap")


# ------------------------------------------------------------------ 3. per-storm

def fig_per_storm():
    p = CNN / "eval_per_storm.parquet"
    if not p.exists():
        return
    per = pd.read_parquet(p)
    best = best_set()
    names = pd.read_parquet(op.PROC / "modeling_table.parquet").groupby("storm_id").agg(
        name=("name", "first"), year=("year", "first"), vmax=("landfall_vmax_kt", "first"))
    w = per.pivot(index="held_out", columns="features", values="spearman")[["F0", best]].join(names).dropna()
    w = w.rename(columns={"F0": "A"})
    w = w.sort_values(best)
    fig, ax = plt.subplots(figsize=(8, 10.5))
    y = np.arange(len(w))
    ax.hlines(y, w.A, w[best], color=GRID, lw=2.5, zorder=1)
    ax.scatter(w.A, y, color=ORANGE, s=30, zorder=2, label=LABELS["F0"])
    ax.scatter(w[best], y, color=BLUE, s=30, zorder=3, label=LABELS.get(best, best))
    ax.set_yticks(y, [f"{n} {yr}" for n, yr in zip(w.name, w.year)], fontsize=7.5)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Spearman ρ between predicted and actual county outages for that storm")
    better = (w[best] > w.A).sum()
    ax.set_title(f"Per held-out storm (honest models): the best one ranks counties better\nfor {better} of "
                 f"{len(w)} storms", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, "04_per_storm")


def fig_calibration():
    p = CNN / "eval_predictions.parquet"
    if not p.exists():
        return
    pr = pd.read_parquet(p)
    names = [n for n in ("F", "F calibrated", "F raw-scale", "F weighted") if n in pr.features.unique()]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        g = pr[pr.features == name]
        bins = np.unique(np.quantile(g.pred, np.linspace(0, 1, 11)))
        g = g.assign(b=np.clip(np.digitize(g.pred, bins[1:-1]), 0, len(bins) - 2))
        t = g.groupby("b").agg(pred=("pred", "mean"), obs=("y", "mean"), lo=("y", lambda v: v.quantile(.25)),
                               hi=("y", lambda v: v.quantile(.75)))
        col = BLUE if name != "F" else ORANGE
        ax.plot([0, 0.7], [0, 0.7], color=AXIS, lw=1, ls="--")
        ax.vlines(t.pred, t.lo, t.hi, color=col, alpha=0.35, lw=6)
        ax.plot(t.pred, t.obs, "o-", color=col, lw=2, ms=6)
        sev = g[g.y > 0.2]
        ax.set_title(LABELS.get(name, name).replace("All honest data", "Honest model"), loc="left", fontsize=10)
        ax.text(0.02, 0.66, f"severe counties (>20% out):\npredicted {sev.pred.mean():.0%} on average,\n"
                f"actual {sev.y.mean():.0%}", fontsize=8, color=INK2, va="top")
        ax.set_xlabel("predicted peak share out (bin average)")
        ax.set_xlim(0, 0.7); ax.set_ylim(0, 0.7)
    axes[0].set_ylabel("actual peak share out")
    fig.suptitle("Fixing under-prediction: ten bins of counties; on the dashed line, predictions match reality on "
                 "average", x=0.01, ha="left", fontweight="bold")
    save(fig, "05_calibration")


# ------------------------------------------------------------------ 4. storm maps and predictions

def fig_storm_maps():
    if not (CNN / "hrrr/grid.npz").exists():
        return
    grid = np.load(CNN / "hrrr/grid.npz")
    lat, lon = grid["lat"][::3, ::3], grid["lon"][::3, ::3]
    lon = np.where(lon > 180, lon - 360, lon)
    from pyproj import Transformer
    X, Y = Transformer.from_crs(4326, op.CRS_M, always_xy=True).transform(lon, lat)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    c = counties()
    st = states_outline(c)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for j, (sid, title) in enumerate(STORMS.items()):
        z = np.load(CNN / f"hrrr/{sid}.npz")
        g = z["max_gust"].astype(np.float32)[::3, ::3]
        sub = c.merge(d[d.storm_id == sid][["fips", "y"]], on="fips")
        x0, y0, x1, y1 = sub.total_bounds
        pad = 150_000
        for i, ax in enumerate(axes[:, j]):
            ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        im = axes[0, j].pcolormesh(X, Y, g, cmap=WARM, vmin=10, vmax=50, shading="auto", rasterized=True)
        st.plot(ax=axes[0, j], color=INK2, lw=0.4)
        sub.plot(column="y", ax=axes[1, j], cmap=SEQ, vmin=0, vmax=0.8, edgecolor="white", linewidth=0.15)
        st.plot(ax=axes[1, j], color=INK2, lw=0.4)
        axes[0, j].set_title(title, loc="left")
    fig.colorbar(im, ax=axes[0, :], shrink=0.8, pad=0.01, label="HRRR peak wind gust (m/s)")
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 0.8))
    fig.colorbar(sm, ax=axes[1, :], shrink=0.8, pad=0.01, label="actual peak share of customers out")
    axes[0, 0].set_ylabel("storm input:\npeak gust", rotation=0, ha="right", va="center", color=INK2)
    axes[1, 0].set_ylabel("target:\noutages", rotation=0, ha="right", va="center", color=INK2)
    clean_map_axes(fig)
    axes[0, 0].set_ylabel("storm input:\npeak gust", rotation=0, ha="right", va="center", color=INK2)
    axes[1, 0].set_ylabel("target:\noutages", rotation=0, ha="right", va="center", color=INK2)
    fig.suptitle("What the model sees (top: the storm's peak gusts from HRRR) and what it must predict (bottom)",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, "06_storm_maps")


def fig_forecast_vs_actual():
    if not (CNN / "fcmaps").exists():
        return
    from pyproj import Transformer
    grid = np.load(CNN / "hrrr/grid.npz")
    lat, lon = grid["lat"][::3, ::3], grid["lon"][::3, ::3]
    lon = np.where(lon > 180, lon - 360, lon)
    X, Y = Transformer.from_crs(4326, op.CRS_M, always_xy=True).transform(lon, lat)
    hurdat, _ = op.parse_hurdat2(op.latest_hurdat2())
    fixes = op.track_fixes(hurdat)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    fc = pd.read_parquet(CNN / "forecast_storm_county.parquet")
    c = counties()
    st = states_outline(c)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for ax, (sid, title) in zip(axes, STORMS.items()):
        if not (CNN / f"fcmaps/{sid}.npz").exists():
            continue
        z = np.load(CNN / f"fcmaps/{sid}.npz")
        sub = c[c.fips.isin(d[d.storm_id == sid].fips)]
        x0, y0, x1, y1 = sub.total_bounds
        im = ax.pcolormesh(X, Y, z["p34"].astype(np.float32)[::3, ::3], cmap=SEQ, vmin=0, vmax=100,
                           shading="auto", rasterized=True)
        ax.contour(X, Y, z["track_km"].astype(np.float32)[::3, ::3], levels=[8], colors=[ORANGE], linewidths=2)
        lf = pd.Timestamp(d[d.storm_id == sid].landfall_time.iloc[0])
        tr = fixes[(fixes.storm_id == sid) & fixes.time.between(lf - pd.Timedelta(days=1), lf + pd.Timedelta(days=4))]
        ax.plot(tr.x, tr.y, color=INK, lw=1.6, ls="--")
        st.plot(ax=ax, color=INK2, lw=0.4)
        ax.set_xlim(x0 - 150_000, x1 + 150_000); ax.set_ylim(y0 - 150_000, y1 + 150_000)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        lead = fc[fc.storm_id == sid].fc_lead_h.iloc[0]
        ax.set_title(title, loc="left", fontsize=10)
    clean_map_axes(fig)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01, label="34 kt wind probability (%)")
    fig.legend(handles=[plt.Line2D([], [], color=ORANGE, lw=2, label="forecast track"),
                        plt.Line2D([], [], color=INK, lw=1.6, ls="--", label="best track")],
               loc="lower center", ncol=2, bbox_to_anchor=(0.45, -0.04))
    fig.suptitle("Official ~36-hour forecast vs. realized hurricane path",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, "06b_forecast_vs_actual")


def fig_hrrr_forecast_vs_real():
    if not (CNN / "hrrrfc").exists():
        return
    from pyproj import Transformer
    grid = np.load(CNN / "hrrr/grid.npz")
    lat, lon = grid["lat"][::3, ::3], grid["lon"][::3, ::3]
    lon = np.where(lon > 180, lon - 360, lon)
    X, Y = Transformer.from_crs(4326, op.CRS_M, always_xy=True).transform(lon, lat)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    c = counties()
    st = states_outline(c)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for j, (sid, title) in enumerate(STORMS.items()):
        sub = c[c.fips.isin(d[d.storm_id == sid].fips)]
        x0, y0, x1, y1 = sub.total_bounds
        for i, src in enumerate(["hrrrfc", "hrrr"]):
            ax = axes[i, j]
            f = CNN / f"{src}/{sid}.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True)
                im = ax.pcolormesh(X, Y, z["max_gust"].astype(np.float32)[::3, ::3], cmap=WARM, vmin=10, vmax=50,
                                   shading="auto", rasterized=True)
                if src == "hrrrfc":
                    ax.text(0.02, 0.98, f"run {str(z['init'])[:13]}Z\n{int(z['horizon_h'])} h ahead",
                            transform=ax.transAxes, fontsize=8, color=INK2, va="top")
            if i == 0:
                ax.set_title(title, loc="left")
            st.plot(ax=ax, color=INK2, lw=0.4)
            ax.set_xlim(x0 - 150_000, x1 + 150_000); ax.set_ylim(y0 - 150_000, y1 + 150_000)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    clean_map_axes(fig)
    axes[0, 0].set_ylabel("storm input:\nHRRR forecast\n(honest)", rotation=0, ha="right", va="center", color=INK2)
    axes[1, 0].set_ylabel("storm input:\nreal weather\n(after the fact)", rotation=0, ha="right", va="center",
                          color=INK2)
    fig.colorbar(im, ax=axes, shrink=0.7, pad=0.01, label="peak wind gust (m/s)")
    fig.suptitle("The weather model's honest forecast of peak gusts (top) against what really happened (bottom).\n"
                 "The forecast only runs to about landfall, so it misses most of the wind inland.", x=0.01, y=1.02,
                 ha="left", fontweight="bold")
    save(fig, "06c_hrrr_forecast_vs_real")


def fig_risk():
    p = CNN / "risk_predictions.parquet"
    if not p.exists():
        return
    pr = pd.read_parquet(p)
    point = pd.read_parquet(CNN / "eval_predictions.parquet")
    point = point[point.features == "F"][["storm_id", "fips", "pred"]]
    pr = pr.merge(point, on=["storm_id", "fips"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    bins = pd.cut(pr.p_severe, [0, .05, .1, .2, .3, .5, .7, 1.0], include_lowest=True)
    t = pr.groupby(bins, observed=True).agg(pred=("p_severe", "mean"), obs=("y", lambda v: (v > 0.2).mean()),
                                            n=("y", "size"))
    ax.plot([0, 1], [0, 1], color=AXIS, ls="--", lw=1)
    ax.plot(t.pred, t.obs, "o-", color=BLUE, lw=2, ms=7)
    for x, y, n in zip(t.pred, t.obs, t.n):
        ax.annotate(f"{n:,}", (x, y), xytext=(6, -10), textcoords="offset points", fontsize=7.5, color=MUTED)
    ax.set_xlabel("forecast chance of a severe outage (>20% out)")
    ax.set_ylabel("share of those counties that really were severe")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    from sklearn.metrics import roc_auc_score
    ax.set_title(f"Chance of a severe outage: honest, AUC {roc_auc_score(pr.y > 0.2, pr.p_severe):.2f}", loc="left")
    ax = axes[1]
    sev = pr[pr.y > 0.2]
    vals = [sev.pred.mean(), sev.q90.mean(), sev.y.mean()]
    cols = [ORANGE, BLUE, INK2]
    ax.bar(range(3), vals, color=cols, width=0.6, edgecolor=SURFACE, lw=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(3), ["single-number\nprediction", "upper range\n(90th percentile)", "what really\nhappened"])
    ax.set_ylabel("average for counties that were severe")
    ax.set_ylim(0, 0.65); ax.grid(axis="x", visible=False)
    ax.set_title("For the worst-hit counties, a range warns much better", loc="left")
    fig.suptitle("Giving utilities a risk instead of one number (honest model, 46 held-out storms)", x=0.01, y=1.03,
                 ha="left", fontweight="bold")
    save(fig, "14_risk_outputs")


def fig_lead_time():
    p = CNN / "lead_time.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for name, col, lab in [("F0", ORANGE, LABELS["F0"]), ("F", BLUE, LABELS["F"])]:
        g = t[t.model == name].sort_values("lead_h")
        ax.fill_between(g.lead_h, g.spearman_lo, g.spearman_hi, color=col, alpha=0.15, lw=0)
        ax.plot(g.lead_h, g.spearman, "o-", color=col, lw=2, ms=6, label=lab)
    ax.invert_xaxis()
    ax.set_xticks(sorted(t.lead_h.unique()))
    ax.set_xlabel("hours before landfall that the forecast was issued")
    ax.set_ylabel("mean Spearman ρ over held-out storms")
    ax.legend(loc="upper left")
    ax.set_title("Honest skill rises as landfall approaches (shaded: 95% interval)", loc="left")
    save(fig, "15_lead_time")


def fig_risk_maps():
    p = CNN / "risk_predictions.parquet"
    if not p.exists():
        return
    pr = pd.read_parquet(p)
    c = counties()
    st = states_outline(c)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for j, (sid, title) in enumerate(STORMS.items()):
        g = c.merge(pr[pr.storm_id == sid], on="fips")
        x0, y0, x1, y1 = g.total_bounds
        for i in range(2):
            ax = axes[i, j]
            if i == 0:
                g.plot(column="p_severe", ax=ax, cmap=WARM, vmin=0, vmax=1, edgecolor="white", linewidth=0.15)
                ax.set_title(title, loc="left")
            else:
                g.assign(sev=(g.y > 0.2).astype(float)).plot(column="sev", ax=ax, cmap=ListedColormap([GRID, INK2]),
                                                               vmin=0, vmax=1, edgecolor="white", linewidth=0.15)
            st.plot(ax=ax, color=INK2, lw=0.4)
            ax.set_xlim(x0 - 60_000, x1 + 60_000); ax.set_ylim(y0 - 60_000, y1 + 60_000)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    clean_map_axes(fig)
    axes[0, 0].set_ylabel("honest forecast:\nchance of a\nsevere outage", rotation=0, ha="right", va="center",
                          color=INK2)
    axes[1, 0].set_ylabel("what happened:\nsevere (dark)\nor not (light)", rotation=0, ha="right", va="center",
                          color=INK2)
    sm = plt.cm.ScalarMappable(cmap=WARM, norm=plt.Normalize(0, 1))
    fig.colorbar(sm, ax=axes[0, :], shrink=0.8, pad=0.01, label="forecast chance of > 20% of customers out")
    fig.suptitle("The risk view, issued about 36 hours before landfall for storms the model never saw",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, "16_risk_maps")


def fig_track_error():
    p = CNN / "track_error.parquet"
    if not p.exists():
        return
    from scipy.stats import spearmanr
    t = pd.read_parquet(p).dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(t.track_error_km, t.gap_best, s=36, color=BLUE, edgecolor=SURFACE, lw=1.2, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8)
    for _, r in t.iterrows():
        if r.track_error_km > 85 or r.gap_best > 0.22:
            ax.annotate(r["name"], (r.track_error_km, r.gap_best), xytext=(5, 3), textcoords="offset points",
                        fontsize=8, color=INK2)
    rho = spearmanr(t.track_error_km, t.gap_best).statistic
    ax.set_xlabel("track error at landfall (km)")
    ax.set_ylabel("Spearman ρ lost (best track − forecast)")
    ax.set_title(f"Track error vs. lost ranking skill (Spearman ρ = {rho:.2f})", loc="left")
    save(fig, "09_track_error")


def fig_pred_maps():
    p = CNN / "eval_predictions.parquet"
    if not p.exists():
        return
    pr = pd.read_parquet(p)
    best = best_set()
    src = pr[pr.features == best]
    base = pr[pr.features == "F0"]
    c = counties()
    st = states_outline(c)
    fig, axes = plt.subplots(3, 4, figsize=(15, 10.5))
    for j, (sid, title) in enumerate(STORMS.items()):
        for i, (frame, lab) in enumerate([(base, "honest baseline"), (src, "best honest model"),
                                          (base, "actual")]):
            g = c.merge(frame[frame.storm_id == sid][["fips", "y", "pred"]], on="fips")
            ax = axes[i, j]
            g.plot(column="y" if lab == "actual" else "pred", ax=ax, cmap=SEQ, vmin=0, vmax=0.8,
                   edgecolor="white", linewidth=0.15)
            x0, y0, x1, y1 = g.total_bounds
            ax.set_xlim(x0 - 60_000, x1 + 60_000); ax.set_ylim(y0 - 60_000, y1 + 60_000)
            st.plot(ax=ax, color=INK2, lw=0.4)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if j == 0:
                ax.set_ylabel(lab, rotation=0, ha="right", va="center", color=INK2)
            if i == 0:
                ax.set_title(title, loc="left")
    clean_map_axes(fig)
    for i, lab in enumerate(["honest baseline", "best honest model", "actual"]):
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", color=INK2)
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 0.8))
    fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01, label="peak share of customers out")
    fig.suptitle(f"Held-out storms, predicted 36 h before landfall by a model that never saw them\n"
                 f"(best honest model: {LABELS.get(best, best)})",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, "07_prediction_maps")


# ------------------------------------------------------------------ 5. feature importance

def fig_importance():
    import xgboost as xgb
    from evaluate import EPS, EXTRA_COUNTY, XGB_PARAMS, feature_sets, load_extras
    from forecast_features import FC_FEATS, FC_NHC
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    feats = feature_sets(extra, {})["F"]["feats"]
    m = xgb.XGBRegressor(**{**XGB_PARAMS, "n_jobs": 8}, random_state=0)
    m.fit(d[feats], np.log10(d.y + EPS))
    gain = pd.Series(m.get_booster().get_score(importance_type="total_gain")).reindex(feats).fillna(0)
    gain = (gain / gain.sum()).sort_values().tail(20)
    grp = lambda f: ("NHC forecast probabilities" if f in FC_NHC else "forecast track" if f in FC_FEATS
                     else "county data" if f in EXTRA_COUNTY or f == "fc_soil_moisture" else "exposure")
    cmap = {"forecast track": ORANGE, "NHC forecast probabilities": VIOLET, "county data": AQUA, "exposure": BLUE}
    fig, ax = plt.subplots(figsize=(8, 6.5))
    y = np.arange(len(gain))
    ax.barh(y, gain.values, color=[cmap[grp(f)] for f in gain.index], height=0.65, edgecolor=SURFACE, lw=1.5)
    ax.set_yticks(y, gain.index, fontsize=8.5); ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of the model's total split gain")
    ax.legend(handles=[Patch(color=v, label=k) for k, v in cmap.items()], loc="lower right")
    ax.set_title("What the honest XGBoost model relies on most (top 20 inputs)", loc="left")
    save(fig, "08_feature_importance")


# ------------------------------------------------------------------ 6. U-Net: training and examples

LC_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
LC_NAMES = ["tree", "shrub", "grass", "crop", "built-up", "bare", "snow", "water", "wetland", "mangrove", "moss"]
LC_COLORS = ["#006400", "#ffbb22", "#ffff4c", "#f096ff", "#fa0000", "#b4b4b4", "#f0f0f0", "#0064c8",
             "#0096a0", "#00cf75", "#fae6a0"]


def rgb(x):
    v = x[[3, 2, 1]].astype(np.float32) / 10000
    return np.clip(v / 0.25, 0, 1).transpose(1, 2, 0) ** 0.8


def fig_unet_training():
    p = CNN / "pretext/history.csv"
    if not p.exists():
        return
    h = pd.read_csv(p)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(h.epoch, h.train_lc_loss + h.train_chm_loss, color=ORANGE, lw=2, label="training")
    axes[0].plot(h.epoch, h.val_lc_loss + h.val_chm_loss, color=BLUE, lw=2, label="validation")
    axes[0].set_title("Loss", loc="left"); axes[0].legend(); axes[0].set_xlabel("epoch")
    axes[1].plot(h.epoch, h.val_acc, color=BLUE, lw=2, label="pixel accuracy")
    axes[1].plot(h.epoch, h.val_miou, color=AQUA, lw=2, label="mean IoU")
    axes[1].set_title("Land-cover accuracy", loc="left"); axes[1].legend(); axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[2].plot(h.epoch, h.val_chm_mae_m, color=VIOLET, lw=2)
    axes[2].set_title("Canopy-height MAE (m)", loc="left"); axes[2].set_xlabel("epoch")
    fig.suptitle("U-Net pretext training", x=0.01, y=1.06, ha="left",
                 fontweight="bold")
    save(fig, "10_unet_training")


def fig_unet_examples(n=5):
    ck = CNN / "pretext/best.pt"
    if not ck.exists():
        return
    import torch
    from train_pretext import LUT, UNet, normalise, split_keys
    _, val = split_keys()
    rng = np.random.default_rng(3)
    keys = [val[i] for i in rng.choice(len(val), 40, replace=False)]
    # prefer varied scenes: pick tiles with the most distinct land-cover classes
    keys = [val[i] for i in rng.choice(len(val), 300, replace=False)]
    scored = []
    for f, k in keys:
        z = np.load(CNN / f"labels/{f}_{k}.npz")
        if (z["chm"] != 255).mean() < 0.9:              # only tiles that already have tree-height labels
            continue
        scored.append((len(np.unique(z["lc"])), f, k))
    keys = [(f, k) for _, f, k in sorted(scored, reverse=True)[:n]]
    state = torch.load(ck, map_location="cpu")
    net = UNet(**state["config"]); net.load_state_dict(state["model"]); net.eval()
    cmap = ListedColormap(LC_COLORS)
    norm = BoundaryNorm(np.arange(-0.5, len(LC_CODES) + 0.5), len(LC_CODES))
    fig, axes = plt.subplots(n, 5, figsize=(13, 2.7 * n))
    for i, (f, k) in enumerate(keys):
        x = np.load(CNN / f"tiles/{f}_{k}.npz")["x"]
        lab = np.load(CNN / f"labels/{f}_{k}.npz")
        with torch.no_grad():
            logit, h = net(normalise(torch.from_numpy(x[None].astype(np.float32))))
        lc_true = LUT[lab["lc"]].astype(float); lc_true[lc_true == 255] = np.nan
        chm_true = lab["chm"].astype(float); chm_true[lab["chm"] == 255] = np.nan
        panels = [(rgb(x), None, "Sentinel-2 RGB"),
                  (lc_true, (cmap, norm), "WorldCover"),
                  (logit.argmax(1)[0].numpy(), (cmap, norm), "U-Net land cover"),
                  (chm_true, ("Greens", None), "Meta canopy height"),
                  ((h[0].numpy() * 10).clip(0, 40), ("Greens", None), "U-Net canopy height")]
        for j, (img, cm, title) in enumerate(panels):
            ax = axes[i, j]
            if cm is None:
                ax.imshow(img)
            elif cm[1] is not None:
                ax.imshow(img, cmap=cm[0], norm=cm[1], interpolation="nearest")
            else:
                ax.imshow(img, cmap=cm[0], vmin=0, vmax=30)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i == 0:
                ax.set_title(title, fontsize=9, loc="left")
        axes[i, 0].set_ylabel(f"county {f}", fontsize=8, color=INK2)
    present = sorted(set(np.unique(np.concatenate([LUT[np.load(CNN / f"labels/{f}_{k}.npz")["lc"]].ravel()
                                                    for f, k in keys]))) - {255})
    fig.legend(handles=[Patch(color=LC_COLORS[c], label=LC_NAMES[c]) for c in present], loc="lower center",
               ncol=len(present), bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("U-Net predictions on held-out tiles", x=0.01, ha="left", fontweight="bold")
    save(fig, "11_unet_examples")


def fig_embedding_extremes(model="pretext", n=6):
    p = CNN / f"emb_{model}.npz"
    if not p.exists():
        return
    from sklearn.decomposition import PCA
    z = np.load(p, allow_pickle=True)
    e = (z["emb"] - z["emb"].mean(0)) / (z["emb"].std(0) + 1e-6)
    pc = PCA(2, random_state=0).fit_transform(e)
    fig, axes = plt.subplots(4, n, figsize=(2.1 * n, 9))
    pc = PCA(3, random_state=0).fit_transform(e)
    for r, (comp, end) in enumerate([(0, "low"), (0, "high"), (2, "low"), (2, "high")]):
        order = np.argsort(pc[:, comp])
        pick = order[:n] if end == "low" else order[-n:][::-1]
        for j, i in enumerate(pick):
            x = np.load(CNN / f"tiles/{z['fips'][i]}_{z['k'][i]}.npz")["x"]
            axes[r, j].imshow(rgb(x)); axes[r, j].set_xticks([]); axes[r, j].set_yticks([]); axes[r, j].grid(False)
        axes[r, 0].set_ylabel(f"component {comp + 1}\n{end}", rotation=0, ha="right", va="center", color=INK2)
    fig.suptitle("What the U-Net's tile descriptions capture: the tiles at either end of two of the main "
                 "directions of variation", x=0.01, ha="left", fontweight="bold")
    save(fig, "12_embedding_extremes")


# ------------------------------------------------------------------ 7. storm CNN: how it looks

def fig_cnn_saliency():
    import torch
    import train_storm_cnn as T
    from train_storm_cnn import StormCNN, tab_matrix
    from evaluate import load_extras
    T.MODE = "forecast"
    sid = "AL092024"
    ck = CNN / f"storm_cnn/model_forecast_{sid}.pt"
    if not ck.exists():
        return
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    d = d.reset_index(drop=True)
    x = T.build_patches(d)
    state = torch.load(ck, map_location="cpu")
    net = StormCNN(state["n_tab"]); net.load_state_dict(state["model"]); net.eval()
    train, test = d[d.storm_id != sid], d[d.storm_id == sid]
    _, xt = tab_matrix(train, test, state["cols"])
    pick = test.sort_values("y").iloc[[-1, len(test) // 2, len(test) // 5]]
    names = ["34 kt probability", "50 kt probability", "64 kt probability", "forecast track",
             "forecast peak wind", "county mask"]
    fig, axes = plt.subplots(len(pick), 5, figsize=(13, 2.8 * len(pick)))
    for r, (i, row) in enumerate(pick.iterrows()):
        img = torch.from_numpy(x[i][None].astype(np.float32)).requires_grad_(True)
        tab = torch.from_numpy(xt[test.index.get_loc(i)][None])
        out = net(img, tab)
        out.backward()
        sal = img.grad[0].abs().sum(0).numpy()
        pred = 10 ** out.item() - 1e-3
        for j, (arr, title, cm) in enumerate([(x[i][0], names[0], WARM), (x[i][2], names[2], WARM),
                                              (x[i][3], names[3], SEQ), (x[i][4], names[4], WARM),
                                              (sal, "saliency", "magma")]):
            ax = axes[r, j]
            ax.imshow(arr.astype(np.float32), cmap=cm)
            ax.contour(x[i][5].astype(np.float32), levels=[0.5], colors=[AQUA], linewidths=1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r == 0:
                ax.set_title(title, fontsize=9, loc="left")
        axes[r, 0].set_ylabel(f"{row.county}, {row.state}\nactual {row.y:.0%}\npredicted {pred:.0%}",
                              rotation=0, ha="right", va="center", fontsize=8.5, color=INK2)
    fig.suptitle("Storm-map CNN inputs and saliency, Hurricane Helene (held out)", x=0.01, ha="left",
                 fontweight="bold")
    save(fig, "13_cnn_saliency")


def fig_land_residuals():
    """Do U-Net land measures explain what the honest model F gets wrong? (cnn/land_features.py)"""
    p = CNN / "land_residuals.csv"
    if not p.exists():
        return
    r = pd.read_csv(p).query("source == 'U-Net'")
    names = {"tree_frac": "share of trees", "tree_h": "average tree height", "tall_frac": "share of tall trees (≥10 m)",
             "built_frac": "share of buildings", "built_near_tree": "buildings within 30 m of trees",
             "built_near_tall": "buildings within 30 m of tall trees", "trees_near_built": "trees within 30 m of buildings",
             "water_frac": "share of water", "crop_frac": "share of cropland"}
    order = list(names)[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for off, (sub, col, lab) in zip((-0.17, 0.17), [("all counties", ORANGE, "all counties"),
                                                     ("windiest quarter (forecast p50)", BLUE, "windiest quartile")]):
        g = r[r.subset == sub].set_index("measure").loc[order]
        y = np.arange(len(order)) + off
        a1.errorbar(g.rho_mean, y, xerr=[g.rho_mean - g.ci_lo, g.ci_hi - g.rho_mean], fmt="o", color=col,
                    ms=6, lw=1.6, capsize=0, label=lab)
    a1.axvline(0, color="#888", lw=1)
    a1.set_yticks(np.arange(len(order)), [names[m] for m in order])
    a1.set_xlabel("within-storm correlation with residual")
    a1.legend(loc="lower right", fontsize=9)
    a1.set_title("Land measures vs. model residuals", loc="left")

    rows = pd.read_parquet(CNN / "land_residual_rows.parquet")
    w = rows[rows.fc_p50 >= rows.fc_p50.quantile(0.75)]
    diffs = []
    for sid, g in w.groupby("storm_id"):
        if len(g) < 10 or g.u_tree_h.nunique() < 2:
            continue
        tall = g.u_tree_h > g.u_tree_h.median()
        diffs.append(g.resid[tall].mean() - g.resid[~tall].mean())
    diffs = np.sort(np.array(diffs))
    bs = np.random.default_rng(0).choice(diffs, (4000, len(diffs))).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    ratio = 10 ** diffs
    a2.scatter(ratio, np.arange(len(ratio)), s=26, color=np.where(ratio > 1, BLUE, ORANGE), zorder=3)
    a2.axvline(1, color="#888", lw=1)
    a2.axvspan(10 ** lo, 10 ** hi, color=BLUE, alpha=0.15, lw=0)
    a2.axvline(10 ** diffs.mean(), color=BLUE, lw=2)
    a2.set_xscale("log")
    a2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["¼×", "½×", "1×", "2×", "4×", "8×"])
    a2.set_yticks([])
    a2.set_ylabel(f"storms ({len(ratio)})")
    a2.set_xlabel("residual ratio, taller-tree vs. shorter-tree half")
    a2.text(0.02, 0.97, f"ratio > 1 in {(ratio > 1).sum()} of {len(ratio)} storms\n"
            f"mean {10 ** diffs.mean():.2f}× (95% CI {10 ** lo:.2f}–{10 ** hi:.2f}×)",
            transform=a2.transAxes, va="top", fontsize=9)
    a2.set_title("Windiest quartile, per storm", loc="left")
    fig.tight_layout()
    save(fig, "17_land_residuals")


def fig_history():
    """Each county's ordinary-day outage history (cnn/history_features.py): storm by storm, and by coverage."""
    p = CNN / "history_eval_predictions.parquet"
    if not p.exists():
        return
    from scipy.stats import spearmanr
    pr = pd.read_parquet(p).query("features in ['F', 'F+ORDINARY']")
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")[["storm_id", "fips", "state", "year"]]
    cov = pd.read_csv(op.RAW / "eaglei_figshare/coverage_history.csv")
    cov["year"] = pd.to_datetime(cov.year, format="%m/%d/%y").dt.year
    pr = pr.merge(d, on=["storm_id", "fips"]).merge(cov[["year", "state", "min_pct_covered"]], on=["year", "state"], how="left")

    def per_storm(sub):
        w = sub.pivot_table(index=["storm_id", "fips"], columns="features", values="pred").join(
            sub.groupby(["storm_id", "fips"]).y.first())
        r = {s: (spearmanr(g.y, g["F"]).statistic, spearmanr(g.y, g["F+ORDINARY"]).statistic)
             for s, g in w.groupby(level=0) if len(g) >= 10 and g.y.nunique() > 1}
        return pd.DataFrame(r, index=["F", "H"]).T

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    ps = per_storm(pr)
    up = ps.H > ps.F
    a1.plot([0, 1], [0, 1], color="#888", lw=1)
    a1.set_xlim(0, 0.85)
    a1.set_ylim(0, 0.85)
    a1.scatter(ps.F[up], ps.H[up], color=BLUE, s=34, label=f"improved ({up.sum()})", zorder=3)
    a1.scatter(ps.F[~up], ps.H[~up], color=ORANGE, s=34, label=f"worse ({(~up).sum()})", zorder=3)
    for sid, nm in STORMS.items():
        if sid in ps.index:
            a1.annotate(nm.split(" ")[0], (ps.F[sid], ps.H[sid]), xytext=(5, -10), textcoords="offset points", fontsize=8.5)
    a1.set_xlabel("Spearman ρ, without history")
    a1.set_ylabel("Spearman ρ, with history")
    a1.legend(loc="upper left", fontsize=9)
    a1.set_title("Per-storm Spearman ρ", loc="left")

    groups = [("all storms", pr), ("2018 onward", pr[pr.year >= 2018]),
              ("≥90% coverage", pr[pr.min_pct_covered >= 0.9]), ("≥95% coverage", pr[pr.min_pct_covered >= 0.95])]
    rng = np.random.default_rng(0)
    for i, (lab, sub) in enumerate(groups):
        s = per_storm(sub)
        diff = (s.H - s.F).to_numpy()
        bs = rng.choice(diff, (4000, len(diff))).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        a2.errorbar(diff.mean(), i, xerr=[[diff.mean() - lo], [hi - diff.mean()]], fmt="o", color=BLUE, ms=7, lw=2, capsize=0)
        a2.text(hi + 0.004, i, f"+{diff.mean():.3f}  ({len(diff)} storms)", va="center", fontsize=9)
    a2.axvline(0, color="#888", lw=1)
    a2.set_yticks(range(len(groups)), [g[0] for g in groups])
    a2.invert_yaxis()
    a2.set_xlim(-0.02, 0.19)
    a2.set_xlabel("Δ Spearman ρ (95% CI)")
    a2.set_title("Gain by EAGLE-I coverage", loc="left")
    fig.tight_layout()
    save(fig, "18_history")


def fig_nightlights(storms=("AL142018", "AL022024")):
    """Night-light outage maps (cnn/nightlights.py) next to the honest CNN's prediction and EAGLE-I."""
    nl = CNN / "nightlights"
    if not (nl / "cell_pred_cnn.parquet").exists():
        return
    g = np.load(CNN / "hrrr/grid.npz")
    glat, glon = g["lat"].ravel(), g["lon"].ravel()
    glon = np.where(glon > 180, glon - 360, glon)
    pred = pd.read_parquet(nl / "cell_pred_cnn.parquet")
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")[["storm_id", "fips", "y", "name", "year"]]
    c = counties().to_crs(4326)
    cmap = WARM
    fig, axes = plt.subplots(len(storms), 3, figsize=(13.5, 4.6 * len(storms)))
    for row, sid in zip(np.atleast_2d(axes), storms):
        p = pred[pred.storm_id == sid]
        lat, lon = glat[p.cell.values], glon[p.cell.values]
        sub = c[c.fips.isin(p.fips.unique())]
        x0, y0, x1, y1 = sub.total_bounds
        nm = d[d.storm_id == sid].name.iloc[0]
        yr = d[d.storm_id == sid].year.iloc[0]
        for ax, val, title in ((row[0], p.loss.values, f"{nm} ({yr})\nobserved light loss"),
                               (row[1], p.pred.values, "\npredicted light loss (CNN)")):
            sub.plot(ax=ax, color="#f3f3f3", edgecolor="#cccccc", lw=0.3)
            ax.scatter(lon, lat, c=np.clip(val, 0, 0.8), s=2.2, marker="s", cmap=cmap, vmin=0, vmax=0.8, lw=0)
            ax.set_title(title, loc="left", fontsize=10)
        e = sub.merge(d[d.storm_id == sid], on="fips")
        e.plot(ax=row[2], column=e.y.clip(0, 0.8), cmap=cmap, vmin=0, vmax=0.8, edgecolor="#cccccc", lw=0.3)
        row[2].set_title("\nEAGLE-I outage share", loc="left", fontsize=10)
        for ax in row:
            ax.set_xlabel(""); ax.set_ylabel("")
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 0.8))
    fig.colorbar(sm, ax=axes, shrink=0.5, label="share lost", pad=0.01)
    save(fig, "19_nightlights")


def fig_transformer():
    """The storm transformer averaged with XGBoost, against XGBoost averaged with other models
    (cnn/storm_transformer.py, cnn/blend_controls.py)."""
    f = CNN / "transformer/controls_summary.csv"
    if not f.exists():
        return
    from scipy.stats import spearmanr
    s = pd.read_csv(f).set_index("model")
    rows = [("ctrl_xgb_seeds", "XGBoost, other seeds", ORANGE), ("ctrl_xgb_deep", "XGBoost, deeper trees", ORANGE),
            ("ctrl_extratrees", "extra trees", ORANGE), ("noattn", "no-attention network", "#888"),
            ("attn", "transformer", BLUE), ("attn_rep500", "transformer, new seeds", BLUE),
            ("attn+map", "transformer + wind-map CNN", BLUE), ("attn+map_rep500", "transformer + wind-map CNN, new seeds", BLUE),
            ("attn+vit_vit_dino", "transformer + ViT (DINO)", BLUE), ("attn+vit_vit_mae", "transformer + ViT (MAE)", BLUE)]
    rows = [r for r in rows if f"{r[0]} + XGBoost average" in s.index]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (tag, lab, col) in enumerate(rows):
        r = s.loc[f"{tag} + XGBoost average"]
        a1.errorbar(r.d_rho, i, xerr=[[r.d_rho - r.d_rho_lo], [r.d_rho_hi - r.d_rho]], fmt="o", color=col, ms=7, lw=2, capsize=0)
        a1.text(r.d_rho_hi + 0.002, i, f"{r.d_rho:+.3f}", va="center", fontsize=9)
    a1.axvline(0, color="#888", lw=1)
    a1.set_yticks(range(len(rows)), [r[1] for r in rows])
    a1.invert_yaxis()
    a1.set_xlim(-0.012, 0.045)
    a1.set_xlabel("Δ Spearman ρ vs. XGBoost (95% CI)")
    a1.set_title("XGBoost blended with a second model", loc="left")

    xgb_ = pd.read_parquet(CNN / "history_eval_predictions.parquet").query("features == 'F+ORDINARY'")
    p = pd.read_parquet(CNN / "transformer/pred_attn+map.parquet").merge(
        xgb_[["storm_id", "fips", "pred"]].rename(columns={"pred": "xgb"}), on=["storm_id", "fips"])
    p["blend"] = 10 ** ((np.log10(p.pred + 1e-3) + np.log10(p.xgb + 1e-3)) / 2) - 1e-3
    ps = pd.DataFrame({sid: (spearmanr(g.y, g.xgb).statistic, spearmanr(g.y, g.blend).statistic)
                       for sid, g in p.groupby("storm_id")}, index=["X", "B"]).T
    up = ps.B > ps.X
    a2.plot([0, 1], [0, 1], color="#888", lw=1)
    a2.set_xlim(0, 0.9)
    a2.set_ylim(0, 0.9)
    a2.scatter(ps.X[up], ps.B[up], color=BLUE, s=34, label=f"improved ({up.sum()})", zorder=3)
    a2.scatter(ps.X[~up], ps.B[~up], color=ORANGE, s=34, label=f"worse ({(~up).sum()})", zorder=3)
    for sid, nm in STORMS.items():
        if sid in ps.index:
            a2.annotate(nm.split(" ")[0], (ps.X[sid], ps.B[sid]), xytext=(5, -10), textcoords="offset points", fontsize=8.5)
    a2.set_xlabel("Spearman ρ, XGBoost")
    a2.set_ylabel("Spearman ρ, XGBoost + transformer")
    a2.legend(loc="upper left", fontsize=9)
    a2.set_title("Per-storm Spearman ρ", loc="left")
    fig.tight_layout()
    save(fig, "20_transformer")


FIGS = {"pipeline": fig_pipeline, "comparison": fig_comparison, "scoreboard": fig_scoreboard,
        "honesty_gap": fig_honesty_gap,
        "per_storm": fig_per_storm, "calibration": fig_calibration, "storm_maps": fig_storm_maps,
        "forecast_vs_actual": fig_forecast_vs_actual, "hrrr_fc": fig_hrrr_forecast_vs_real, "track_error": fig_track_error, "risk": fig_risk, "risk_maps": fig_risk_maps, "lead_time": fig_lead_time, "pred_maps": fig_pred_maps, "importance": fig_importance, "unet_training": fig_unet_training,
        "unet_examples": fig_unet_examples, "embedding": fig_embedding_extremes, "saliency": fig_cnn_saliency, "land": fig_land_residuals, "history": fig_history, "nightlights": fig_nightlights, "transformer": fig_transformer}

# PyTorch and XGBoost crash on macOS when loaded into the same process, so the figures that need
# PyTorch run in a separate process of their own.
TORCH_FIGS = {"unet_examples", "saliency"}

if __name__ == "__main__":
    import subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    wanted = a.only.split(",") if a.only else list(FIGS)
    torch_wanted = [n for n in wanted if n in TORCH_FIGS]
    if torch_wanted and len(torch_wanted) < len(wanted):
        rest = [n for n in wanted if n not in TORCH_FIGS]
        subprocess.run([sys.executable, __file__, "--only", ",".join(rest)])
        subprocess.run([sys.executable, __file__, "--only", ",".join(torch_wanted)])
        sys.exit(0)
    for name, f in FIGS.items():
        if name not in wanted:
            continue
        try:
            f()
        except Exception as e:
            print(f"{name} failed: {e!r}")
