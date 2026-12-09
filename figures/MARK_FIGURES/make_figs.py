"""Poster figures for StormSight (Mark's M2, M3 joint method, Leonida/GTA side quest).
Usage: python make_figs.py <tree_dir> <out_dir>"""
import json, sys, traceback
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

T = Path(sys.argv[1]); OUT = Path(sys.argv[2])
# fixed categorical order (validated reference palette)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# one colour per entity, used everywhere
MODEL = {"sim": BLUE, "qxgb": ORANGE, "nosim": AQUA, "xgb": YELLOW, "hindcast": INK2,
         "joint": VIOLET, "joint_exp": MAGENTA, "mean": "#9c9c9c", "cole": GREEN, "team_xgb": YELLOW}
NAME = {"sim": "Simulation (Mark, M2)", "qxgb": "Quantile XGBoost", "nosim": "Same model, no scenarios",
        "xgb": "XGBoost (point)", "hindcast": "Hindcast (true track)", "joint": "Joint (M3, median-matched)",
        "joint_exp": "Joint (M3, expectile)", "mean": "Training mean"}
REGIONS = ["Vice City", "Leonida Keys", "Grassrivers", "Ambrosia", "Port Gellhorn", "Mount Kalaga"]
SEQ = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#9cc3f0", "#257de0", "#0d3f78"])

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold", "axes.labelsize": 13,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 8, "figure.dpi": 100, "savefig.dpi": 300,
    "savefig.bbox": "tight", "text.color": INK, "font.family": "DejaVu Sans"})

made = []
def save(fig, folder, name):
    d = OUT / folder; d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png"); fig.savefig(d / f"{name}.pdf"); plt.close(fig)
    made.append(f"{folder}/{name}")

def fig(fn):
    try: fn()
    except Exception: print("FAILED", fn.__name__); traceback.print_exc()
    return fn

LEADS = [72, 48, 24, 12]

# ----------------------------------------------------------------- M2
@fig
def m2_skill_by_lead():
    m = pd.read_csv(T / "m2/out/metrics.csv")
    mets = [("cov80", "80% interval coverage", "higher is better, target 0.80"),
            ("crps", "CRPS", "lower is better"), ("auc", "AUC (severe outage)", "higher is better"),
            ("rho", "Spearman rank correlation", "higher is better")]
    f, ax = plt.subplots(1, 4, figsize=(20, 5))
    for a, (k, t, sub) in zip(ax, mets):
        for mod in ["sim", "nosim", "qxgb", "xgb", "hindcast"]:
            d = m[m.model == mod].set_index("lead").reindex(LEADS)
            if d[k].isna().all(): continue
            a.plot(LEADS, d[k], marker="o", color=MODEL[mod], ls="--" if mod == "hindcast" else "-", label=NAME[mod])
        if k == "cov80": a.axhline(0.8, color=INK, lw=1, ls=":"); a.text(70, 0.805, "target 0.80", color=INK2, fontsize=11)
        a.set_xlim(76, 8); a.set_xticks(LEADS); a.set_xlabel("Lead time before landfall (h)")
        a.set_title(t); a.text(0, 1.0, sub, transform=a.transAxes, fontsize=11, color=INK2, va="bottom")
    ax[0].legend(loc="lower right", fontsize=10)
    f.suptitle("Milestone 2: forecast skill vs. lead time on the 2022-25 holdout", y=1.08, fontsize=17, weight="bold")
    save(f, "01_mark_M2", "m2_skill_vs_lead_4panel")

@fig
def m2_coverage_bars():
    m = pd.read_csv(T / "m2/out/metrics.csv")
    mods = ["sim", "nosim", "qxgb"]; w = 0.26
    f, a = plt.subplots(figsize=(10, 5.5))
    for i, mod in enumerate(mods):
        d = m[m.model == mod].set_index("lead").reindex(LEADS)
        x = np.arange(4) + (i - 1) * w
        a.bar(x, d.cov80, w - 0.03, color=MODEL[mod], label=NAME[mod])
        for xi, v in zip(x, d.cov80): a.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=10, color=INK)
    a.axhline(0.8, color=INK, lw=1.2, ls="--"); a.text(-0.45, 0.805, "nominal 80%", ha="left", fontsize=11)
    a.set_xticks(range(4)); a.set_xticklabels([f"{l} h" for l in LEADS]); a.set_ylim(0.5, 0.9)
    a.set_ylabel("Share of counties inside 80% interval"); a.set_xlabel("Lead time")
    a.set_title("Scenario simulation gives honest uncertainty: coverage near 80%")
    a.legend(loc="upper left", ncol=3, fontsize=11, bbox_to_anchor=(0, -0.15))
    save(f, "01_mark_M2", "m2_coverage_bars")

@fig
def m2_bootstrap_forest():
    b = pd.read_csv(T / "m2/out/bootstrap_sim_vs_qxgb.csv").set_index("lead").reindex(LEADS)
    f, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    y = np.arange(4)
    for a, (k, t, xl) in zip(ax, [("d_cov", "Coverage gain over quantile XGBoost", "Δ 80% coverage (sim − qXGB)"),
                                  ("d_crps", "CRPS difference (negative = sim better)", "Δ CRPS (sim − qXGB)")]):
        a.hlines(y, b[k + "_lo"], b[k + "_hi"], color=BLUE, lw=3)
        a.plot(b[k], y, "o", color=BLUE, ms=10, mec="white", mew=2)
        a.axvline(0, color=INK, lw=1); a.set_title(t, fontsize=14); a.set_xlabel(xl); a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax[0].set_yticks(y); ax[0].set_yticklabels([f"{l} h lead" for l in LEADS]); ax[0].invert_yaxis()
    f.suptitle("Storm-level bootstrap, 95% intervals: coverage gain is significant at every lead, CRPS is a tie",
               y=1.04, fontsize=14, weight="bold")
    save(f, "01_mark_M2", "m2_bootstrap_sim_vs_qxgb")

@fig
def m2_reliability():
    r = pd.read_csv(T / "m2/out/reliability.csv")
    f, a = plt.subplots(figsize=(6.5, 6.5))
    a.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
    for mod in ["sim", "nosim", "qxgb"]:
        d = r[r.model == mod]
        a.plot(d.p_mean, d.freq, marker="o", color=MODEL[mod], label=NAME[mod], mec="white", mew=1.5)
    a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal")
    a.set_xlabel("Forecast probability of severe outage"); a.set_ylabel("Observed frequency")
    a.set_title("Reliability diagram (all leads)"); a.legend(loc="upper left", fontsize=10)
    save(f, "01_mark_M2", "m2_reliability")

@fig
def m2_track_error_model():
    e = pd.read_csv(T / "m2/out/error_model_track.csv")
    f, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].plot(e.tau, e.sigma_km, "o-", color=BLUE); ax[0].fill_between(e.tau, 0, e.sigma_km, color=BLUE, alpha=0.12)
    ax[0].set_xlabel("Forecast hour τ"); ax[0].set_ylabel("Track error σ (km)")
    ax[0].set_title("Fitted track-error spread grows with lead")
    for t, s in zip(e.tau, e.sigma_km):
        if t in (0, 48, 120): ax[0].annotate(f"{s:.0f} km", (t, s), xytext=(5, 6), textcoords="offset points", fontsize=11)
    ax[1].errorbar(e.tau, e.int_bias_kt, yerr=e.int_sd_kt, fmt="o", color=ORANGE, ecolor=ORANGE, capsize=4, lw=2)
    ax[1].axhline(0, color=INK, lw=1); ax[1].set_xlabel("Forecast hour τ"); ax[1].set_ylabel("Intensity error (kt): bias ± 1 SD")
    ax[1].set_title("Intensity error: little bias, growing spread")
    f.suptitle("Forecast-error generator fit by maximum likelihood on training storms", y=1.03, fontsize=15, weight="bold")
    save(f, "01_mark_M2", "m2_error_generator")

@fig
def m2_scenario_spaghetti():
    z = np.load(T / "m2/leonida/lpl_forecast.npz", allow_pickle=True)
    sims, track, land, tau = z["sims"] / 1000, z["track"] / 1000, z["land"] / 1000, z["tau"]
    f, a = plt.subplots(figsize=(8, 9))
    a.scatter(land[:, 0], land[:, 1], s=1, color="#d9d9d9", rasterized=True)
    for s in sims: a.plot(s[:, 0], s[:, 1], color=BLUE, alpha=0.25, lw=1)
    a.plot(track[:, 0], track[:, 1], color=INK, lw=3, marker="o", label="Official forecast track")
    a.plot([], [], color=BLUE, alpha=0.6, label=f"{len(sims)} sampled scenarios")
    for i in (0, 5, 7, 9):
        a.annotate(f"+{int(tau[i])} h", track[i], xytext=(10, 0), textcoords="offset points", fontsize=11, weight="bold")
    a.set_aspect("equal"); a.set_xlabel("km (projected)"); a.set_ylabel("km (projected)")
    a.set_title("Coherent track scenarios: Hurricane Ian, 72 h advisory"); a.legend(loc="lower left", fontsize=11)
    save(f, "01_mark_M2", "m2_track_scenarios_ian")

@fig
def m2_regional_totals():
    t = pd.read_csv(T / "m2/out/totals.csv")
    t = t[(t.model == "sim") & (t.lead == 48)].copy()
    names = pd.read_csv(T / "M3/results/m3_state_totals.csv")[["storm_id", "name"]].drop_duplicates().set_index("storm_id").name
    t["label"] = t.storm_id.map(names).fillna(t.storm_id)
    t = t.sort_values("actual"); y = np.arange(len(t))
    f, a = plt.subplots(figsize=(10, 0.55 * len(t) + 1.5))
    a.hlines(y, t.lo, t.hi, color=BLUE, lw=6, alpha=0.35, label="80% interval")
    a.plot(t["mean"], y, "|", color=BLUE, ms=18, mew=3, label="Forecast mean")
    a.plot(t.actual, y, "D", color=ORANGE, ms=9, mec="white", label="Actual")
    a.set_xscale("log"); a.set_yticks(y); a.set_yticklabels(t.label)
    a.set_xlabel("Total customer-hours out (summed over counties, log scale)")
    a.set_title(f"Regional totals at 48 h lead: {t.covered80.mean():.0%} of storms inside the 80% band")
    a.legend(loc="lower right", fontsize=11)
    save(f, "01_mark_M2", "m2_regional_totals_48h")

@fig
def m2_peak_timing():
    s = pd.read_csv(T / "m2/out/timing_summary.csv").set_index("lead").reindex(LEADS)
    f, a = plt.subplots(figsize=(9, 5)); x = np.arange(4); w = 0.36
    a.bar(x - w / 2, s.mae_model_h, w - 0.03, color=BLUE, label="Timing head (model)")
    a.bar(x + w / 2, s.mae_base_h, w - 0.03, color="#9c9c9c", label="Baseline: arrival + 6 h")
    for xi, v in zip(x - w / 2, s.mae_model_h): a.text(xi, v + 0.2, f"{v:.1f}", ha="center", fontsize=10)
    for xi, v in zip(x + w / 2, s.mae_base_h): a.text(xi, v + 0.2, f"{v:.1f}", ha="center", fontsize=10)
    a.set_xticks(x); a.set_xticklabels([f"{l} h" for l in LEADS]); a.set_ylabel("Mean abs. error of peak time (h)")
    a.set_xlabel("Lead time"); a.set_title("Peak-timing head: a negative result (simple rule wins)")
    a.legend(fontsize=11)
    save(f, "01_mark_M2", "m2_peak_timing_negative")

@fig
def m2_label_distribution():
    r = pd.read_parquet(T / "m2/out/rows.parquet")
    d = r.drop_duplicates(["storm_id", "fips"])
    f, a = plt.subplots(figsize=(9, 5))
    a.hist(d.y, bins=40, color=BLUE, edgecolor="white", linewidth=1.5)
    a.axvline(0.2, color=INK, ls="--", lw=1); a.text(0.21, a.get_ylim()[1] * 0.9, "severe ≥ 20%", fontsize=11)
    a.set_xlabel("Peak fraction of customers without power (county × storm)"); a.set_ylabel("County-storm pairs")
    a.set_title(f"Target is heavily zero-inflated and skewed (n = {len(d):,})")
    save(f, "01_mark_M2", "m2_target_distribution")

# ----------------------------------------------------------------- M3
@fig
def m3_metrics_by_lead():
    m = pd.read_csv(T / "M3/results/m3_metrics.csv")
    mods = ["sim", "qxgb", "joint", "joint_exp", "mean"]
    f, ax = plt.subplots(1, 3, figsize=(18, 5))
    for a, (k, t) in zip(ax, [("cov80", "80% coverage (target 0.80)"), ("crps", "CRPS (lower better)"), ("auc", "AUC (higher better)")]):
        for mod in mods:
            d = m[m.method == mod].set_index("lead").reindex(LEADS)
            if d[k].isna().all(): continue
            a.plot(LEADS, d[k], marker="o", color=MODEL[mod], label=NAME[mod], ls=":" if mod == "mean" else "-")
        if k == "cov80": a.axhline(0.8, color=INK, lw=1, ls="--")
        a.set_xlim(76, 8); a.set_xticks(LEADS); a.set_xlabel("Lead time (h)"); a.set_title(t)
    ax[0].legend(fontsize=10, loc="lower right")
    f.suptitle("Milestone 3: joint method = Cole's XGBoost centre + Mark's simulation spread", y=1.04, fontsize=16, weight="bold")
    save(f, "02_M3_joint", "m3_metrics_vs_lead")

@fig
def m3_coverage_vs_width():
    m = pd.read_csv(T / "M3/results/m3_metrics.csv").dropna(subset=["cov80", "width80"])
    f, a = plt.subplots(figsize=(8, 6))
    for mod in ["mean", "qxgb", "sim", "joint", "joint_exp"]:
        d = m[m.method == mod]
        a.plot(d.width80, d.cov80, "o-", color=MODEL[mod], label=NAME[mod], mec="white", mew=1.5, alpha=0.9)
        last = d[d.lead == 12].iloc[0]; a.annotate("12h", (last.width80, last.cov80), xytext=(6, -4), textcoords="offset points", fontsize=9, color=INK2)
    a.axhline(0.8, color=INK, ls="--", lw=1)
    a.set_xlabel("Average 80% interval width"); a.set_ylabel("80% coverage")
    a.set_title("Sharpness vs. calibration (each point = a lead time)"); a.legend(fontsize=10, loc="lower right")
    save(f, "02_M3_joint", "m3_coverage_vs_width")

@fig
def m3_per_storm():
    p = pd.read_csv(T / "M3/results/m3_per_storm_48h.csv").sort_values("n")
    y = np.arange(len(p)); f, ax = plt.subplots(1, 2, figsize=(14, 0.6 * len(p) + 2), sharey=True)
    for a, (pre, t) in zip(ax, [("crps", "CRPS per storm (lower better)"), ("cov", "80% coverage per storm")]):
        for k, (mod, col) in enumerate([("qxgb", ORANGE), ("sim", BLUE), ("joint", VIOLET)]):
            a.plot(p[f"{pre}_{mod}"], y + (k - 1) * 0.18, "o", color=col, ms=9, mec="white", label=NAME[mod])
        a.set_title(t)
    ax[1].axvline(0.8, color=INK, ls="--", lw=1)
    ax[0].set_yticks(y); ax[0].set_yticklabels([f"{s} ({yr}), n={n}" for s, yr, n in zip(p.storm, p.year, p.n)])
    ax[1].legend(fontsize=10, loc="lower left")
    f.suptitle("Holdout storms at 48 h lead", y=1.02, fontsize=15, weight="bold")
    save(f, "02_M3_joint", "m3_per_storm_48h")

@fig
def m3_state_totals():
    s = pd.read_csv(T / "M3/results/m3_state_totals.csv")
    meths = [m for m in ["sim", "joint"] if m in s.method.unique()]
    f, ax = plt.subplots(1, len(meths), figsize=(7 * len(meths), 6.5), sharey=True, squeeze=False)
    for a, mod in zip(ax[0], meths):
        d = s[(s.method == mod) & (s.lead == 48) & (s.actual > 0)]
        for cov, col, lab in [(True, BLUE, "actual inside 80% interval"), (False, RED, "outside")]:
            q = d[d.covered == cov]
            a.vlines(q.actual, q.lo, q.hi, color=col, alpha=0.35, lw=2)
            a.plot(q.actual, q.med, "o", color=col, ms=7, mec="white", label=f"{lab} ({len(q)})")
        lim = [max(1, d[["actual", "lo"]].min().min() * 0.5), d[["actual", "hi"]].max().max() * 2]
        a.plot(lim, lim, color=INK2, ls="--", lw=1); a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("Actual state total"); a.set_title(f"{NAME[mod]}: {d.covered.mean():.0%} covered"); a.legend(fontsize=10, loc="upper left")
    ax[0][0].set_ylabel("Forecast median (bars = 80% interval)")
    f.suptitle("Storm × state outage totals at 48 h lead", y=1.02, fontsize=15, weight="bold")
    save(f, "02_M3_joint", "m3_state_totals_48h")

@fig
def m3_paired_diffs():
    p = pd.read_csv(T / "M3/results/m3_paired_diffs.csv")
    p = p[p.minus.isin(["qxgb", "sim"]) & (p.joint == "joint") & p.metric.isin(["crps", "cov80", "auc"])]
    f, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for a, met in zip(ax, ["crps", "cov80", "auc"]):
        for k, (mn, col) in enumerate([("qxgb", ORANGE), ("sim", BLUE)]):
            d = p[(p.metric == met) & (p.minus == mn)].set_index("lead").reindex(LEADS)
            y = np.arange(4) + (k - 0.5) * 0.25
            a.hlines(y, d.lo, d.hi, color=col, lw=3); a.plot(d["diff"], y, "o", color=col, mec="white", ms=9, label=f"joint − {NAME[mn]}")
        a.axvline(0, color=INK, lw=1); a.set_yticks(range(4)); a.set_yticklabels([f"{l} h" for l in LEADS]); a.invert_yaxis()
        a.set_title({"crps": "Δ CRPS (neg. = joint better)", "cov80": "Δ 80% coverage", "auc": "Δ AUC"}[met])
    ax[0].legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, -0.42))
    f.suptitle("Paired storm bootstrap: joint method vs. each parent (95% CIs)", y=1.04, fontsize=15, weight="bold")
    save(f, "02_M3_joint", "m3_paired_bootstrap")

# ----------------------------------------------------------------- GTA 6 / Leonida
L = T / "m2/leonida"
@fig
def gta_maps():
    raw = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    if not raw: return
    for nm in ["leonida_community_2400.jpg", "leonida_hd.jpg"]:
        p = raw / nm
        if not p.exists(): continue
        im = Image.open(p).convert("RGB"); im.thumbnail((4000, 4000))
        d = OUT / "03_GTA6_Leonida/raw_game_data"; d.mkdir(parents=True, exist_ok=True)
        im.save(d / nm.replace(".jpg", "_poster.jpg"), quality=90); made.append(f"03_GTA6_Leonida/raw_game_data/{nm}")

@fig
def gta_region_landcover():
    m = pd.read_csv(L / "map_features.csv").set_index("region").reindex(REGIONS)
    cols = [("built-up_pct", "Built-up", "#7a7a7a"), ("forest_pct", "Forest", GREEN), ("open_pct", "Open / grass", YELLOW),
            ("wetland_pct", "Wetland", AQUA), ("sand_pct", "Sand / beach", "#e8c98a")]
    f, a = plt.subplots(figsize=(11, 5.5)); left = np.zeros(6)
    for c, lab, col in cols:
        a.barh(REGIONS, m[c], left=left, color=col, label=lab, edgecolor="white", linewidth=2); left += m[c].values
    a.invert_yaxis(); a.set_xlabel("% of region area (classified from the game map)"); a.set_xlim(0, 100)
    a.set_title("Leonida land cover by region, from the GTA 6 map")
    a.legend(ncol=5, fontsize=10, loc="upper left", bbox_to_anchor=(0, -0.13))
    for i, r in enumerate(REGIONS): a.text(101, i, f"{m.loc[r, 'area_km2']:.1f} km²", va="center", fontsize=10, color=INK2)
    save(f, "03_GTA6_Leonida", "leonida_landcover_by_region")

@fig
def gta_weather_vs_miami():
    w = json.load(open(L / "leonida_weather.json"))
    cats = [("C", "Clear / partly cloudy"), ("O", "Overcast"), ("R", "Rain / storm"), ("F", "Fog / haze")]
    x = np.arange(4); wd = 0.27
    series = [("game_share", "Leonida (GTA 6 footage)", RED), ("miami_all_year_share", "Real Miami, all year", BLUE),
              ("miami_november_share", "Real Miami, November", AQUA)]
    f, a = plt.subplots(figsize=(11, 5.5))
    for i, (k, lab, col) in enumerate(series):
        v = [w[k].get(c, 0) for c, _ in cats]; xs = x + (i - 1) * wd
        a.bar(xs, v, wd - 0.03, color=col, label=lab)
        for xi, vi in zip(xs, v): a.text(xi, vi + 0.01, f"{vi:.0%}", ha="center", fontsize=10)
    a.set_xticks(x); a.set_xticklabels([n for _, n in cats]); a.set_ylabel("Share of daylight outdoor time")
    a.set_title(f"Is it always sunny in Leonida? {w['n_daylight_outdoor']} hand-labelled daylight frames, {w['hours_of_play']} h of play")
    a.legend(fontsize=11); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save(f, "03_GTA6_Leonida", "leonida_weather_vs_miami")

@fig
def gta_weather_timeline():
    d = pd.read_csv(L / "leonida_weather_dense.csv"); h = pd.read_csv(L / "leonida_weather_log.csv")
    pal = {"C": YELLOW, "I": "#cfcfcf", "N": "#2b2f5a", "X": RED, "O": "#8fa3b8", "R": BLUE, "F": "#b7a7d9"}
    lab = {"C": "Clear day", "I": "Indoors / menu", "N": "Night", "X": "Other / cloudy", "O": "Overcast", "R": "Rain", "F": "Fog"}
    vids = d.video.unique()
    f, ax = plt.subplots(2 * len(vids), 1, figsize=(16, 1.4 * 2 * len(vids) + 1), sharex=True)
    for i, v in enumerate(vids):
        for j, (src, df, step, ttl) in enumerate([("CLIP (every 10 s)", d[d.video == v], 10, "pred"), ("Hand label (every 5 min)", h[h.video == v], 300, "code")]):
            a = ax[2 * i + j]
            a.bar(df.t_s / 3600, 1, width=step / 3600, color=[pal.get(c, "#999") for c in df[ttl]], align="edge", linewidth=0)
            a.set_yticks([]); a.set_ylabel(f"Run {i + 1}\n{src}", rotation=0, ha="right", va="center", fontsize=10); a.grid(False)
            for s in a.spines.values(): s.set_visible(False)
    ax[-1].set_xlabel("Hours into playthrough")
    handles = [plt.Rectangle((0, 0), 1, 1, color=pal[k]) for k in ["C", "O", "R", "F", "N", "I", "X"]]
    f.legend(handles, [lab[k] for k in ["C", "O", "R", "F", "N", "I", "X"]], ncol=7, loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=10)
    f.suptitle(f"GTA 6 weather timeline: {len(d):,} frames classified across two full playthroughs", fontsize=15, weight="bold")
    save(f, "03_GTA6_Leonida", "leonida_weather_timeline")

@fig
def gta_clip_confusion():
    w = json.load(open(L / "weather_ml.json"))
    cm = pd.DataFrame(w["probe"]["clip_probe"]["lovo_confusion"]).T  # rows = true
    order = ["C", "I", "N", "X"]; cm = cm.loc[order, order]; nm = ["Clear", "Indoors", "Night", "Other"]
    f, a = plt.subplots(figsize=(6.5, 5.5))
    norm = cm.div(cm.sum(1), axis=0)
    a.imshow(norm.values, cmap=SEQ, vmin=0, vmax=1); a.grid(False)
    for i in range(4):
        for j in range(4):
            a.text(j, i, f"{cm.values[i, j]}", ha="center", va="center", color="white" if norm.values[i, j] > 0.5 else INK, fontsize=13)
    a.set_xticks(range(4)); a.set_xticklabels(nm); a.set_yticks(range(4)); a.set_yticklabels(nm)
    a.set_xlabel("Predicted"); a.set_ylabel("Hand label")
    a.set_title(f"CLIP linear probe on game frames\naccuracy {w['probe']['clip_probe']['lovo_accuracy']:.0%}, κ = {w['probe']['clip_probe']['lovo_kappa']:.2f} (leave-one-video-out)", fontsize=13)
    save(f, "03_GTA6_Leonida", "leonida_clip_confusion")

@fig
def gta_storm_league():
    s = pd.read_csv(L / "storm_league.csv").sort_values("state_median", ascending=False).head(15).iloc[::-1]
    y = np.arange(len(s)); f, a = plt.subplots(figsize=(10, 7.5))
    a.hlines(y, s.state_lo, s.state_hi, color=RED, lw=6, alpha=0.3, label="80% interval")
    a.plot(s.state_median, y, "o", color=RED, ms=10, mec="white", label="Median forecast")
    a.set_yticks(y); a.set_yticklabels([f"{n} ({yr}) · {v:.0f} kt" for n, yr, v in zip(s.name, s.year, s.leonida_wind_kt)])
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); a.set_xlim(0, 1)
    a.set_xlabel("Share of Leonida customers without power"); a.legend(loc="lower right", fontsize=11)
    a.set_title("Storm league: real hurricanes replayed over Leonida (top 15 of 46)")
    save(f, "03_GTA6_Leonida", "leonida_storm_league")

@fig
def gta_offset_response():
    s = pd.read_csv(L / "synthetic_seasons_library.csv")
    f, a = plt.subplots(figsize=(10, 5.5))
    for _, g in s.groupby("storm_id"): a.plot(g.offset_km, g.state_median, color=BLUE, alpha=0.12, lw=1)
    med = s.groupby("offset_km").state_median.median(); q = s.groupby("offset_km").state_median.quantile([0.1, 0.9]).unstack()
    a.fill_between(med.index, q[0.1], q[0.9], color=BLUE, alpha=0.18, label="10-90% across storms")
    a.plot(med.index, med, color=INK, lw=3, label="Median of 46 storms")
    a.axvline(0, color=INK2, ls="--", lw=1); a.text(4, 0.95, "track over Leonida", fontsize=10, color=INK2)
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); a.set_ylim(0, 1)
    a.set_xlabel("Leonida's position across the storm track (km)   ← left of track | right of track →")
    a.set_ylabel("State outage share (median forecast)")
    a.set_title("Slide Leonida across every real storm track: 1,426 synthetic cases"); a.legend(fontsize=11, loc="upper right")
    save(f, "03_GTA6_Leonida", "leonida_offset_response")

@fig
def gta_return_period():
    z = np.load(L / "synthetic_seasons.npz"); st = np.sort(z["state"])[::-1]
    n = len(st); rp = (n + 1) / np.arange(1, n + 1)
    j = json.load(open(L / "synthetic_seasons.json"))["state_worst_of_year"]
    f, a = plt.subplots(figsize=(9.5, 5.5))
    a.plot(rp, st, color=RED, lw=2.5)
    for k, T_ in [("1_in_5", 5), ("1_in_10", 10), ("1_in_25", 25), ("1_in_100", 100)]:
        a.plot(T_, j[k], "o", color=RED, mec="white", ms=10); a.annotate(f"1-in-{T_}: {j[k]:.0%}", (T_, j[k]), xytext=(-10, 10), textcoords="offset points", ha="right", fontsize=11)
    a.set_xscale("log"); a.set_xlim(1, 2000); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); a.set_ylim(0, 1)
    a.set_xlabel("Return period (years)"); a.set_ylabel("Worst-storm state outage that year")
    a.set_title("20,000 synthetic Leonida hurricane seasons")
    save(f, "03_GTA6_Leonida", "leonida_return_period")

@fig
def gta_region_risk():
    j = json.load(open(L / "synthetic_seasons.json"))["regions"]
    v = pd.Series({r: j[r]["p_year_ge20"] for r in REGIONS}).sort_values()
    f, a = plt.subplots(figsize=(9, 4.8))
    a.barh(v.index, v.values, color=RED, height=0.6)
    for i, x in enumerate(v.values): a.text(x + 0.004, i, f"{x:.0%}", va="center", fontsize=11)
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); a.set_xlabel("Chance per year that ≥ 20% of customers lose power")
    a.set_title("Which Leonida region is most exposed?")
    save(f, "03_GTA6_Leonida", "leonida_region_annual_risk")

@fig
def gta_lpl_forecast():
    j = json.load(open(L / "lpl_forecast.json"))["leonida"]
    f, a = plt.subplots(figsize=(12, 5.5)); w = 0.2
    cols = {72: "#9cc3f0", 48: "#5d9fe8", 24: BLUE, 12: "#0d3f78"}
    for k, ld in enumerate(LEADS):
        r = j[str(ld)]["regions"]; x = np.arange(6) + (k - 1.5) * w
        med = [r[n]["median"] for n in REGIONS]; lo = [r[n]["lo"] for n in REGIONS]; hi = [r[n]["hi"] for n in REGIONS]
        a.vlines(x, lo, hi, color=cols[ld], lw=5, alpha=0.6); a.plot(x, med, "o", color=cols[ld], mec="white", ms=9, label=f"{ld} h before landfall")
    a.set_xticks(range(6)); a.set_xticklabels(REGIONS); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    a.set_ylabel("Customers out (median, 80% interval)")
    a.set_title("'Leonida Power & Light' outage forecast under Hurricane Ian's real advisories")
    a.legend(fontsize=11, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1)); a.set_ylim(0, 1.02)
    save(f, "03_GTA6_Leonida", "leonida_LPL_ian_forecast")

@fig
def gta_causal():
    j = json.load(open(L / "causal_sandbox.json")); e = j["estimates"]; tr = j["true_effect"]
    order = [("naive", "Naive comparison"), ("regression, region only", "Regression (region only)"), ("regression", "Regression adjustment"),
             ("ipw", "Inverse-prob. weighting"), ("aipw", "Doubly robust (AIPW)")]
    f, a = plt.subplots(figsize=(10, 4.8)); y = np.arange(len(order))[::-1]
    for yi, (k, lab) in zip(y, order):
        col = RED if abs(e[k]["error_vs_truth_pct"]) > 10 else GREEN
        a.hlines(yi, e[k]["lo"] * 100, e[k]["hi"] * 100, color=col, lw=4); a.plot(e[k]["estimate"] * 100, yi, "o", color=col, ms=11, mec="white")
        a.text(e[k]["hi"] * 100 + 0.08, yi, f"{e[k]['error_vs_truth_pct']:+.0f}% vs truth", va="center", fontsize=11)
    a.axvline(tr * 100, color=INK, lw=2, ls="--"); a.text(tr * 100 + 0.05, -0.75, "true effect", ha="left", fontsize=11); a.set_ylim(-1, len(order) - 0.5)
    a.set_yticks(y); a.set_yticklabels([l for _, l in order]); a.set_xlabel("Estimated effect of grid hardening (pp of customers out)")
    a.set_title("Causal sandbox: we set the truth, then test the estimators"); a.set_xlim(-7.5, -3)
    save(f, "03_GTA6_Leonida", "leonida_causal_sandbox")

@fig
def gta_map_vs_borrowed():
    m = pd.read_csv(L / "map_vs_borrowed.csv")
    cases = m.case.unique(); f, ax = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 5), sharey=True)
    for a, c in zip(np.atleast_1d(ax), cases):
        d = m[m.case == c].set_index("features")
        for i, r in enumerate(REGIONS):
            b, mp = d.loc["borrowed", r], d.loc["map", r]
            a.plot([b, mp], [i, i], color="#bdbdbd", lw=2); a.plot(b, i, "o", color=ORANGE, ms=9, mec="white"); a.plot(mp, i, "o", color=BLUE, ms=9, mec="white")
        a.set_title(c, fontsize=13); a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[0].set_yticks(range(6)); ax[0].set_yticklabels(REGIONS); ax[0].invert_yaxis()
    ax[0].plot([], [], "o", color=ORANGE, label="Features borrowed from real county"); ax[0].plot([], [], "o", color=BLUE, label="Features read off the game map")
    f.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=11)
    f.suptitle("Does reading land cover off the GTA map change the forecast? Barely.", y=1.03, fontsize=15, weight="bold")
    save(f, "03_GTA6_Leonida", "leonida_map_vs_borrowed")

@fig
def gta_hurricane_bound():
    j = json.load(open(L / "hurricane_bound.json")); miami = j["miami_rate_per_day"] * 365
    rows = [("Real Miami\n(climatology)", miami, BLUE)] + [(k.replace(" (unconfirmed)", "\n(144-min day)"), v["upper_per_year"], RED) for k, v in j["cases"].items()]
    f, a = plt.subplots(figsize=(9, 5))
    a.bar([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows], width=0.55)
    for i, r in enumerate(rows): a.text(i, r[1] * 1.2, (f"{r[1]:.0f} / yr" if r[1] >= 1 else f"{r[1]:.2f} / yr"), ha="center", fontsize=12)
    a.set_yscale("log"); a.set_ylim(0.05, 1000); a.set_ylabel("Hurricanes per (in-game) year")
    a.set_title(f"Zero hurricanes in {j['hours_of_play']} h of play: rule-of-three upper bound")
    save(f, "03_GTA6_Leonida", "leonida_hurricane_rate_bound")

@fig
def gta_maryland_launch():
    d = json.load(open(L / "find_connection.json"))["maryland"]; daily = pd.DataFrame(d["daily"]).T
    daily.index = pd.to_datetime(daily.index); launch = pd.Timestamp("2026-11-19")
    f, a = plt.subplots(figsize=(11, 5))
    cols = [RED if i == launch else "#9cc3f0" for i in daily.index]
    a.bar(daily.index, daily["max"], color=cols, width=0.8)
    a.annotate(f"GTA 6 launch day\npeak {d['peak_customers']:,} out at 5:16 am", (launch, d["peak_customers"]), xytext=(-170, -10),
               textcoords="offset points", fontsize=11, arrowprops=dict(arrowstyle="->", color=INK))
    a.set_ylabel("Max customers out (Maryland, daily)"); a.set_title("Did GTA 6 break the grid? Maryland outages around launch")
    f.autofmt_xdate()
    save(f, "03_GTA6_Leonida", "gta6_launch_maryland_outages")

@fig
def gta_demand_launch():
    g = json.load(open(L / "grid_launch.json"))["results"]
    rows = [(k, v["all day"]) for k, v in g.items() if "all day" in v]
    f, a = plt.subplots(figsize=(10, 4.5)); y = np.arange(len(rows))[::-1]
    for yi, (k, v) in zip(y, rows):
        a.hlines(yi, v["placebo_mean_pct"] - 2 * v["placebo_sd_pct"], v["placebo_mean_pct"] + 2 * v["placebo_sd_pct"], color="#bdbdbd", lw=8)
        a.plot(v["launch_err_pct"], yi, "D", color=RED, ms=11, mec="white")
    a.set_yticks(y); a.set_yticklabels([k for k, _ in rows]); a.set_xlabel("Demand above day-ahead forecast (%)")
    a.plot([], [], "D", color=RED, label="Launch day (2026-11-19)"); a.plot([], [], color="#bdbdbd", lw=8, label="Normal days (±2 SD)")
    a.legend(fontsize=11, loc="lower right"); a.set_title("EIA-930 electricity demand on GTA 6 launch day: no detectable effect")
    save(f, "03_GTA6_Leonida", "gta6_launch_grid_demand")

# copy the pre-made Leonida npz wind ensemble as violin
@fig
def gta_wind_ensemble():
    z = np.load(L / "leonida_wind.npz", allow_pickle=True)
    f, ax = plt.subplots(1, 4, figsize=(18, 4.8), sharey=True)
    for a, ld in zip(ax, LEADS):
        w = z[f"lead{ld}"][:, :6]
        parts = a.violinplot([w[:, i] for i in range(6)], showmedians=True, widths=0.8)
        for b in parts["bodies"]: b.set_facecolor(BLUE); b.set_alpha(0.45)
        for k in ("cbars", "cmins", "cmaxes", "cmedians"): parts[k].set_color(INK); parts[k].set_linewidth(1)
        a.axhline(64, color=RED, ls="--", lw=1); a.set_title(f"{ld} h before landfall"); a.set_xticks(range(1, 7)); a.set_xticklabels(REGIONS, rotation=40, ha="right")
    ax[0].set_ylabel("Peak wind across scenarios (kt)"); ax[0].text(0.6, 66, "hurricane force", color=RED, fontsize=10)
    f.suptitle("Ian over Leonida: scenario spread in peak wind tightens as landfall nears", y=1.04, fontsize=15, weight="bold")
    save(f, "03_GTA6_Leonida", "leonida_wind_ensemble")

print(f"made {len(made)} figures"); print("\n".join(made))
