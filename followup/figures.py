"""Figures for the follow-up analyses (matplotlib only; reads the result tables, computes nothing).
    .venv/bin/python followup/figures.py [name ...] -> followup/figures/*.png"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
R, OUT = HERE / "results", HERE / "figures"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GREY, LIGHT = "#2a78d6", "#eb6834", "#1baf7a", "#a9a8a2", "#9cc3f0"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "font.family": "Times New Roman", "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.7, "axes.axisbelow": True, "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
                     "ytick.labelcolor": INK, "text.color": INK, "font.size": 11, "axes.titlesize": 12.5, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
FIGS = {}


def fig(fn):
    FIGS[fn.__name__] = fn
    return fn


def save(f, name):
    f.savefig(OUT / f"{name}.png")
    plt.close(f)
    print("wrote", name)


def interval(ax, y, v, lo, hi, color, label=None, fmt="{:+.1f}"):
    ax.plot([lo, hi], [y, y], color=color, lw=2.2, solid_capstyle="butt", zorder=3)
    ax.plot(v, y, "o", color=color, ms=6.5, zorder=4, label=label)


@fig
def ablation_groups():
    a = pd.read_csv(R / "ablation_groups.csv")
    g = pd.read_csv(R / "attribution_groups.csv").set_index("group")
    d = a[(a.kind == "drop") & a.group.isin(g.index)].set_index("group")
    al = a[a.kind == "alone"].set_index("group")
    order = d.d_removed_w.sort_values(ascending=False).index
    f, ax = plt.subplots(1, 4, figsize=(13.2, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    y = np.arange(len(order))
    for i, k in enumerate(order):
        interval(ax[0], i, d.d_removed_w[k], d.d_removed_w_lo[k], d.d_removed_w_hi[k], BLUE)
        interval(ax[1], i, d.d_hit_w[k], d.d_hit_w_lo[k], d.d_hit_w_hi[k], BLUE)
    ax[0].axvline(0, color=INK2, lw=0.8); ax[1].axvline(0, color=INK2, lw=0.8)
    ax[0].set_title("Group removed, model retrained:\nchange in error removed (points)")
    ax[1].set_title("Group removed, model retrained:\nchange in hit rate (points)")
    ax[2].barh(y, [-g.perm_removed_loss[k] for k in order], color=LIGHT, height=0.62)
    ax[2].set_title("Group shuffled, model kept:\nchange in error removed (points)")
    if len(al):
        ax[3].barh(y, [al.hit_w.get(k, np.nan) for k in order], color=GREY, height=0.62)
        for i, k in enumerate(order):
            v = al.hit_w.get(k, np.nan)
            if np.isfinite(v):
                ax[3].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9.5, color=INK2)
        ax[3].axvline(8.7, color=INK2, lw=0.9, ls="--")
        ax[3].text(9.5, len(order) - 0.35, "random picks 8.7%", fontsize=8.5, color=INK2, va="center")
        ax[3].set_xlim(0, 60)
    ax[3].set_title("Group alone, model retrained:\nhit rate (%)")
    ax[0].set_yticks(y); ax[0].set_yticklabels(order); ax[0].invert_yaxis()
    for a_ in ax:
        a_.grid(axis="y", visible=False)
    save(f, "ablation_groups")


@fig
def attribution_inputs():
    a = pd.read_csv(R / "attribution_inputs.csv").head(25)
    groups = list(dict.fromkeys(pd.read_csv(R / "attribution_groups.csv").group))
    cmap = dict(zip(groups, plt.cm.tab20(np.linspace(0, 1, len(groups)))))
    f, ax = plt.subplots(1, 2, figsize=(11, 6.2), sharey=True, gridspec_kw={"wspace": 0.06})
    y = np.arange(len(a))
    ax[0].barh(y, a.shap_share, color=[cmap[g] for g in a.group], height=0.7)
    ax[0].set_title("Share of all SHAP contributions (%)")
    ax[1].barh(y, a.perm_removed_loss, xerr=a.perm_removed_sd, color=[cmap[g] for g in a.group], height=0.7, error_kw=dict(ecolor=INK2, lw=0.8))
    ax[1].set_title("Error removed lost when the input is shuffled (points)")
    ax[0].set_yticks(y); ax[0].set_yticklabels([f"{c}  {'↑' if s > 0.3 else '↓' if s < -0.3 else '·'}" for c, s in zip(a.input, a.shap_direction)], fontsize=9.5)
    ax[0].invert_yaxis()
    ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=cmap[g]) for g in groups if g in set(a.group)], labels=[g for g in groups if g in set(a.group)],
                 loc="lower right", fontsize=9)
    for a_ in ax:
        a_.grid(axis="y", visible=False)
    save(f, "attribution_inputs")


@fig
def terrain_correlations():
    t = pd.read_csv(R / "correlations_terrain.csv")
    t = t[t.input.str.startswith("u_")].reset_index(drop=True)
    f, ax = plt.subplots(1, 3, figsize=(12.4, 3.9), sharey=True, gridspec_kw={"wspace": 0.07})
    for j, (col, title) in enumerate((("pooled", "All pairs pooled"), ("within", "Within each storm"), ("partial", "Same storm and same wind exposure"))):
        for i, r in t.iterrows():
            if np.isfinite(r[col]):
                interval(ax[j], i, r[col], r[f"{col}_lo"], r[f"{col}_hi"], BLUE if r[f"{col}_lo"] > 0 or r[f"{col}_hi"] < 0 else GREY)
        ax[j].axvline(0, color=INK2, lw=0.8)
        ax[j].set_title(title)
        ax[j].set_xlabel("Rank correlation with the share of customers out")
        ax[j].grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(t))); ax[0].set_yticklabels([f"{l} ({100 * m:.1f}% of land)" if m >= 0.001 else f"{l} (under 0.1% of land)" if "height" not in i_ else l for l, m, i_ in zip(t.label, t.mean_share, t.input)])
    ax[0].invert_yaxis()
    save(f, "terrain_correlations")


@fig
def terrain_by_wind():
    t = pd.read_csv(R / "terrain_by_wind.csv")
    t = t[t.input.str.startswith("u_")]
    zones = ["outside the 39 mph zone", "39 to 58 mph zone", "inside the 58 mph zone"]
    labs = list(dict.fromkeys(t.label))
    f, ax = plt.subplots(figsize=(8.6, 4.2))
    for k, (z, c) in enumerate(zip(zones, (GREY, LIGHT, BLUE))):
        q = t[t.zone == z].set_index("label")
        for i, l in enumerate(labs):
            if l in q.index:
                interval(ax, i + (k - 1) * 0.24, q.within[l], q.lo[l], q.hi[l], c, label=z if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Within-storm rank correlation with the share of customers out")
    ax.set_title("Terrain and outages, by how strong the wind really was")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9.5)
    save(f, "terrain_by_wind")


@fig
def terrain_ablation():
    t = pd.read_csv(R / "ablation_terrain.csv")
    f, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"wspace": 0.75})
    a = t[t.kind.isin(["add one", "all types"])].reset_index(drop=True)
    for i, r in a.iterrows():
        interval(ax[0], i, r.vs_no_land_removed_w, r.vs_no_land_removed_w_lo, r.vs_no_land_removed_w_hi, BLUE if r.kind == "add one" else ORANGE)
    ax[0].axvline(0, color=INK2, lw=0.8); ax[0].set_yticks(range(len(a))); ax[0].set_yticklabels([w.split(" (instead")[0] for w in a.what]); ax[0].invert_yaxis()
    ax[0].set_title("One terrain type added to the model\nwithout land measures: error removed (points)")
    b = t[t.kind == "drop one"].reset_index(drop=True)
    for i, r in b.iterrows():
        interval(ax[1], i, r.vs_final_removed_w, r.vs_final_removed_w_lo, r.vs_final_removed_w_hi, BLUE)
    ax[1].axvline(0, color=INK2, lw=0.8); ax[1].set_yticks(range(len(b))); ax[1].set_yticklabels(b.what); ax[1].invert_yaxis()
    ax[1].set_title("One of the nine land measures removed\nfrom the final model: error removed (points)")
    for a_ in ax:
        a_.grid(axis="y", visible=False)
    save(f, "terrain_ablation")


@fig
def shap_terrain():
    s = pd.read_parquet(HERE / "data/shap.parquet")
    q = pd.read_parquet(HERE / "data/shap_inputs.parquet")
    cols = [("land_u_built_near_tree", "Share of built-up land within 30 m of trees"), ("land_u_tree_frac", "Share of land under trees"),
            ("land_u_tall_frac", "Share of land under trees over 10 m"), ("ge_gust_max9", "Gust forecast (m/s)")]
    f, axes = plt.subplots(1, 4, figsize=(14, 3.4), gridspec_kw={"wspace": 0.28})
    windy = q.ge_gust_max9 >= q.ge_gust_max9.quantile(0.75)
    for ax, (c, lab) in zip(axes, cols):
        for m, col, l in ((~windy, GREY, "calmer three quarters"), (windy, BLUE, "windiest quarter (gust forecast)")):
            x, v = q[c][m], s[c][m]
            ax.scatter(x, v, s=2, color=col, alpha=0.15, rasterized=True)
            b = pd.qcut(x, 12, duplicates="drop")
            g = v.groupby(b, observed=True).mean()
            ax.plot([i.mid for i in g.index], g.to_numpy(), color=col, lw=2.2, label=l)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xlabel(lab); ax.set_title("")
        lo, hi = np.percentile(s[c], [0.5, 99.5]); ax.set_ylim(lo - 0.02, hi + 0.02)
    axes[0].set_ylabel("Contribution to the forecast (log-odds)")
    axes[0].legend(fontsize=8.5, loc="upper left")
    save(f, "shap_terrain")


@fig
def simple_models():
    t = pd.read_csv(R / "simple_models.csv")
    f, ax = plt.subplots(figsize=(8.4, 4.6))
    col = [BLUE if "Full" in m else AQUA if "Weather and county" in m else GREY if "tree" in m.lower() and "Linear" not in m or "Rule" in m else LIGHT for m in t.model]
    y = np.arange(len(t))
    ax.barh(y, t.error_removed, color=col, height=0.66)
    for i, r in t.iterrows():
        ax.text(r.error_removed + 0.6, i, f"{r.error_removed:.1f}%   hit {r.hit_rate:.0f}%", va="center", fontsize=9.5, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(t.model); ax.invert_yaxis(); ax.set_xlim(0, 88); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Error removed on held-out storms (%)")
    save(f, "simple_models")


@fig
def unified():
    x = pd.read_csv(R / "unified_xgb.csv")
    x = x[~x.model.str.contains("Straight-line|single forecast path|Weather \\+ county")]
    x = x.assign(family="Boosted trees", lo=x.d_removed_w_lo, hi=x.d_removed_w_hi)[["model", "family", "removed_w", "hit_w"]]
    n = pd.read_csv(R / "unified_nn_scored.csv").rename(columns={"error_removed": "removed_w", "hit_rate": "hit_w"}).assign(family="Neural network")
    t = pd.concat([x, n[["model", "family", "removed_w", "hit_w"]]], ignore_index=True)
    kind = ["two" if "wo-stage" in m else "uni" if "nified" in m else "wx" for m in t.model]
    t["kind"] = kind
    t = t.sort_values(["family", "kind", "removed_w"], key=lambda c: c.map({"wx": 0, "uni": 1, "two": 2}) if c.name == "kind" else c).reset_index(drop=True)
    col = {"wx": GREY, "uni": ORANGE, "two": BLUE}
    f, ax = plt.subplots(1, 2, figsize=(11.5, 0.38 * len(t) + 1.3), sharey=True, gridspec_kw={"wspace": 0.05})
    for a_, c, lim in ((ax[0], "removed_w", (55, 72)), (ax[1], "hit_w", (50, 76))):
        a_.barh(range(len(t)), t[c], color=[col[k] for k in t.kind], height=0.66)
        for i, v in enumerate(t[c]):
            a_.text(v + 0.25, i, f"{v:.1f}", va="center", fontsize=9.5, color=INK2)
        a_.set_xlim(*lim); a_.grid(axis="y", visible=False)
    ax[0].set_yticks(range(len(t))); ax[0].set_yticklabels(t.model); ax[0].invert_yaxis()
    ax[0].set_title("Error removed (%)"); ax[1].set_title("Hit rate (%)")
    ax[1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in ("wx", "uni", "two")],
                 labels=["no storm information", "unified: satellite straight to outage", "two-stage: storm forecast, then outage"], loc="upper center", bbox_to_anchor=(-0.05, -0.07), ncol=3, fontsize=10)
    save(f, "unified")


@fig
def policy():
    c = pd.read_csv(R / "policy_coverage_curve.csv")
    a = pd.read_csv(R / "policy_allocation.csv").dropna(subset=["crews_in_wrong_county_pct"])
    r = pd.read_csv(R / "policy_reliability.csv")
    L = pd.read_csv(R / "policy_leads.csv")
    col = {"StormSight": BLUE, "NOAA-fed model": ORANGE, "Weather and county data only": AQUA, "Gust forecast alone (ranking)": GREY,
           "Customers only (largest counties first)": "#d0cfc8", "Perfect foresight": INK}
    f, ax = plt.subplots(1, 4, figsize=(15.5, 3.7), gridspec_kw={"wspace": 0.33, "width_ratios": [1.15, 1, 1, 1]})
    for m, q in c.groupby("model", sort=False):
        ax[0].plot(q.counties_staged_pct, q.customers_out_covered_pct, color=col[m], lw=2.2 if m == "StormSight" else 1.5, ls=":" if m == "Perfect foresight" else "-",
                   label=m.replace(" (ranking)", "").replace(" (largest counties first)", ""), zorder=5 if m == "StormSight" else 3)
    ax[0].set_xlabel("Counties in the storm's footprint that are staged (%)"); ax[0].set_ylabel("Customers who lost power\nthat live in those counties (%)")
    ax[0].set_title("(a) Coverage"); ax[0].legend(fontsize=7.8, loc="lower right"); ax[0].set_xlim(0, 50); ax[0].set_ylim(0, 100)
    a = a.iloc[::-1].reset_index(drop=True)
    for i, q in a.iterrows():
        ax[1].barh(i, q.crews_in_wrong_county_pct, color=col[q.model], height=0.62)
        ax[1].plot([q.lo, q.hi], [i, i], color=INK, lw=1.1)
        ax[1].text(q.hi + 1, i, f"{q.crews_in_wrong_county_pct:.0f}%", va="center", fontsize=9, color=INK2)
    ax[1].set_yticks(range(len(a))); ax[1].set_yticklabels([m.replace(" (ranking)", "").replace(" (largest counties first)", "").replace(" and county data", "") for m in a.model], fontsize=9)
    ax[1].set_xlim(0, 64); ax[1].grid(axis="y", visible=False); ax[1].set_xlabel("Crews placed in the wrong county (%)"); ax[1].set_title("(b) Allocation")
    q = r[r.model == "StormSight"]
    ax[2].plot([0, 80], [0, 80], color=AXIS, lw=1)
    ax[2].errorbar(q.mean_forecast_pct, q.mean_real_pct, yerr=[q.mean_real_pct - q.real_lo, q.real_hi - q.mean_real_pct], fmt="o-", color=BLUE, ms=5, lw=1.6, capsize=2)
    ax[2].set_xlabel("Forecast share without power (%)"); ax[2].set_ylabel("Real share without power (%)"); ax[2].set_title("(c) Reliability of the level")
    for m, q in L.groupby("model", sort=False):
        ax[3].plot(q.lead_h, q.covered_by_top_tenth_pct, "o-", color=col[m], lw=2 if m == "StormSight" else 1.4, ms=4.5, label=m)
    ax[3].set_xlabel("Hours before landfall"); ax[3].set_ylabel("Coverage with a tenth of counties (%)"); ax[3].set_title("(d) Earlier forecasts")
    ax[3].set_xticks([6, 12, 24, 36, 48]); ax[3].set_ylim(45, 65); ax[3].invert_xaxis()
    save(f, "policy")


if __name__ == "__main__":
    for n in sys.argv[1:] or FIGS:
        try:
            FIGS[n]()
        except FileNotFoundError as e:
            print("skipped", n, "(missing", Path(str(e.filename)).name + ")")
