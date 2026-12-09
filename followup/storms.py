"""Professor's item 3: pictures of every storm, a summary of each, and what separates storms with comparable inputs.

    .venv/bin/python followup/storms.py [satellite] [maps] [summary] [comparable]     (no argument = all four)

Reads followup/data/table.parquet and headline_pred.parquet (written by export_table.py). No model is trained here.
Outputs:
    figures/storm_grid_satellite.png        infrared picture of each storm at the forecast time
    figures/storm_grid_maps_<n>.png         what happened beside the StormSight forecast, every storm
    results/storm_summary.csv / .md         one row and one sentence per storm
    results/comparable_storms.csv / .md     pairs of storms with close wind inputs and different outages
    results/storm_level.csv                 storm-level inputs and outcomes
    figures/comparable_storms.png           storm-level predicted vs actual, and outage against wind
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
ROOT = HERE.parent
FIG, RES = HERE / "figures", HERE / "results"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a9a8a2"
LAND, LAND_EDGE = "#efeee9", "#c9c8c0"
HEAT = LinearSegmentedColormap.from_list("heat", ["#fdf3ee", "#f9cdb9", "#f09e7c", "#e06a3c", "#b8431c", "#7a2608"])
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "font.family": "Times New Roman",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "text.color": INK,
    "font.size": 11, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.06})
KT_MPH = 1.15078
MODELS = {"stormsight": "StormSight", "noaa_fed": "NOAA-fed", "weather": "Weather only"}


def load():
    d = pd.read_parquet(HERE / "data/table.parquet")
    p = pd.read_parquet(HERE / "data/headline_pred.parquet")
    assert (d.storm_id.values == p.storm_id.values).all() and (d.fips.values == p.fips.values).all()
    for c in ("weather", "stormsight", "stormsight_no_land", "noaa_fed", "single_path"):
        d[c] = p[c].to_numpy()
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet",
                         columns=["storm_id", "fips", "customers", "state", "landfall_time", "landfall_vmax_kt", "lifetime_vmax_kt"])
    d = d.merge(mt, on=["storm_id", "fips"], how="left", validate="one_to_one")
    assert d.customers.notna().all()
    return d


def storms(d):
    s = d.groupby("storm_id").agg(name=("name", "first"), year=("year", "first"), t0=("own_t0", "first"),
                                  h_before=("own_h_before_landfall", "first"), landfall=("landfall_time", "first"),
                                  landfall_kt=("landfall_vmax_kt", "first")).reset_index()
    return s.sort_values("landfall").reset_index(drop=True)


def hurdat():
    sys.path.insert(0, str(ROOT / "satellite"))
    from common import hurdat as h
    return h()


def counties():
    import geopandas as gpd
    c = gpd.read_file(f"zip://{ROOT / 'data/raw/census/cb_2021_us_county_500k.zip'}")
    c = c[~c.STATEFP.isin(["02", "15", "60", "66", "69", "72", "78"])].to_crs(4326)
    return c[["GEOID", "STATEFP", "geometry"]], c.dissolve("STATEFP")


def bare(ax):
    ax.set_xticks([]), ax.set_yticks([]), ax.set_xlabel(""), ax.set_ylabel(""), ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------ 1. satellite grid

def satellite(d):
    s = storms(d)
    ncol = 8
    nrow = int(np.ceil(len(s) / ncol))
    f, axes = plt.subplots(nrow, ncol, figsize=(ncol * 1.62, nrow * 1.9), gridspec_kw={"wspace": 0.04, "hspace": 0.2})
    missing = []
    for ax, r in zip(axes.ravel(), s.itertuples()):
        fp = ROOT / f"data/satellite/crops/{r.storm_id}_{r.t0:%Y%m%d%H}.npz"
        if fp.exists():
            ir = np.load(fp)["ir"].astype(float)
            k = np.where(ir == 0, np.nan, 180 + 0.5 * ir)
            ax.imshow(k, cmap="gray_r", vmin=195, vmax=300, origin="lower", interpolation="bilinear")   # cold cloud tops are white
        else:
            missing.append(r.storm_id)
            ax.text(0.5, 0.5, "no picture", ha="center", va="center", transform=ax.transAxes, color=INK2)
        ax.set_title(f"{r.name.title()} {r.year}\n{r.landfall_kt * KT_MPH:.0f} mph, {r.h_before:.0f} h before", fontsize=9.5, pad=3, linespacing=1.05)
        bare(ax)
    for ax in axes.ravel()[len(s):]:
        ax.axis("off")
    f.savefig(FIG / "storm_grid_satellite.png")
    plt.close(f)
    print("wrote storm_grid_satellite.png; missing pictures:", missing)


# ------------------------------------------------------------------ 2. maps of every storm

def maps(d, per_page=12, ncol=4):
    s = storms(d)
    cty, states = counties()
    h = hurdat()
    pts = pd.read_pickle(ROOT / "homemade/data/points_pictures_global_unet.pkl")
    cen = cty.set_index("GEOID").geometry.bounds
    pages = [s.iloc[i:i + per_page] for i in range(0, len(s), per_page)]
    for n, page in enumerate(pages, 1):
        nrow = int(np.ceil(len(page) / ncol))
        f = plt.figure(figsize=(ncol * 3.5, nrow * 1.98 + 0.75))
        outer = f.add_gridspec(nrow, ncol, wspace=0.07, hspace=0.16, top=0.955, bottom=0.1, left=0.01, right=0.99)
        for i, r in enumerate(page.itertuples()):
            g = d[d.storm_id == r.storm_id]
            b = cen.loc[g.fips]
            E = [b.minx.min(), b.maxx.max(), b.miny.min(), b.maxy.max()]
            # one square-ish window per storm, padded
            cx, cy, k = (E[0] + E[1]) / 2, (E[2] + E[3]) / 2, np.cos(np.radians((E[2] + E[3]) / 2))
            half = max((E[1] - E[0]) * k, E[3] - E[2]) / 2 * 1.08 + 0.3
            E = (cx - half / k, cx + half / k, cy - half, cy + half)
            inner = outer[i // ncol, i % ncol].subgridspec(1, 2, wspace=0.03)
            tr = h[h.storm_id == r.storm_id].sort_values("time")
            own = pts[r.storm_id]
            shp = cty.merge(g[["fips", "y", "stormsight"]], left_on="GEOID", right_on="fips")
            for j, (col, lab) in enumerate((("y", "Actual"), ("stormsight", "StormSight"))):
                ax = f.add_subplot(inner[j])
                states.plot(ax=ax, color=LAND, edgecolor=LAND_EDGE, linewidth=0.5, zorder=0)
                shp.plot(ax=ax, column=col, cmap=HEAT, vmin=0, vmax=0.8, edgecolor="white", linewidth=0.08, zorder=1)
                if j == 0:
                    ax.plot(tr.lon, tr.lat, color=INK, lw=1.1, zorder=4)
                else:
                    ax.plot(own["lon"], own["lat"], color=BLUE, lw=1.3, zorder=4)
                ax.set_xlim(E[0], E[1]), ax.set_ylim(E[2], E[3]), ax.set_aspect(1 / k)
                bare(ax)
                ax.text(0.03, 0.03, lab, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))
                if j == 0:
                    ax.set_title(f"{r.name.title()} {r.year}", fontsize=11.5, fontweight="bold", loc="left", pad=3)
                else:
                    mae = 100 * np.average(np.abs(g.stormsight - g.y), weights=g.w)
                    ax.set_title(f"error {mae:.1f} per 100", fontsize=9.5, color=INK2, loc="right", pad=3)
        cax = f.add_axes([0.25, 0.05, 0.36, 0.014])
        cb = f.colorbar(plt.cm.ScalarMappable(cmap=HEAT, norm=plt.Normalize(0, 80)), cax=cax, orientation="horizontal")
        cb.set_label("Share of customers without power at the worst moment (%)", fontsize=10)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=9)
        f.lines.extend([plt.Line2D([0.68, 0.71], [0.057, 0.057], color=INK, lw=1.4, transform=f.transFigure),
                        plt.Line2D([0.80, 0.83], [0.057, 0.057], color=BLUE, lw=1.6, transform=f.transFigure)])
        f.text(0.715, 0.057, "real path", va="center", fontsize=10)
        f.text(0.835, 0.057, "StormSight forecast path", va="center", fontsize=10)
        f.savefig(FIG / f"storm_grid_maps_{n}.png", bbox_inches=None)
        plt.close(f)
        print(f"wrote storm_grid_maps_{n}.png ({len(page)} storms)")


# ------------------------------------------------------------------ 3. one row and one sentence per storm

def wmae(g, col):
    return 100 * np.average(np.abs(g[col] - g.y), weights=g.w)


def summary(d):
    k = int((d.y > 0.2).sum())
    top = np.zeros(len(d), bool)
    top[np.argsort(-d.stormsight.to_numpy(), kind="stable")[:k]] = True          # the pooled top-K behind the hit rate
    d = d.assign(top=top, sev=d.y > 0.2)
    rows = []
    for r in storms(d).itertuples():
        g = d[d.storm_id == r.storm_id]
        e = {m: wmae(g, m) for m in MODELS}
        e0 = wmae(g, "naive")
        row = dict(storm_id=r.storm_id, name=r.name.title(), year=r.year, landfall=f"{r.landfall:%Y-%m-%d}",
                   forecast_h_before_landfall=round(r.h_before, 1), landfall_wind_mph=round(r.landfall_kt * KT_MPH),
                   counties=len(g), customers=int(g.customers.sum()),
                   customers_out_true=int((g.y * g.customers).sum()), customers_out_stormsight=int((g.stormsight * g.customers).sum()),
                   customers_out_noaa_fed=int((g.noaa_fed * g.customers).sum()),
                   counties_over_20pct=int(g.sev.sum()), flagged_by_stormsight=int(g.top.sum()), caught_by_stormsight=int((g.top & g.sev).sum()),
                   err_stormsight=e["stormsight"], err_noaa_fed=e["noaa_fed"], err_weather=e["weather"], err_simple_guess=e0,
                   error_removed_stormsight=100 * (1 - e["stormsight"] / e0), error_removed_noaa_fed=100 * (1 - e["noaa_fed"] / e0),
                   rank_corr_stormsight=g.stormsight.corr(g.y, method="spearman") if g.y.nunique() > 1 else np.nan,
                   best=MODELS[min(e, key=e.get)])
        rows.append(row)
    s = pd.DataFrame(rows)
    s["sentence"] = [sentence(r) for r in s.itertuples()]
    s.round(2).to_csv(RES / "storm_summary.csv", index=False)
    fm = lambda v: f"{v / 1e6:.2f} M" if v >= 1e6 else f"{v / 1e3:.0f} k"
    L = ["# Every storm: what happened and what StormSight forecast", "",
         "Forecasts made about half a day before landfall, each by models trained on the other 45 storms. "
         "Error = density-weighted mean absolute error in customers per 100. \"Caught\" = counties above 20% that are in "
         "StormSight's pooled top list (the list behind the hit rate).", "",
         "| Storm | Landfall | Wind (mph) | Counties | Customers out: true / StormSight / NOAA-fed | Over 20%: true / caught | Error: StormSight / NOAA-fed / weather | Rank corr. | Best |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        L.append(f"| {r.name} {r.year} | {r.landfall} | {r.landfall_wind_mph} | {r.counties} | {fm(r.customers_out_true)} / {fm(r.customers_out_stormsight)} / "
                 f"{fm(r.customers_out_noaa_fed)} | {r.counties_over_20pct} / {r.caught_by_stormsight} | {r.err_stormsight:.1f} / {r.err_noaa_fed:.1f} / "
                 f"{r.err_weather:.1f} | {r.rank_corr_stormsight:.2f} | {r.best} |")
    L += ["", "## One sentence per storm", ""] + [f"- **{r.name} {r.year}.** {r.sentence}" for r in s.itertuples()]
    b = s.best.value_counts()
    ratio = s.customers_out_stormsight.sum() / s.customers_out_true.sum()
    L += ["", "## Totals", "",
          f"- Lowest error on: " + ", ".join(f"{k} {v} storms" for k, v in b.items()) + ".",
          f"- StormSight has lower error than the NOAA-fed model on {(s.err_stormsight < s.err_noaa_fed).sum()} of {len(s)} storms.",
          f"- Customers out over all storms: true {s.customers_out_true.sum() / 1e6:.1f} M, StormSight {s.customers_out_stormsight.sum() / 1e6:.1f} M "
          f"({100 * ratio:.0f}% of the true total), NOAA-fed {s.customers_out_noaa_fed.sum() / 1e6:.1f} M.",
          f"- Storms with at least one county above 20%: {(s.counties_over_20pct > 0).sum()}; the five largest hold "
          f"{100 * s.counties_over_20pct.nlargest(5).sum() / s.counties_over_20pct.sum():.0f}% of all such counties."]
    (RES / "storm_summary.md").write_text("\n".join(L) + "\n")
    print("wrote storm_summary.csv / .md")
    print(s[["name", "year", "customers_out_true", "customers_out_stormsight", "counties_over_20pct", "caught_by_stormsight", "err_stormsight", "err_noaa_fed", "best"]].to_string())
    return s


def sentence(r):
    fm = lambda v: f"{v / 1e6:.2f} million" if v >= 1e6 else f"{round(v, -3):,.0f}"
    ratio = r.customers_out_stormsight / max(r.customers_out_true, 1)
    size = ("A very large outage" if r.customers_out_true >= 1e6 else "A large outage" if r.customers_out_true >= 2.5e5
            else "A moderate outage" if r.customers_out_true >= 5e4 else "A small outage")
    a = f"{size}: {fm(r.customers_out_true)} customers out across {r.counties} counties at {r.landfall_wind_mph} mph landfall wind."
    if ratio < 0.67:
        b = f"StormSight forecast {fm(r.customers_out_stormsight)}, too low by {100 * (1 - ratio):.0f}%."
    elif ratio > 1.5:
        b = f"StormSight forecast {fm(r.customers_out_stormsight)}, too high by a factor of {ratio:.1f}."
    else:
        b = f"StormSight forecast {fm(r.customers_out_stormsight)}, within {abs(100 * (ratio - 1)):.0f}% of the total."
    if r.counties_over_20pct:
        c = f"Of {r.counties_over_20pct} counties above 20%, {r.caught_by_stormsight} {"was" if r.caught_by_stormsight == 1 else "were"} in its top list."
    elif r.flagged_by_stormsight:
        c = f"No county passed 20%, but {r.flagged_by_stormsight} were in its top list (false alarms)."
    else:
        c = "No county passed 20% and none was flagged."
    diff = r.err_noaa_fed - r.err_stormsight
    e = (f"Error {r.err_stormsight:.1f} per 100 against {r.err_noaa_fed:.1f} for the NOAA-fed model"
         + (" (level)." if abs(diff) < 0.05 else " (StormSight better)." if diff > 0 else " (NOAA-fed better)."))
    return " ".join([a, b, c, e])


# ------------------------------------------------------------------ 4. comparable storms

def storm_level(d):
    """Inputs known at forecast time and outcomes, one row per storm. 'c' = customer-weighted over the storm's counties."""
    cw = lambda g, col: np.average(g[col].fillna(g[col].mean()), weights=g.customers)
    rows = []
    for sid, g in d.groupby("storm_id"):
        near = g[g.own_dist_km <= 100]
        near = near if len(near) >= 5 else g.nsmallest(5, "own_dist_km")
        rows.append(dict(
            storm_id=sid, name=g.name.iat[0].title(), year=g.year.iat[0], month=pd.Timestamp(g.landfall_time.iat[0]).month,
            wind_now_kt=g.o_vmax_now.iat[0], path_peak_wind_kt=g.own_track_vmax.iat[0], landfall_wind_kt=g.landfall_vmax_kt.iat[0],
            gust_c=cw(g, "ge_gust_max9"), gust_near=cw(near, "ge_gust_max9"), gust_p90=g.ge_gust_max9.quantile(0.9),
            p50_c=cw(g, "o_p50"), speed_kmh=g.own_speed_kmh.median(), counties=len(g), customers_m=g.customers.sum() / 1e6,
            customers_near_m=near.customers.sum() / 1e6, soil_c=cw(g, "fc_soil_moisture"), tree_c=cw(g, "land_u_tree_frac"),
            tree_h_c=cw(g, "land_u_tree_h"), density_c=cw(g, "log_pop_density"), history_c=cw(g, "h2_evt_mean"),
            out_share=(g.y * g.customers).sum() / g.customers.sum(), out_share_near=(near.y * near.customers).sum() / near.customers.sum(),
            out_customers=(g.y * g.customers).sum(),
            pred_share=(g.stormsight * g.customers).sum() / g.customers.sum(),
            pred_share_near=(near.stormsight * near.customers).sum() / near.customers.sum(),
            pred_share_weather=(g.weather * g.customers).sum() / g.customers.sum(),
            pred_share_noaa=(g.noaa_fed * g.customers).sum() / g.customers.sum()))
    return pd.DataFrame(rows)


def icc(d, col, scale):
    """Share of the variance of (y - prediction) that sits between storms (one-way ANOVA estimate), on `scale`."""
    t = (lambda v: np.log((v + 1e-3) / (1 - v + 1e-3))) if scale == "logit" else (lambda v: v)
    r = t(d.y.to_numpy()) - (t(d[col].to_numpy()) if col else 0.0)
    g = pd.Series(r).groupby(d.storm_id.to_numpy())
    n, k, N = g.size(), g.ngroups, len(r)
    msb = (n * (g.mean() - r.mean()) ** 2).sum() / (k - 1)
    msw = ((r - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    vb = max((msb - msw) / n0, 0)
    return vb / (vb + msw)


WIND = ["wind_now_kt", "path_peak_wind_kt", "gust_near", "gust_p90", "p50_c"]
OTHER = {"soil_c": "soil moisture", "tree_c": "tree cover", "speed_kmh": "forward speed (km/h)", "customers_near_m": "customers within 100 km of the path (M)",
         "density_c": "log population density", "history_c": "outage history", "month": "month"}


def comparable(d):
    s = storm_level(d)
    s.round(4).to_csv(RES / "storm_level.csv", index=False)
    z = (s[WIND] - s[WIND].mean()) / s[WIND].std()
    D = np.sqrt(((z.to_numpy()[:, None, :] - z.to_numpy()[None, :, :]) ** 2).mean(-1))        # RMS distance in standard deviations
    rows = []
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            a, b = (i, j) if s.out_share_near[i] >= s.out_share_near[j] else (j, i)           # a = the storm with more outage
            rows.append(dict(storm_high=f"{s.name[a]} {s.year[a]}", storm_low=f"{s.name[b]} {s.year[b]}", wind_distance_sd=D[i, j],
                             out_high=100 * s.out_share_near[a], out_low=100 * s.out_share_near[b],
                             pred_high=100 * s.pred_share_near[a], pred_low=100 * s.pred_share_near[b],
                             **{f"{w}_high": s[w][a] for w in WIND}, **{f"{w}_low": s[w][b] for w in WIND},
                             **{f"{o}_high": s[o][a] for o in OTHER}, **{f"{o}_low": s[o][b] for o in OTHER}))
    p = pd.DataFrame(rows)
    p["out_gap"], p["pred_gap"] = p.out_high - p.out_low, p.pred_high - p.pred_low
    close = p[p.wind_distance_sd <= 0.5].copy()
    close["same_direction"] = close.pred_gap > 0
    close = close.sort_values("out_gap", ascending=False)
    close.round(3).to_csv(RES / "comparable_storms.csv", index=False)
    big = close[close.out_gap >= 5]
    # which other inputs line up with the outage gap among close pairs (sign test over pairs with a gap of 2 points or more)
    gap2 = close[close.out_gap >= 2]
    sign = {o: (np.mean((gap2[f"{o}_high"] > gap2[f"{o}_low"])[gap2[f"{o}_high"].notna() & gap2[f"{o}_low"].notna()]), (gap2[f"{o}_high"] - gap2[f"{o}_low"]).corr(gap2.out_gap)) for o in OTHER}

    # storm-level numbers
    lg = lambda v: np.log10(v + 1e-3)
    r_all = np.corrcoef(s.pred_share, s.out_share)[0, 1]
    r_log = np.corrcoef(lg(s.pred_share), lg(s.out_share))[0, 1]
    rho = s.pred_share.corr(s.out_share, method="spearman")
    X = np.c_[np.ones(len(s)), z.to_numpy()]
    fit = lambda y: 1 - ((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    loo = []
    yv = lg(s.out_share).to_numpy()
    for i in range(len(s)):
        m = np.arange(len(s)) != i
        loo.append(X[i] @ np.linalg.lstsq(X[m], yv[m], rcond=None)[0])
    r2_loo = 1 - ((yv - np.array(loo)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    r2_model = 1 - ((yv - lg(s.pred_share)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    r2_weather = 1 - ((yv - lg(s.pred_share_weather)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    r2_noaa = 1 - ((yv - lg(s.pred_share_noaa)) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    I = {(c, sc): icc(d, c, sc) for c in (None, "weather", "stormsight", "noaa_fed") for sc in ("logit", "raw")}
    ratio = s.pred_share / s.out_share
    stats = dict(pairs=len(p), close_pairs=len(close), close_pairs_gap5=len(big), share_same_direction=close.same_direction.mean(),
                 share_same_direction_gap5=big.same_direction.mean(), median_gap_captured=float((big.pred_gap / big.out_gap).median()),
                 r_storm=r_all, r_storm_log=r_log, rho_storm=rho, r2_wind_only_insample=fit(yv), r2_wind_only_loo=r2_loo, r2_stormsight=r2_model,
                 r2_weather=r2_weather, r2_noaa=r2_noaa, **{f"icc_{c or 'outage'}_{sc}": v for (c, sc), v in I.items()},
                 storms_under=int((ratio < 1).sum()), median_ratio=float(ratio.median()))
    pd.Series(stats).round(4).to_csv(RES / "comparable_stats.csv", header=["value"])
    print(pd.Series(stats).round(3).to_string())

    # ---- figure
    f, ax = plt.subplots(1, 3, figsize=(16.5, 4.9), gridspec_kw={"wspace": 0.3, "width_ratios": [1, 1, 0.62]})
    a = ax[0]
    a.scatter(s.gust_near, 100 * s.out_share_near, s=22 + 55 * s.customers_near_m, color=ORANGE, alpha=0.75, edgecolor="white", linewidth=0.6, zorder=3)
    lab = s[(s.out_share_near > 0.34) | (s.gust_near > 33) | s.name.isin(["Isaias", "Nicole", "Michael"])]
    for r in lab.itertuples():
        a.annotate(f"{r.name} {str(r.year)[2:]}", (r.gust_near, 100 * r.out_share_near), xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=INK2)
    a.set_xlabel("Gust forecast within 100 km of the forecast path (m/s)"), a.set_ylabel("Customers out within 100 km of the path (%)")
    a.set_title("Same forecast wind, very different outages", fontsize=12.5, fontweight="bold", loc="left")
    a = ax[1]
    lim = (0.5, 70)
    a.plot(lim, lim, color=GREY, lw=1, zorder=1)
    a.scatter(100 * s.pred_share, 100 * s.out_share, s=30, color=BLUE, alpha=0.8, edgecolor="white", linewidth=0.6, zorder=3)
    for r in s[(s.out_share > 0.3) | (ratio > 1.8) | (ratio < 0.45)].itertuples():
        a.annotate(f"{r.name} {str(r.year)[2:]}", (100 * r.pred_share, 100 * r.out_share), xytext=(4, 3), textcoords="offset points", fontsize=8.5, color=INK2)
    a.set_xscale("log"), a.set_yscale("log"), a.set_xlim(*lim), a.set_ylim(*lim)
    a.set_xlabel("StormSight forecast: customers out, whole storm (%)"), a.set_ylabel("Actual customers out, whole storm (%)")
    a.set_title(f"Storm totals: forecast vs actual (r = {r_log:.2f})", fontsize=12.5, fontweight="bold", loc="left")
    a = ax[2]
    names = ["Outage itself", "Weather-only\nmodel's error", "NOAA-fed\nmodel's error", "StormSight's\nerror"]
    vals = [100 * I[(c, "logit")] for c in (None, "weather", "noaa_fed", "stormsight")]
    a.barh(names[::-1], vals[::-1], color=[BLUE, ORANGE, AQUA, GREY], height=0.6)
    for y_, v in enumerate(vals[::-1]):
        a.text(v + 0.8, y_, f"{v:.0f}%", va="center", fontsize=11)
    a.set_xlim(0, max(vals) * 1.18), a.set_xlabel("Share of variance between storms (%)")
    a.set_title("Storm-level share", fontsize=12.5, fontweight="bold", loc="left")
    a.tick_params(axis="y", length=0, labelsize=11)
    for x in ax:
        x.grid(True, color=GRID, lw=0.7), x.set_axisbelow(True)
    f.savefig(FIG / "comparable_storms.png")
    plt.close(f)

    # ---- markdown
    L = ["# Storms with comparable wind inputs and different outages", "",
         f"Each storm is described by five wind inputs known at the forecast time: {', '.join(WIND)} "
         "(the satellite network's wind reading now, the peak wind on the forecast path, the gust forecast within 100 km of the "
         "path, the 90th-percentile gust forecast over the storm's counties, and the customer-weighted chance of 58 mph wind). "
         f"Two storms are \"comparable\" when these differ by at most 0.5 standard deviations on average: {len(close)} of {len(p)} pairs.",
         "Outage = customers out as a share of customers in counties within 100 km of the forecast path.", "",
         "| More outage | Less outage | Wind distance (sd) | Actual outage (%) | StormSight forecast (%) | Gust near path (m/s) | Soil moisture | Tree cover | Forward speed (km/h) | Customers near path (M) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in close.head(15).itertuples():
        L.append(f"| {r.storm_high} | {r.storm_low} | {r.wind_distance_sd:.2f} | {r.out_high:.1f} vs {r.out_low:.1f} | {r.pred_high:.1f} vs {r.pred_low:.1f} | "
                 f"{r.gust_near_high:.0f} vs {r.gust_near_low:.0f} | {r.soil_c_high:.0f} vs {r.soil_c_low:.0f} | {r.tree_c_high:.2f} vs {r.tree_c_low:.2f} | "
                 f"{r.speed_kmh_high:.0f} vs {r.speed_kmh_low:.0f} | {r.customers_near_m_high:.2f} vs {r.customers_near_m_low:.2f} |")
    L += ["", "## What the numbers say", "",
          f"- Among the {len(close)} comparable pairs, {len(big)} differ by 5 points of outage or more. StormSight forecast the right storm as the worse one in "
          f"{100 * big.same_direction.mean():.0f}% of those ({100 * close.same_direction.mean():.0f}% of all comparable pairs), "
          f"and its forecast gap was {100 * stats['median_gap_captured']:.0f}% of the real gap (median).",
          "- Other inputs of the storm with more outage, among comparable pairs with a gap of 2 points or more "
          f"({len(gap2)} pairs): " + "; ".join(f"higher {n} in {100 * sign[o][0]:.0f}% (correlation of the difference with the outage gap {sign[o][1]:+.2f})" for o, n in OTHER.items()) + ".",
          f"- Storm totals: correlation between StormSight's forecast and the actual share of customers out is {r_all:.2f} "
          f"({r_log:.2f} on the log scale, rank correlation {rho:.2f}). On the log scale StormSight explains {100 * r2_model:.0f}% of the "
          f"storm-to-storm variance, the NOAA-fed model {100 * r2_noaa:.0f}%, the weather-only model {100 * r2_weather:.0f}%, and a "
          f"straight-line fit on the five wind inputs alone {100 * r2_loo:.0f}% (leave-one-storm-out; {100 * fit(yv):.0f}% in sample).",
          f"- Share of the variance between storms (logit scale): {100 * I[(None, 'logit')]:.0f}% of the outage itself, "
          f"{100 * I[('weather', 'logit')]:.0f}% of the weather-only model's error, {100 * I[('noaa_fed', 'logit')]:.0f}% of the NOAA-fed model's error and "
          f"{100 * I[('stormsight', 'logit')]:.0f}% of StormSight's error. On the raw share scale: {100 * I[(None, 'raw')]:.0f}%, {100 * I[('weather', 'raw')]:.0f}%, "
          f"{100 * I[('noaa_fed', 'raw')]:.0f}% and {100 * I[('stormsight', 'raw')]:.0f}%.",
          f"- StormSight's storm total is below the actual total in {stats['storms_under']} of {len(s)} storms (median forecast / actual = {stats['median_ratio']:.2f})."]
    (RES / "comparable_storms.md").write_text("\n".join(L) + "\n")
    print("wrote comparable_storms.csv / .md, storm_level.csv, comparable_storms.png")
    print(close.head(15)[["storm_high", "storm_low", "wind_distance_sd", "out_high", "out_low", "pred_high", "pred_low"]].round(2).to_string())
    return s, close, stats


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True), RES.mkdir(exist_ok=True)
    what = sys.argv[1:] or ["satellite", "maps", "summary", "comparable"]
    d = load()
    for w in what:
        {"satellite": satellite, "maps": maps, "summary": summary, "comparable": comparable}[w](d)
