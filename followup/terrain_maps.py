"""Pictures of the link between the county U-Net's land measures and outages (matplotlib / geopandas only).

Top row: county maps of the U-Net's tree cover and tree height beside the county's excess outage (how much more power
it loses than the other counties hit by the same storms: mean over its storms of logit(share out) minus the storm mean).
Bottom row: real share of customers out against a land measure, counties grouped into fifths, separately for three
bands of the gust forecast; 95% bands from redrawing the 46 storms 500 times.

    .venv/bin/python followup/terrain_maps.py -> followup/figures/terrain_maps.png
"""
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 12, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight", "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2,
                     "ytick.labelcolor": INK2, "axes.labelcolor": INK2})
d = pd.read_parquet(HERE / "data/table.parquet")
E = 1e-3
d["t"] = np.log((d.y + E) / (1 - d.y + E))
d["rel"] = d.t - d.groupby("storm_id").t.transform("mean")
d["gust_mph"] = d.ge_gust_max9 * 2.23694
c = d.groupby("fips").agg(v=("rel", "mean"), tree=("land_u_tree_frac", "first"), tall=("land_u_tall_frac", "first"), h=("land_u_tree_h", "first"),
                          built=("land_u_built_frac", "first"), n=("rel", "size")).reset_index()
g = gpd.read_file(f"zip://{ROOT / 'data/raw/census/cb_2021_us_county_500k.zip'}").to_crs(5070)
st = g.dissolve("STATEFP")
shp = g.merge(c, left_on="GEOID", right_on="fips")
xmin, ymin, xmax, ymax = shp.total_bounds

f = plt.figure(figsize=(15, 9.4))
gs = f.add_gridspec(2, 12, height_ratios=[1.25, 1], hspace=0.3, wspace=1.4)
maps = [("tree", "(a) Share of land under trees (county U-Net)", "Greens", 0, 1, "share of land"), ("h", "(b) Mean height of trees (county U-Net)", "YlGn", 4, 16, "metres"),
        ("v", "(c) Excess outage across the county's storms", "RdBu_r", -1.6, 1.6, "log-odds above the storm average")]
for i, (col, title, cmap, lo, hi, lab) in enumerate(maps):
    ax = f.add_subplot(gs[0, 4 * i:4 * i + 4])
    st.cx[xmin:xmax, ymin:ymax].plot(ax=ax, color="#f3f2ee", edgecolor="white", linewidth=0.4)
    shp.plot(ax=ax, column=col, cmap=cmap, vmin=lo, vmax=hi, edgecolor="none")
    st.boundary.plot(ax=ax, color="#8a8983", linewidth=0.3)
    ax.set_xlim(xmin - 4e4, xmax + 4e4); ax.set_ylim(ymin - 4e4, ymax + 4e4); ax.set_axis_off(); ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
    cb = f.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.01, shrink=0.6); cb.set_label(lab, fontsize=9.5); cb.outline.set_visible(False)

storms = sorted(d.storm_id.unique())
rng = np.random.default_rng(0)
draws = [rng.choice(storms, len(storms)) for _ in range(500)]
bands = [("gust forecast under 40 mph", d.gust_mph < 40, "#a9a8a2"), ("40 to 58 mph", (d.gust_mph >= 40) & (d.gust_mph < 58), "#9cc3f0"), ("above 58 mph", d.gust_mph >= 58, "#2a78d6")]
panels = [("land_u_tree_frac", "(d) Tree cover"), ("land_u_tall_frac", "(e) Trees taller than 10 m"), ("land_u_built_near_tall", "(f) Built-up land within 30 m of tall trees"),
          ("land_u_built_frac", "(g) Built-up land")]
xl = {"land_u_tree_frac": "Share of land under trees", "land_u_tall_frac": "Share of land under trees over 10 m",
      "land_u_built_near_tall": "Share of built-up land near tall trees", "land_u_built_frac": "Share of built-up land"}
for i, (col, title) in enumerate(panels):
    ax = f.add_subplot(gs[1, 3 * i:3 * i + 3])
    cuts = np.quantile(d.groupby("fips")[col].first(), [0.2, 0.4, 0.6, 0.8])
    q = np.digitize(d[col], cuts)
    for lab, m, colr in bands:
        sub = d[m].assign(q=q[m.to_numpy()])
        tab = sub.groupby(["storm_id", "q"]).agg(s=("y", "sum"), n=("y", "size"), x=(col, "sum")).unstack("q", fill_value=0)
        S, N, X = (tab[k].reindex(storms).fillna(0).to_numpy() for k in ("s", "n", "x"))
        ix = {s: j for j, s in enumerate(storms)}
        mean = 100 * S.sum(0) / N.sum(0)
        bs = np.array([100 * S[[ix[s] for s in dr]].sum(0) / np.maximum(N[[ix[s] for s in dr]].sum(0), 1) for dr in draws])
        x = X.sum(0) / N.sum(0)
        ax.fill_between(x, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), color=colr, alpha=0.22, lw=0)
        ax.plot(x, mean, "o-", color=colr, lw=2, ms=4.5, label=lab)
    ax.set_title(title); ax.set_xlabel(xl[col]); ax.set_ylim(0, 62)
    if i == 0:
        ax.set_ylabel("Real share of customers without power (%)"); ax.legend(fontsize=9, loc="upper left")
f.savefig(HERE / "figures/terrain_maps.png")
print("wrote terrain_maps", len(shp))
