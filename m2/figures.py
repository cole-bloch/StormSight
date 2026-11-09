"""Figures and storm-bootstrap intervals for the Milestone 2 prototype. Reads m2/out/, writes figures/m2/."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import paper_style as ps                      # noqa: E402
from m2.data import OUT, INP, LEADS, SEVERE   # noqa: E402

FIG = ROOT / "figures/m2"
FIG.mkdir(parents=True, exist_ok=True)
ps.apply()
# fixed color per model (never by rank): ours = blue, quantile XGB = orange, point XGB = aqua.
# The ablation (no simulation) is ours without one ingredient -> blue dashed; hindcast is a reference -> muted ink.
STYLE = {"sim": dict(color=ps.BLUE, ls="-", marker="o", label="Ours (simulated scenarios)"),
         "nosim": dict(color=ps.BLUE, ls="--", marker="o", mfc=ps.SURFACE, label="Ours, no simulation"),
         "qxgb": dict(color=ps.ORANGE, ls="-", marker="s", label="Quantile XGBoost"),
         "xgb": dict(color=ps.AQUA, ls="-", marker="^", label="XGBoost (point)"),
         "hindcast": dict(color=ps.MUTED, ls=":", marker=None, label="Ours, best-track hazard (upper bound)")}
NAMES = {"AL092022": "Ian", "AL172022": "Nicole", "AL102023": "Idalia", "AL162023": "Ophelia", "AL092023": "Harold",
         "AL022024": "Beryl", "AL042024": "Debby", "AL062024": "Francine", "AL092024": "Helene", "AL142024": "Milton",
         "AL032025": "Chantal", "AL032022": "Colin"}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def fig_skill(met):
    panels = [("rho", "Spearman ρ (per storm) ↑", ["sim", "nosim", "qxgb", "xgb", "hindcast"]),
              ("crps", "CRPS ↓", ["sim", "nosim", "qxgb", "xgb", "hindcast"]),
              ("cov80", "80% interval coverage (target 0.80)", ["sim", "nosim", "qxgb", "hindcast"])]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (col, title, models) in zip(axs, panels):
        for m in models:
            d = met[met.model == m].set_index("lead").reindex(LEADS)
            ax.plot(range(4), d[col], ms=5, lw=1.8, **{k: v for k, v in STYLE[m].items()})
        if col == "cov80":
            ax.axhline(0.8, color=ps.INK2, lw=1, ls="-", zorder=0)
        ax.set_xticks(range(4), [f"{l} h" for l in LEADS])
        ax.set_xlabel("forecast lead (hours before wind arrival)")
        ax.set_title(title, fontsize=10)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "F1_skill_vs_lead")


def fig_reliability(rel):
    fig, ax = plt.subplots(figsize=(4, 3.8))
    ax.plot([0, 1], [0, 1], color=ps.INK2, lw=1, zorder=0)
    ax.text(0.80, 0.90, "perfect\ncalibration", color=ps.INK2, fontsize=7.5, ha="right")
    for m in ["sim", "nosim", "qxgb"]:
        d = rel[rel.model == m]
        ax.plot(d.p_mean, d.freq, ms=6, lw=1.8, **STYLE[m])
    ax.set_xlabel("predicted P(≥ 20% of customers out)")
    ax.set_ylabel("observed frequency")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("Reliability of the severe-outage probability", fontsize=10)
    ax.legend(loc="upper left", fontsize=7.5)
    save(fig, "F2_reliability")


def fig_ian(rows, S):
    sid = "AL092022"
    pts = pd.read_parquet(INP / "county_points_10km.parquet")
    ian = rows[rows.storm_id == sid]
    cent = pd.read_parquet(INP / "inputs_pairs.parquet", columns=["storm_id", "fips", "cx", "cy"])
    cent = cent[cent.storm_id == sid]
    bg = pts[pts.fips.isin(cent.fips)]
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.3))
    panels = [(48, "48 h before arrival"), (12, "12 h before arrival"), (None, "Observed (EAGLE-I)")]
    for ax, (lead, title) in zip(axs, panels):
        ax.scatter(bg.x, bg.y, s=2, color=ps.LAND, zorder=0)
        if lead is None:
            d = ian[ian.lead_bucket_h == 12].merge(cent, on=["storm_id", "fips"])
            v = (d.y >= SEVERE).astype(float).to_numpy()
            lab = "county had ≥ 20% out"
        else:
            m = (rows.storm_id == sid) & (rows.lead_bucket_h == lead)
            d = rows[m].merge(cent, on=["storm_id", "fips"])
            v = (S[:, m.to_numpy()] >= SEVERE).mean(0)
            lab = "P(≥ 20% out)"
        sc = ax.scatter(d.cx, d.cy, c=v, cmap=ps.SEQ, vmin=0, vmax=1, s=22, edgecolor=ps.SURFACE, linewidth=0.4)
        ps.map_axes(ax)
        ax.set_title(title, fontsize=10)
    cb = fig.colorbar(sc, ax=axs, shrink=0.6, pad=0.01)
    cb.set_label("P(≥ 20% of customers out)  ·  observed: 0 / 1", color=ps.INK2)
    cb.outline.set_visible(False)
    save(fig, "F3_ian_maps")


def fig_totals(tot):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    ref = tot[(tot.lead == 12) & (tot.model == "sim")].sort_values("actual")
    order = ref.storm_id.tolist()                      # one storm order for both panels
    y = {s: i for i, s in enumerate(order)}
    for ax, lead in zip(axs, [48, 12]):
        d = tot[(tot.lead == lead) & tot.storm_id.isin(order)]
        for off, m, key in [(0.18, "sim", "sim"), (-0.18, "qxgb (summed quantiles)", "qxgb")]:
            g = d[d.model == m]
            yy = g.storm_id.map(y) + off
            ax.hlines(yy, g.lo, g.hi, color=STYLE[key]["color"], lw=2.5,
                      label=("Ours: 80% interval" if key == "sim" else "Quantile XGB: summed 10%/90% quantiles"))
        g = d[d.model == "xgb"]
        ax.scatter(g["mean"].clip(lower=1e3), g.storm_id.map(y), color=ps.AQUA, marker="^", s=30, zorder=3,
                   label="XGBoost point sum")
        g = d[d.model == "sim"]
        ax.scatter(g.actual.clip(lower=1e3), g.storm_id.map(y), color=ps.INK, marker="D", s=26, zorder=4,
                   label="Observed (sum of county peaks)")
        ax.set_xscale("log")
        ax.set_yticks(range(len(order)), [NAMES.get(s, s) for s in order])
        ax.set_xlabel("customers out, summed over the storm's counties")
        ax.set_title(f"{lead} h before arrival", fontsize=10)
        ax.grid(axis="y", visible=False)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "F4_regional_totals")


def fig_timing(tim):
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    s = tim.groupby("lead").agg(model=("err_model_h", lambda x: x.abs().median()),
                                base=("err_base_h", lambda x: x.abs().median())).reindex(LEADS)
    ax.plot(range(4), s.model, color=ps.BLUE, marker="o", label="Ours: simulated arrival + learned delay")
    ax.plot(range(4), s.base, color=ps.ORANGE, marker="s", label="Forecast arrival + 6 h (constant)")
    ax.set_xticks(range(4), [f"{l} h" for l in LEADS])
    ax.set_ylim(0, None)
    ax.set_ylabel("median |error| of peak time (hours)")
    ax.set_xlabel("forecast lead")
    ax.set_title("Outage-peak timing (counties ≥ 5% out)", fontsize=10)
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "F5_peak_timing")


def bootstrap(rows, S, base, B=2000, seed=0):
    """Storm-level bootstrap of (ours - quantile XGB) in CRPS and 80% coverage, per lead."""
    from m2.run import crps, crps_quantiles
    rng = np.random.default_rng(seed)
    key = ["storm_id", "fips", "lead_bucket_h"]
    ev = rows[key + ["y"]].merge(base, on=key, how="left")
    qcols = [c for c in base.columns if c.startswith("q")]
    qs = np.array([float(c[1:]) for c in qcols]); Q = ev[qcols].to_numpy(); y = ev.y.to_numpy()
    c_sim, c_q = crps(S, y), crps_quantiles(Q, qs, y)
    i10, i90 = int(np.argmin(np.abs(qs - .1))), int(np.argmin(np.abs(qs - .9)))
    cov_sim = (y >= np.quantile(S, .1, 0)) & (y <= np.quantile(S, .9, 0))
    cov_q = (y >= Q[:, i10]) & (y <= Q[:, i90])
    out = []
    for lead in LEADS:
        m = (ev.lead_bucket_h == lead).to_numpy()
        st = ev.storm_id[m].to_numpy(); us = np.unique(st)
        per = pd.DataFrame({"s": st, "dc": c_sim[m] - c_q[m], "dv": cov_sim[m].astype(float) - cov_q[m]})
        g = per.groupby("s").agg(["sum", "size"])
        draws_c, draws_v = [], []
        for _ in range(B):
            pick = rng.choice(us, len(us))
            gg = g.loc[pick]
            n = gg[("dc", "size")].sum()
            draws_c.append(gg[("dc", "sum")].sum() / n); draws_v.append(gg[("dv", "sum")].sum() / n)
        out.append(dict(lead=lead, d_crps=per.dc.mean(), d_crps_lo=np.quantile(draws_c, .025), d_crps_hi=np.quantile(draws_c, .975),
                        d_cov=per.dv.mean(), d_cov_lo=np.quantile(draws_v, .025), d_cov_hi=np.quantile(draws_v, .975)))
    b = pd.DataFrame(out)
    b.to_csv(OUT / "bootstrap_sim_vs_qxgb.csv", index=False)
    print(b.round(4).to_string(index=False))


if __name__ == "__main__":
    met = pd.read_csv(OUT / "metrics.csv")
    rows = pd.read_parquet(OUT / "rows.parquet")
    S = np.load(OUT / "samples.npz")["sim"]
    fig_skill(met)
    fig_reliability(pd.read_csv(OUT / "reliability.csv"))
    fig_ian(rows, S)
    fig_totals(pd.read_csv(OUT / "totals.csv"))
    fig_timing(pd.read_csv(OUT / "timing.csv"))
    bootstrap(rows, S, pd.read_parquet(OUT / "baselines.parquet"))
