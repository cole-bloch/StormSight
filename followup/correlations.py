"""Correlation of every model input, and of every terrain type from the county U-Net, with the measured outage.

No model is trained here: this is a direct look at the data (pandas / statsmodels only).

For every input x and the true peak share without power y (10,567 storm-county pairs, 46 storms):
    pooled        Spearman rank correlation over all pairs
    within storm  Spearman inside each storm, averaged over storms (removes "this storm was stronger")
    partial       rank correlation after removing storm effects AND the wind exposure of the county
                  (gust forecast, distance to the path, wind at closest approach, chances of 39 / 58 / 74 mph wind),
                  i.e. "at the same wind, do counties with more x lose more power?"
    by wind zone  within-storm Spearman separately for counties outside the 39 mph zone, inside it, and inside
                  the 58 mph zone (zones from the storm's real track, known afterwards: this is explanation, not forecast)
    effect        OLS on logit(y) with storm fixed effects and the wind controls, x standardised; errors clustered by storm
95% intervals: storm bootstrap (the 46 storms redrawn 1,000 times).

    .venv/bin/python followup/correlations.py -> followup/results/correlations_inputs.csv, correlations_terrain.csv,
                                                 terrain_by_wind.csv, terrain_interaction.csv, county_terrain.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EPS, NB, SEED = 1e-3, 1000, 0
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
GEO = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax"]
NOW, CHANCE = ["o_vmax_now", "o_mslp_now"], ["o_p34", "o_p50", "o_p64", "o_spread_km"]
WIND = ["ge_gust_max9", "ge_h20", "own_dist_km", "own_vmax_near", "o_p34", "o_p50", "o_p64"]
CLASSES = ["tree", "shrub", "grass", "crop", "built_up", "bare", "snow", "water", "wetland", "mangrove", "moss"]
NICE = {"tree": "Trees", "shrub": "Shrubland", "grass": "Grassland", "crop": "Cropland", "built_up": "Built-up", "bare": "Bare ground",
        "snow": "Snow and ice", "water": "Open water", "wetland": "Wetland (herbaceous)", "mangrove": "Mangroves", "moss": "Moss and lichen",
        "height_all": "Mean tree height (m)"}
logit = lambda y: np.log((y + EPS) / (1 - y + EPS))


def county_terrain():
    """County means of the U-Net's per-tile shares (tiles more than half hidden by cloud left out)."""
    t = pd.read_parquet(HERE / "data/terrain_tiles.parquet")
    t = t[t.valid > 0.5]
    c = t.groupby("fips")[[c for c in t if c[:2] in ("u_", "m_")]].mean()
    c["n_tiles"] = t.groupby("fips").size()
    return c.reset_index()


def load():
    d = pd.read_parquet(HERE / "data/table.parquet")
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "in_r34", "in_r50", "in_r64", "cx", "cy", "state"])
    d = d.merge(mt, on=["storm_id", "fips"], how="left", validate="one_to_one")
    ct = county_terrain()
    ct.to_parquet(HERE / "results/county_terrain.parquet", index=False)
    d = d.merge(ct, on="fips", how="left", validate="many_to_one")
    assert d.u_tree.notna().all()
    d["zone"] = np.where(d.in_r50 > 0, "inside the 58 mph zone", np.where(d.in_r34 > 0, "39 to 58 mph zone", "outside the 39 mph zone"))
    return d


def spearman(a, b):
    if len(a) < 5 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def codes(g):
    return g if np.issubdtype(np.asarray(g).dtype, np.integer) else pd.factorize(g)[0]


def demean(v, g):
    g = codes(g)
    return v - (np.bincount(g, v) / np.bincount(g))[g]


def resid(v, R):
    return v - R @ np.linalg.solve(R.T @ R + 1e-9 * np.eye(R.shape[1]), R.T @ v)


def partial(x, y, W, g):
    """Correlation of ranks of x and y after taking out storm means and the controls W (rank-transformed)."""
    ok = ~np.isnan(x)
    x, y, W, g = x[ok], y[ok], W[ok], codes(g[ok])
    g = pd.factorize(g)[0]
    rx, ry = demean(rankdata(x), g), demean(rankdata(y), g)
    if rx.std() < 1e-9:
        return np.nan
    if W.shape[1]:
        R = np.column_stack([demean(rankdata(W[:, j]), g) for j in range(W.shape[1])])
        rx, ry = resid(rx, R), resid(ry, R)
    if rx.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def boot_ci(fn, storms, idx, rng):
    """fn(row index array) -> statistic. Storm bootstrap 95% interval."""
    v = []
    for _ in range(NB):
        ii = np.concatenate([idx[s] for s in rng.choice(storms, len(storms))])
        v.append(fn(ii))
    v = np.array(v, float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > NB / 2 else (np.nan, np.nan)


def effect(d, col, controls):
    """Standardised coefficient of col in logit(y) ~ storm fixed effects + controls, clustered by storm."""
    X = d[[col] + [c for c in controls if c != col]].astype(float)
    X = X.fillna(X.median())
    X = (X - X.mean()) / X.std().replace(0, 1)
    if X[col].std() == 0:
        return np.nan, np.nan, np.nan
    g = d.storm_id.to_numpy()
    Xd = X.apply(lambda s: demean(s.to_numpy(), g))
    if Xd[col].std() < 1e-9:
        return np.nan, np.nan, np.nan
    yd = demean(logit(d.y.to_numpy()), g)
    m = sm.OLS(yd, Xd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
    return float(m.params[col]), float(m.bse[col]), float(m.pvalues[col])


def table(d, cols, label):
    rng = np.random.default_rng(SEED)
    storms = np.array(sorted(d.storm_id.unique()))
    idx = {s: np.flatnonzero(d.storm_id.to_numpy() == s) for s in storms}
    y, g = d.y.to_numpy(), d.storm_id.to_numpy()
    rows = []
    for c in cols:
        x = d[c].to_numpy(float)
        ctrl = [w for w in WIND if w != c]
        W = d[ctrl].astype(float).fillna(d[ctrl].astype(float).median()).to_numpy()
        per = np.array([spearman(x[idx[s]][~np.isnan(x[idx[s]])], y[idx[s]][~np.isnan(x[idx[s]])]) for s in storms])
        ok = np.isfinite(per)
        r = dict(input=c, label=label.get(c, c), missing=float(np.isnan(x).mean()))
        m = ~np.isnan(x)
        r["pooled"] = spearman(x[m], y[m])
        r["pooled_lo"], r["pooled_hi"] = boot_ci(lambda ii: spearman(x[ii][~np.isnan(x[ii])], y[ii][~np.isnan(x[ii])]), storms, idx, rng)
        if ok.sum() >= 10:
            r["within"] = float(per[ok].mean())
            bs = rng.choice(per[ok], (NB, ok.sum())).mean(1)
            r["within_lo"], r["within_hi"] = np.percentile(bs, [2.5, 97.5])
            r["storms_positive"], r["storms_used"] = int((per[ok] > 0).sum()), int(ok.sum())
        r["partial"] = partial(x, y, W, g)
        if np.isfinite(r["partial"]):
            r["partial_lo"], r["partial_hi"] = boot_ci(lambda ii: partial(x[ii], y[ii], W[ii], relabel(ii, d)), storms, idx, rng)
        r["effect"], r["effect_se"], r["effect_p"] = effect(d, c, ctrl)
        rows.append(r)
        print(f"{c:28s} pooled {r['pooled']:+.3f}  within {r.get('within', np.nan):+.3f}  partial {r['partial']:+.3f}  effect {r['effect']:+.3f}", flush=True)
    return pd.DataFrame(rows)


def relabel(ii, d):
    """Storm labels for a bootstrap draw: a storm drawn twice counts as two storms (each with its own fixed effect)."""
    g = d.storm_id.to_numpy()[ii]
    return np.cumsum(np.r_[True, (g[1:] != g[:-1]) | (np.diff(ii) < 0)])


def by_zone(d, cols, label):
    rng = np.random.default_rng(SEED)
    rows = []
    for zone, dz in d.groupby("zone"):
        for c in cols:
            per = np.array([spearman(g[c].to_numpy(float), g.y.to_numpy()) for _, g in dz.groupby("storm_id") if len(g) >= 10])
            per = per[np.isfinite(per)]
            if len(per) < 5:
                continue
            bs = rng.choice(per, (NB, len(per))).mean(1)
            rows.append(dict(zone=zone, input=c, label=label.get(c, c), within=per.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             storms=len(per), storms_positive=int((per > 0).sum()), pairs=len(dz)))
    return pd.DataFrame(rows)


def interaction(d, cols, label):
    """logit(y) ~ storm FE + wind controls + x + x * (inside the 58 mph zone): does terrain matter more in strong wind?"""
    rows = []
    g = d.storm_id.to_numpy()
    strong = (d.in_r50 > 0).to_numpy(float)
    for c in cols:
        x = d[c].to_numpy(float)
        if np.nanstd(x) == 0:
            continue
        x = (x - np.nanmean(x)) / np.nanstd(x)
        X = d[WIND].astype(float)
        X = X.fillna(X.median())
        X = (X - X.mean()) / X.std()
        X["x"], X["strong"], X["x_strong"] = x, strong, x * strong
        Xd = X.apply(lambda s: demean(s.to_numpy(), g))
        m = sm.OLS(demean(logit(d.y.to_numpy()), g), Xd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
        rows.append(dict(input=c, label=label.get(c, c), slope_weak_wind=m.params["x"], se_weak=m.bse["x"], p_weak=m.pvalues["x"],
                         extra_slope_strong_wind=m.params["x_strong"], se_extra=m.bse["x_strong"], p_extra=m.pvalues["x_strong"],
                         slope_strong_wind=m.params["x"] + m.params["x_strong"]))
    return pd.DataFrame(rows)


def main():
    d = load()
    Z = [c for c in (HERE / "data/Z.txt").read_text().split() if c not in NHC]
    land9 = [c for c in d if c.startswith("land_u_")]
    inputs = Z + GEO + NOW + CHANCE + land9
    import sys
    if "terrain" not in sys.argv:
        table(d, inputs, {}).to_csv(HERE / "results/correlations_inputs.csv", index=False)
        return
    terr = [f"u_{c}" for c in CLASSES] + ["u_height_all"] + land9
    lab = {f"u_{c}": NICE[c] for c in CLASSES}
    lab["u_height_all"] = NICE["height_all"]
    keep = [c for c in terr if d[c].std() > 0]
    tt = table(d, keep, lab)
    tt["mean_share"] = [d.drop_duplicates("fips")[c].mean() for c in tt.input]
    tt["counties_above_1pct"] = [int((d.drop_duplicates("fips")[c] > 0.01).sum()) for c in tt.input]
    # the same from the 2021 map itself (not the U-Net), for comparison
    mm = table(d, [f"m_{c}" for c in CLASSES if d[f"m_{c}"].std() > 0], {f"m_{c}": NICE[c] + " (2021 map)" for c in CLASSES})
    pd.concat([tt, mm], ignore_index=True).to_csv(HERE / "results/correlations_terrain.csv", index=False)
    by_zone(d, keep, lab).to_csv(HERE / "results/terrain_by_wind.csv", index=False)
    interaction(d, keep, lab).to_csv(HERE / "results/terrain_interaction.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
