"""Spatial regression of outages on terrain, without weather data (numpy / statsmodels only).

One row per county (not per storm): the outcome is how much more power the county loses than the other counties hit
by the same storms, v_c = mean over the county's storms of [logit(share out) - that storm's mean logit]. The
regressors are the county U-Net's terrain shares. No wind, gust, rain or storm input is used.

Neighbouring counties are alike, so plain regression overstates its certainty and can credit terrain with what is
really location. Three steps deal with that:
    OLS                      plain regression; Moran's I of its residuals (8 nearest counties) measures what is left
    spatial lag (ML)         v = rho * W v + X b + e: the average outcome of the 8 nearest counties enters the model
    spatial error (ML)       v = X b + u, u = lambda * W u + e: neighbours share unmeasured causes (such as where
                             storms tend to go); b keeps its plain meaning and its standard error becomes honest
    + state fixed effects    the same with one intercept per state
Then the same models with (a) the other county facts and (b) the county's wind exposure added, to show how much of the
terrain signal is really "where the storms go".

    .venv/bin/python followup/spatial.py -> results/spatial_regression.csv, spatial_summary.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EPS, K = 1e-3, 8
TERR = ["u_tree", "u_grass", "u_crop", "u_built_up", "u_water", "u_wetland", "u_shrub", "u_height_all"]
NAME = {"u_tree": "Trees", "u_grass": "Grassland", "u_crop": "Cropland", "u_built_up": "Built-up", "u_water": "Open water", "u_wetland": "Wetland",
        "u_shrub": "Shrubland", "u_height_all": "Mean tree height"}
COUNTY = ["log_pop_density", "log_customers", "coast_km", "elev_mean_m", "frac_coop", "tx_km_per_100km2", "svi_overall", "pct_mobile_homes"]
WINDX = ["gust", "wind_near", "in34", "in50"]
logit = lambda y: np.log((y + EPS) / (1 - y + EPS))


def county_frame():
    d = pd.read_parquet(HERE / "data/table.parquet")
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "in_r34", "in_r50", "cx", "cy", "state"])
    d = d.merge(mt, on=["storm_id", "fips"], validate="one_to_one")
    t = logit(d.y)
    d["v"] = t - t.groupby(d.storm_id).transform("mean")
    d["gust"], d["wind_near"], d["in34"], d["in50"] = d.ge_gust_max9, d.vmax_kt_near, d.in_r34.astype(float), d.in_r50.astype(float)
    c = d.groupby("fips").agg(v=("v", "mean"), n_storms=("v", "size"), cx=("cx", "first"), cy=("cy", "first"), state=("state", "first"),
                              **{k: (k, "mean") for k in COUNTY + WINDX}).reset_index()
    ct = pd.read_parquet(HERE / "results/county_terrain.parquet")
    c = c.merge(ct[["fips"] + TERR], on="fips", validate="one_to_one")
    return c


def weights(c):
    xy = c[["cx", "cy"]].to_numpy()
    _, ix = cKDTree(xy).query(xy, K + 1)
    W = np.zeros((len(c), len(c)))
    for i, nb in enumerate(ix[:, 1:]):
        W[i, nb] = 1.0 / K
    return W


def moran(e, W, n_perm=999, seed=0):
    e = e - e.mean()
    I = float(len(e) / W.sum() * (e @ W @ e) / (e @ e))
    rng = np.random.default_rng(seed)
    sim = np.array([(lambda z: len(z) / W.sum() * (z @ W @ z) / (z @ z))(rng.permutation(e)) for _ in range(n_perm)])
    return I, float((1 + (sim >= I).sum()) / (n_perm + 1))


def ols(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    V = XtXi @ (X.T * e ** 2) @ X @ XtXi * len(y) / (len(y) - X.shape[1])          # HC1
    return b, np.sqrt(np.diag(V)), e


def ml(y, X, W, lam, kind):
    """Maximum likelihood for one spatial parameter (concentrated likelihood, searched on [-0.99, 0.99]).
    kind "lag":   y = rho W y + X b + e          (neighbours' outcomes spill over)
    kind "error": y = X b + u, u = lam W u + e   (neighbours share unmeasured causes)
    Returns the parameter, b, robust se of b given the parameter, and the residuals e."""
    from scipy.optimize import minimize_scalar
    n = len(y)
    Wy, WX = W @ y, W @ X

    def parts(r):
        ys = y - r * Wy
        Xs = X if kind == "lag" else X - r * WX
        b, se, e = ols(ys, Xs)
        return b, se, e

    def nll(r):
        e = parts(r)[2]
        return -(np.log(1 - r * lam).real.sum() - n / 2 * np.log(e @ e / n))

    r = minimize_scalar(nll, bounds=(-0.99, 0.99), method="bounded").x
    b, se, e = parts(r)
    return float(r), b, se, e


def z(a):
    a = np.asarray(a, float)
    a = np.where(np.isnan(a), np.nanmedian(a, axis=0), a)
    return (a - a.mean(0)) / np.where(a.std(0) == 0, 1, a.std(0))


def run(c, W, terms, controls, fe, label, rows, summ):
    y = c.v.to_numpy()
    X = z(c[terms + controls])
    names = terms + controls
    D = pd.get_dummies(c.state, drop_first=True).to_numpy(float) if fe else np.zeros((len(c), 0))
    Xo = np.column_stack([np.ones(len(c)), X, D])
    b, se, e = ols(y, Xo)
    I, p = moran(e, W)
    r2 = 1 - e.var() / y.var()
    summ.append(dict(spec=label, method="OLS", n=len(c), r2=r2, moran_I_residual=I, moran_p=p, rho=np.nan))
    for j, n in enumerate(names):
        rows.append(dict(spec=label, method="OLS", term=n, label=NAME.get(n, n), coef=b[1 + j], se=se[1 + j], z=b[1 + j] / se[1 + j]))
    for kind, nm in (("lag", "spatial lag (ML)"), ("error", "spatial error (ML)")):
        r, b2, se2, e2 = ml(y, Xo, W, LAM, kind)
        I2, p2 = moran(e2, W)
        summ.append(dict(spec=label, method=nm, n=len(c), r2=1 - e2.var() / y.var(), moran_I_residual=I2, moran_p=p2, rho=r))
        for j, n in enumerate(names):
            rows.append(dict(spec=label, method=nm, term=n, label=NAME.get(n, n), coef=b2[1 + j], se=se2[1 + j], z=b2[1 + j] / se2[1 + j],
                             total_effect=b2[1 + j] / (1 - r) if kind == "lag" else np.nan))


def main():
    c = county_frame()
    global LAM
    W = weights(c)
    LAM = np.linalg.eigvals(W)
    I0, p0 = moran(c.v.to_numpy(), W)
    print(f"{len(c)} counties; Moran's I of the outcome itself {I0:.3f} (p {p0:.3f})")
    rows, summ = [], [dict(spec="outcome itself", method="-", n=len(c), r2=np.nan, moran_I_residual=I0, moran_p=p0)]
    joint = [t for t in TERR if t != "u_grass"]                        # shares sum to one: grassland is the reference
    for t in TERR:
        run(c, W, [t], [], False, f"one terrain type at a time: {NAME[t]}", rows, summ)
    run(c, W, joint, [], False, "all terrain types together (reference: grassland)", rows, summ)
    run(c, W, joint, [], True, "all terrain types + state fixed effects", rows, summ)
    run(c, W, joint, COUNTY, False, "all terrain types + other county facts", rows, summ)
    run(c, W, joint, COUNTY + WINDX, False, "all terrain types + other county facts + wind exposure", rows, summ)
    for t in TERR:
        run(c, W, [t], WINDX, False, f"one at a time, wind exposure added: {NAME[t]}", rows, summ)
    r = pd.DataFrame(rows)
    r["p"] = 2 * (1 - __import__("scipy.stats").stats.norm.cdf(np.abs(r.z)))
    r.to_csv(HERE / "results/spatial_regression.csv", index=False)
    pd.DataFrame(summ).to_csv(HERE / "results/spatial_summary.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string())
    print(r[r.term.isin(TERR)].round(3).to_string())


if __name__ == "__main__":
    main()
