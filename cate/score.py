"""CATE score with wind thresholds (the professor's request; the score is the one in the MorphGen paper, section 4).

MorphGen checks a generator by comparing a treatment effect measured on real data with the same effect measured on
generated data:   CATE(p) = | E[Y | control, context] - E[Y | treated with p, context] |,   score = |real - generated|.
Here:
    treated   = county inside the storm's >= 34 / 50 / 64 kt wind zone (NOAA's record, cate/exposure.py)
    control   = county never inside the 34 kt zone (same storms, same 10,567 pairs)
    Y         = peak share of customers without power: the real one (y) and the model's leave-one-storm-out forecast
    context   = all counties, then rural / middle / dense thirds, coastal / inland, 2016-19 / 2020-25
    score     = CATE_model - CATE_real (in points of customers out); "recovered" = CATE_model / CATE_real

So the score asks: does the model make being in the wind zone matter as much as it really did? A model can rank
counties well and still flatten that step. Three estimates of each effect:
    pooled        plain difference of (weighted) means over all pairs - MorphGen's definition
    within storm  the difference inside each storm that has both groups, averaged over storms (treated-count weights)
    adjusted      treated counties against what a model fitted on control counties of the OTHER storms expects for
                  counties like them (customers, utility, vulnerability, grid, coast, elevation, outage history)
All are associations, not proof of cause: wind zone and distance to the track go together. 95% ranges resample storms
(1,000 draws, seed 0). Weights: population density (the project's standard) and every county equal.

    .venv/bin/python cate/score.py     -> cate/results/cate_scores.csv, cate_unet.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
KEY = ["storm_id", "fips"]
KTS = (34, 50, 64)
N_BOOT, SEED = 1000, 0
MIN_ARM = 5                                   # within storm: at least this many treated and control counties
XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
           tree_method="hist", n_jobs=1, random_state=0)
MODELS = {                                    # label -> prediction file (storm_id, fips, y, pred); missing ones skipped
    "B 12 h (headline)": "model_fixes/results/pred_best_B12.parquet",
    "B 12 h, given the real track (not honest)": "cate/data/pred_truetrack_L12_pc.parquet",
    "B 12 h, single NHC track": "cate/data/pred_single_L12_pc.parquet",
    "B 6 h": "model_fixes/results/pred_best_B6.parquet",
    "A 12 h": "model_fixes/results/pred_best_A12.parquet",
    **{f"A {L} h, no gust fill": f"short_lead/results/pred_A_L{L}.parquet" for L in (72, 48, 36, 24, 18, 12, 9, 6, 3)},
    "A 36 h (Anthony's export)": "outage/predictions.parquet",
}


def frame():
    """Pairs with y, weights, contexts, county covariates and the exposure flags."""
    base = pd.read_parquet(ROOT / "outage/table.parquet")
    Z = (ROOT / "outage/features.txt").read_text().split()
    X = [c for c in Z if not c.startswith(("rc_", "ge_", "fc_"))]          # county characteristics only
    pr = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["pop_density_per_km2"])
    ex = pd.read_parquet(HERE / "data/exposure.parquet")
    d = base[KEY + ["y", "year"] + X].merge(pr, on=KEY, validate="one_to_one").merge(ex, on=KEY, validate="one_to_one")
    third = pd.qcut(d.pop_density_per_km2, 3, labels=["rural third", "middle third", "dense third"]).astype(str)
    ctx = {"all counties": np.ones(len(d), bool)}
    ctx.update({g: (third == g).to_numpy() for g in ("rural third", "middle third", "dense third")})
    ctx["coastal (<= 50 km)"], ctx["inland (> 50 km)"] = (d.coast_km <= 50).to_numpy(), (d.coast_km > 50).to_numpy()
    ctx["2016-19"], ctx["2020-25"] = (d.year <= 2019).to_numpy(), (d.year >= 2020).to_numpy()
    return d, X, ctx


def expected_control(d, X, col, control):
    """For every pair: what a model fitted on the control counties of the other storms expects for `col`."""
    def one(held):
        tr = d[control & (d.storm_id != held).to_numpy()]
        te = d[d.storm_id == held]
        return pd.Series(xgb.XGBRegressor(**XGB).fit(tr[X], tr[col]).predict(te[X]), index=te.index)
    return pd.concat(Parallel(n_jobs=8)(delayed(one)(h) for h in sorted(d.storm_id.unique()))).reindex(d.index).to_numpy()


def _sums(storm_idx, n_storms, w, v, m):
    return np.bincount(storm_idx[m], weights=(w * v)[m], minlength=n_storms)


def effects(d, y, treated, control, w, mu0=None, boot=None):
    """Pooled, within-storm and adjusted effect of `treated` vs `control` on y. Returns (point dict, draws dict)."""
    sid, n = d._sidx.to_numpy(), d._sidx.max() + 1
    one = np.ones(len(d))
    st, sc = _sums(sid, n, w, one, treated), _sums(sid, n, w, one, control)          # weight sums per storm
    yt, yc = _sums(sid, n, w, y, treated), _sums(sid, n, w, y, control)
    nt, nc = np.bincount(sid[treated], minlength=n), np.bincount(sid[control], minlength=n)
    ok = (nt >= MIN_ARM) & (nc >= MIN_ARM)
    per = np.where(ok, yt / np.where(st > 0, st, 1) - yc / np.where(sc > 0, sc, 1), 0.0)
    wt = np.where(ok, nt, 0.0)
    rt = _sums(sid, n, w, y - mu0, treated) if mu0 is not None else None

    def calc(k):                                                    # k = how many times each storm is drawn
        out = {"pooled": (k @ yt) / (k @ st) - (k @ yc) / (k @ sc) if (k @ st) > 0 and (k @ sc) > 0 else np.nan,
               "within storm": (k * wt) @ per / ((k * wt).sum() or np.nan)}
        if rt is not None:
            out["adjusted"] = (k @ rt) / (k @ st) if (k @ st) > 0 else np.nan
        return out
    point = calc(np.ones(n))
    draws = None if boot is None else pd.DataFrame([calc(k) for k in boot])
    return point, draws, int(nt.sum()), int(nc.sum()), int((nt > 0).sum()), int(ok.sum())


def boot_counts(n_storms):
    rng = np.random.default_rng(SEED)
    return [np.bincount(rng.integers(0, n_storms, n_storms), minlength=n_storms).astype(float) for _ in range(N_BOOT)]


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return (np.nan, np.nan) if len(x) < 50 else tuple(np.percentile(x, [2.5, 97.5]))


def score_model(d, X, ctx, label, pred, boot):
    """One row per threshold x context x weighting x estimate."""
    control = ~d.noaa_k34.to_numpy()
    y, p = d.y.to_numpy(), pred
    mu_y, mu_p = d._mu0_y.to_numpy(), expected_control(d.assign(_p=p), X, "_p", control)
    rows = []
    for wname, w in (("density-weighted", d.pop_density_per_km2.to_numpy(float)), ("every county equal", np.ones(len(d)))):
        for kt in KTS:
            for cname, cm in ctx.items():
                t, c = d[f"noaa_k{kt}"].to_numpy() & cm, control & cm
                if t.sum() < 20 or c.sum() < 20:
                    continue
                er, dr, nt, nc, st, sw = effects(d, y, t, c, w, mu_y, boot)
                em, dm, *_ = effects(d, p, t, c, w, mu_p, boot)
                for est in er:
                    diff = dm[est] - dr[est]
                    rows.append(dict(model=label, kt=kt, context=cname, weights=wname, estimate=est, treated=nt,
                                     control=nc, storms_treated=st, storms_within=sw,
                                     cate_real=100 * er[est], real_lo=100 * ci(dr[est])[0], real_hi=100 * ci(dr[est])[1],
                                     cate_model=100 * em[est], model_lo=100 * ci(dm[est])[0], model_hi=100 * ci(dm[est])[1],
                                     score=100 * (em[est] - er[est]), score_lo=100 * ci(diff)[0], score_hi=100 * ci(diff)[1],
                                     recovered=100 * em[est] / er[est] if er[est] else np.nan))
    return rows


def unet_rows(d, ctx, boot):
    """The same real outages, with the wind zone drawn three ways: NOAA (all hours), NOAA at the satellite frame times,
    and the U-Net from the satellite pictures. Control = outside that source's own 34 kt zone."""
    rows, y = [], d.y.to_numpy()
    for wname, w in (("density-weighted", d.pop_density_per_km2.to_numpy(float)), ("every county equal", np.ones(len(d)))):
        for kt in KTS:
            for cname in ("all counties", "coastal (<= 50 km)", "inland (> 50 km)"):
                cm, ref = ctx[cname], None
                for src, pre in (("NOAA, frame times", "noaaf"), ("U-Net", "unet"), ("NOAA, all hours", "noaa")):
                    t, c = d[f"{pre}_k{kt}"].to_numpy() & cm, ~d[f"{pre}_k34"].to_numpy() & cm
                    if t.sum() < 20 or c.sum() < 20:
                        continue
                    e, dr, nt, nc, st, sw = effects(d, y, t, c, w, None, boot)
                    if src == "NOAA, frame times":
                        ref = (e, dr)
                    for est in e:
                        row = dict(zone=src, kt=kt, context=cname, weights=wname, estimate=est, treated=nt, control=nc,
                                   storms_treated=st, cate=100 * e[est], lo=100 * ci(dr[est])[0], hi=100 * ci(dr[est])[1])
                        if src == "U-Net" and ref is not None:
                            diff = dr[est] - ref[1][est]
                            row.update(score=100 * (e[est] - ref[0][est]), score_lo=100 * ci(diff)[0],
                                       score_hi=100 * ci(diff)[1], recovered=100 * e[est] / ref[0][est])
                        rows.append(row)
    return rows


def main():
    d, X, ctx = frame()
    d["_sidx"] = d.storm_id.astype("category").cat.codes
    boot = boot_counts(d._sidx.max() + 1)
    d["_mu0_y"] = expected_control(d, X, "y", ~d.noaa_k34.to_numpy())
    (HERE / "results").mkdir(exist_ok=True)
    rows = []
    for label, f in MODELS.items():
        if not (ROOT / f).exists():
            print(f"skip {label}: {f} not found")
            continue
        p = pd.read_parquet(ROOT / f)[KEY + ["y", "pred"]]
        m = d[KEY + ["y"]].merge(p, on=KEY, how="left", validate="one_to_one", suffixes=("", "_p"))
        assert m.pred.notna().all() and np.abs(m.y - m.y_p).max() < 1e-9, label
        rows += score_model(d, X, ctx, label, m.pred.to_numpy(), boot)
        r = pd.DataFrame(rows)
        r = r[(r.model == label) & (r.context == "all counties") & (r.weights == "density-weighted") & (r.estimate == "pooled")]
        print(label + ": " + "; ".join(f"{k.kt} kt real {k.cate_real:+.1f} model {k.cate_model:+.1f} "
                                       f"(score {k.score:+.1f} [{k.score_lo:+.1f}, {k.score_hi:+.1f}], "
                                       f"{k.recovered:.0f}% recovered)" for k in r.itertuples()), flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results/cate_scores.csv", index=False)
    u = pd.DataFrame(unet_rows(d, ctx, boot))
    u.to_csv(HERE / "results/cate_unet.csv", index=False)
    s = u[(u.context == "all counties") & (u.weights == "density-weighted") & (u.estimate == "pooled")]
    print(s[["zone", "kt", "treated", "storms_treated", "cate", "lo", "hi", "score", "score_lo", "score_hi", "recovered"]]
          .round(1).to_string(index=False))


if __name__ == "__main__":
    main()
