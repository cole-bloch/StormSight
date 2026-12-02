"""Which data actually help predict county outages? Leave-one-storm-out XGBoost comparison.

Two families of models are scored, and they must not be confused:

AFTER THE FACT (upper bounds; they use information nobody has before the storm):
    A                 best-track storm features from HURDAT2 (written after the storm) + exposure
    A+NDVI, A+HRRR, A+NHC, A+COUNTY, ALL   as before; HRRR is the weather that actually happened

HONEST (forecast time; only what was published about 36 hours before landfall):
    F0                forecast-track features from the NHC advisory + exposure (the honest baseline)
    F0+NHC            plus NHC wind probabilities of the same advisory time
    F0+COUNTY         plus utility, vulnerability, grid, coast and elevation features
    F                 F0 + NHC + COUNTY + soil moisture at advisory time: all honest tabular data
    F+SSL4EO, F+PRETEXT   plus satellite-image summaries (images are from before the first storm)
    F calibrated      F with an isotonic recalibration curve learnt inside the training storms
    F raw-scale       F trained on the outage share itself (logistic loss) instead of its log
    F weighted        F with severe counties given more weight in training
Honest sets are compared with F0; after-the-fact sets with A.

Feature sets (all include A, the storm-track and exposure features of data_sufficiency.ipynb):
    A                 storm features only (the existing baseline)
    A+NDVI            plus the four Earth Engine NDVI summaries
    A+HRRR            plus county summaries of the HRRR storm maps (cnn/hrrr_maps.py)
    A+NHC             plus NHC forecast wind probabilities ~36 h before landfall (cnn/extra_data.py)
    A+COUNTY          plus utility, vulnerability, grid, coast and elevation features (cnn/extra_data.py)
    ALL               A + HRRR + NHC + COUNTY + soil moisture
    FORECAST          A + NHC + COUNTY + soil moisture: only information available before landfall
    A+SSL4EO, ALL+SSL4EO     plus 16 principal components of the county-averaged SSL4EO embeddings
    A+PRETEXT, ALL+PRETEXT   the same with our own U-Net encoder's embeddings
Sets whose inputs are missing are skipped. Storm-CNN results (cnn/train_storm_cnn.py) are added to
the summary when their per-storm files exist.

Image summaries: each county's tile embeddings are averaged (tiles with < 30% cloud only, if
any), standardised, and reduced with PCA. The scaler and PCA are fitted only on counties that
appear in the training storms of each fold, so nothing is learnt from the held-out storm.

Scores per held-out storm: MAE and Spearman rho on peak_frac. The summary reports the mean
over storms and, for each set, the mean difference from A with a 95% bootstrap interval over
storms (resampling storms, since storms are the independent units).

Outputs: data/processed/cnn/eval_per_storm.parquet, data/processed/cnn/eval_summary.csv

    .venv/bin/python cnn/evaluate.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op
from build_table import FEAT_A, FEAT_NDVI
from forecast_features import FC_ALL, FC_FEATS, FC_NHC

CNN = op.PROC / "cnn"
XGB_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, tree_method="hist", n_jobs=1)
EPS = 1e-3
N_PC = 16
EXTRA_COUNTY = ["n_utilities", "frac_coop", "frac_public", "iou_present", "log_max_utility_customers",
                "saidi_nomed", "saifi_nomed", "svi_overall", "pct_mobile_homes", "pct_poverty150", "pct_age65",
                "pct_no_vehicle", "log_housing_density", "tx_km_per_100km2", "tx_hv_km_per_100km2", "coast_km",
                "elev_mean_m", "elev_min_m", "frac_below_10m"]
NHC_FEATS = ["nhc_p34", "nhc_p50", "nhc_p64"]
EXTRA_STORM = NHC_FEATS + ["soil_moisture"]
HRRR_FEATS = ["gust_max", "gust_mean", "gust_p90", "wind10_max", "wind10_mean", "rain_mean", "rain_max",
              "hours_gust20", "hours_gust30"]
HRRRFC_FEATS = ["hf_" + c for c in HRRR_FEATS]
HRRRFC_DONE = CNN / "hrrrfc/.complete"          # written when cnn/hrrr_forecast_maps.py has finished


# ------------------------------------------------------------------ HRRR county summaries

def hrrr_pixels(d):
    """fips -> indices of HRRR grid cells (flattened) whose centres fall inside the county."""
    grid = np.load(CNN / "hrrr/grid.npz")
    lat, lon = grid["lat"].ravel(), grid["lon"].ravel()
    lon = np.where(lon > 180, lon - 360, lon)
    counties = op.load_counties().to_crs(4326)
    counties = counties[counties.fips.isin(d.fips.unique())]
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon, lat), crs=4326)
    hit = gpd.sjoin(pts, counties[["fips", "geometry"]], predicate="within")
    pix = {f: g.index.to_numpy() for f, g in hit.groupby("fips")}
    for f, c in zip(counties.fips, counties.geometry.centroid):    # counties smaller than a 3 km cell
        if f not in pix:
            pix[f] = np.array([np.argmin((lat - c.y) ** 2 + (lon - c.x) ** 2)])
    return pix


def hrrr_county_features(d, src="hrrr", prefix=""):
    """County summaries of storm maps: src='hrrr' (real weather) or 'hrrrfc' (honest HRRR forecast).
    Storms without a map are left out (their features become missing)."""
    out_path = CNN / f"{src}_county.parquet"
    if out_path.exists():
        return pd.read_parquet(out_path)
    pix = hrrr_pixels(d)
    rows = []
    for sid, g in d.groupby("storm_id"):
        if not (CNN / f"{src}/{sid}.npz").exists():
            continue
        z = np.load(CNN / f"{src}/{sid}.npz")
        m = {k: z[k].astype(np.float32).ravel() for k in ("max_gust", "max_wind10", "rain_total",
                                                           "hours_gust20", "hours_gust30")}
        for f in g.fips.unique():
            p = pix[f]
            gust = m["max_gust"][p]
            rows.append({"storm_id": sid, "fips": f, "gust_max": np.nanmax(gust), "gust_mean": np.nanmean(gust),
                         "gust_p90": np.nanpercentile(gust, 90), "wind10_max": np.nanmax(m["max_wind10"][p]),
                         "wind10_mean": np.nanmean(m["max_wind10"][p]), "rain_mean": np.nanmean(m["rain_total"][p]),
                         "rain_max": np.nanmax(m["rain_total"][p]), "hours_gust20": np.nanmean(m["hours_gust20"][p]),
                         "hours_gust30": np.nanmean(m["hours_gust30"][p])})
    h = pd.DataFrame(rows)
    if prefix:
        h = h.rename(columns={c: prefix + c for c in HRRR_FEATS})
    h.to_parquet(out_path, index=False)
    return h


def load_extras(d):
    """Join HRRR county summaries and the extra county / county-storm features onto d.
    Returns (d, extra columns that are present: HRRR + county + storm extras)."""
    cols = []
    if all((CNN / f"hrrr/{s}.npz").exists() for s in d.storm_id.unique()):
        d = d.merge(hrrr_county_features(d), on=["storm_id", "fips"], how="left")
        cols += HRRR_FEATS
    if (CNN / "extra_county.parquet").exists():
        d = d.merge(pd.read_parquet(CNN / "extra_county.parquet"), on="fips", how="left")
        cols += EXTRA_COUNTY
    if (CNN / "extra_storm_county.parquet").exists():
        es = pd.read_parquet(CNN / "extra_storm_county.parquet").drop(columns=["nhc_advisory"], errors="ignore")
        d = d.merge(es, on=["storm_id", "fips"], how="left")
        d[NHC_FEATS] = d[NHC_FEATS].fillna(0)            # no advisory grid point nearby: no forecast risk
        cols += EXTRA_STORM
    if HRRRFC_DONE.exists():
        d = d.merge(hrrr_county_features(d, "hrrrfc", "hf_"), on=["storm_id", "fips"], how="left")
        cols += HRRRFC_FEATS
    if (CNN / "forecast_storm_county.parquet").exists():
        fc = pd.read_parquet(CNN / "forecast_storm_county.parquet").drop(columns=["fc_advisory_issued"])
        d = d.merge(fc, on=["storm_id", "fips"], how="left")
        d[FC_NHC] = d[FC_NHC].fillna(0)
        cols += FC_ALL
    return d, cols


# ------------------------------------------------------------------ image summaries

def county_embeddings(model):
    path = CNN / f"emb_{model}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=True)
    e = pd.DataFrame(z["emb"])
    e["fips"], e["k"] = z["fips"], z["k"]
    idx = pd.read_parquet(CNN / "tiles/index.parquet")[["fips", "k", "bad_frac"]]
    e = e.merge(idx, on=["fips", "k"])
    clear = e[e.bad_frac < 0.3]
    e = pd.concat([clear, e[~e.fips.isin(clear.fips)]])          # all tiles if a county has no clear one
    return e.drop(columns=["k", "bad_frac"]).groupby("fips").mean()


def add_pcs(train, test, emb, prefix):
    tr_c = emb.loc[emb.index.intersection(train.fips.unique())]
    sc = StandardScaler().fit(tr_c.values)
    pca = PCA(N_PC, random_state=0).fit(sc.transform(tr_c.values))
    pcs = pd.DataFrame(pca.transform(sc.transform(emb.values)), index=emb.index,
                       columns=[f"{prefix}_pc{i}" for i in range(N_PC)])
    return train.join(pcs, on="fips"), test.join(pcs, on="fips"), list(pcs.columns)


# ------------------------------------------------------------------ evaluation

EXPOSURE = ["log_customers", "log_pop_density"]


def fit_xgb(train, feats, target, weight):
    m = xgb.XGBRegressor(**XGB_PARAMS, random_state=0,
                         **({"objective": "reg:logistic"} if target == "raw" else {}))
    w = 1 + 4 * train.y.to_numpy() if weight else None
    m.fit(train[feats], train.y if target == "raw" else np.log10(train.y + EPS), sample_weight=w)
    return m


def predict(m, x, target):
    p = m.predict(x)
    return np.clip(p if target == "raw" else 10 ** p - EPS, 0, 1)


def isotonic_curve(train, feats, target, weight, k=5):
    """Recalibration curve fitted on out-of-fold predictions inside the training storms only:
    the training storms are split into k groups, each group is predicted by a model trained on
    the others, and an increasing (isotonic) curve maps those predictions to the actual outcomes."""
    from sklearn.isotonic import IsotonicRegression
    storms = np.array(sorted(train.storm_id.unique()))
    groups = np.array_split(np.random.default_rng(0).permutation(storms), k)
    oof = np.zeros(len(train))
    for g in groups:
        inner = train.storm_id.isin(g).to_numpy()
        m = fit_xgb(train[~inner], feats, target, weight)
        oof[inner] = predict(m, train.loc[inner, feats], target)
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(oof, train.y)


def run_fold(d, held, name, cfg, embs):
    if cfg.get("only_storms") is not None and held not in cfg["only_storms"]:
        return None
    train, test = d[d.storm_id != held], d[d.storm_id == held]
    feats = list(cfg["feats"])
    if cfg.get("emb"):
        train, test, pcs = add_pcs(train, test, embs[cfg["emb"]], cfg["emb"])
        feats += pcs
    target, weight = cfg.get("target", "log"), cfg.get("weight", False)
    m = fit_xgb(train, feats, target, weight)
    pred = predict(m, test[feats], target)
    if cfg.get("calibrate"):
        pred = isotonic_curve(train, feats, target, weight).predict(pred)
    rho = spearmanr(test.y, pred).statistic if test.y.nunique() > 1 and len(test) >= 5 else np.nan
    return {"held_out": held, "features": name, "n_test": len(test), "mae": np.abs(test.y - pred).mean(),
            "spearman": rho, "mean_pred_severe": pred[test.y > 0.2].mean() if (test.y > 0.2).any() else np.nan,
            "mean_y_severe": test.y[test.y > 0.2].mean() if (test.y > 0.2).any() else np.nan}, \
        pd.DataFrame({"storm_id": held, "fips": test.fips.values, "features": name,
                      "y": test.y.values, "pred": pred})


def boot_diff(per, name, ref, metric, n=2000):
    p = per.pivot(index="held_out", columns="features", values=metric)[[ref, name]].dropna()
    diff = (p[name] - p[ref]).to_numpy()
    rng = np.random.default_rng(0)
    bs = rng.choice(diff, (n, len(diff))).mean(1)
    return diff.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def feature_sets(extra, embs):
    """name -> config. 'ref' is the set each one is compared with."""
    A = FEAT_A
    sets = {"A": dict(feats=A, ref=None, family="after the fact")}
    after = {"A+NDVI": FEAT_NDVI, "A+HRRR": HRRR_FEATS, "A+NHC": NHC_FEATS, "A+COUNTY": EXTRA_COUNTY,
             "ALL": HRRR_FEATS + EXTRA_COUNTY + EXTRA_STORM}
    for n, f in after.items():
        if set(f) <= set(extra) | set(FEAT_NDVI):
            sets[n] = dict(feats=A + f, ref="A", family="after the fact")
    if set(FC_ALL) <= set(extra):
        F0 = FC_FEATS + EXPOSURE
        F = F0 + FC_NHC + ["fc_soil_moisture"] + [c for c in EXTRA_COUNTY if c in extra]
        sets["F0"] = dict(feats=F0, ref=None, family="honest")
        sets["F0+NHC"] = dict(feats=F0 + FC_NHC, ref="F0", family="honest")
        sets["F0+COUNTY"] = dict(feats=F0 + EXTRA_COUNTY, ref="F0", family="honest")
        sets["F"] = dict(feats=F, ref="F0", family="honest")
        for m, e in embs.items():
            if e is not None:
                sets[f"F+{m.upper()}"] = dict(feats=F, emb=m, ref="F0", family="honest")
        if set(HRRRFC_FEATS) <= set(extra):
            have = sorted(p.stem for p in (CNN / "hrrrfc").glob("AL*.npz"))
            sets["F [HRRR-forecast storms]"] = dict(feats=F, only_storms=have, ref=None, family="honest")
            sets["F+HRRRFC [HRRR-forecast storms]"] = dict(feats=F + HRRRFC_FEATS, only_storms=have,
                                                           ref="F [HRRR-forecast storms]", family="honest")
            sets["F+HRRRFC"] = dict(feats=F + HRRRFC_FEATS, ref="F0", family="honest")
        sets["F calibrated"] = dict(feats=F, calibrate=True, ref="F0", family="honest")
        sets["F raw-scale"] = dict(feats=F, target="raw", ref="F0", family="honest")
        sets["F weighted"] = dict(feats=F, weight=True, ref="F0", family="honest")
    return sets


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    embs = {m: county_embeddings(m) for m in ("ssl4eo", "pretext")}
    for m, e in embs.items():
        print(f"{m}: " + ("no embeddings, skipping" if e is None else f"embeddings for {len(e)} counties"))
    if any(e is not None for e in embs.values()):
        have = set.intersection(*[set(e.index) for e in embs.values() if e is not None])
        n0 = len(d)
        d = d[d.fips.isin(have)]
        print(f"restricting to counties with tile embeddings: {len(d):,} of {n0:,} pairs")
    sets = feature_sets(extra, embs)
    storms = sorted(d.storm_id.unique())
    tasks = [(h, n, cfg) for n, cfg in sets.items() for h in storms]
    res = [r for r in Parallel(n_jobs=8)(delayed(run_fold)(d, h, n, cfg, embs) for h, n, cfg in tasks) if r]
    per = pd.DataFrame([r[0] for r in res])
    preds = pd.concat([r[1] for r in res], ignore_index=True)

    keys = set(zip(d.storm_id, d.fips))
    for f in sorted((CNN / "storm_cnn").glob("per_storm*.parquet")):
        pr = pd.read_parquet(f.parent / f.name.replace("per_storm", "predictions"))
        if not set(zip(pr.storm_id, pr.fips)) >= keys:
            continue
        pr = pr[[k in keys for k in zip(pr.storm_id, pr.fips)]]
        name = "CNN" + f.stem.replace("per_storm", "")
        honest = "forecast" in name
        for sid, g in pr.groupby("storm_id"):
            rho = spearmanr(g.y, g.pred).statistic if g.y.nunique() > 1 and len(g) >= 5 else np.nan
            sev = g.y > 0.2
            per = pd.concat([per, pd.DataFrame([{"held_out": sid, "features": name, "n_test": len(g),
                                                 "mae": np.abs(g.y - g.pred).mean(), "spearman": rho,
                                                 "mean_pred_severe": g.pred[sev].mean() if sev.any() else np.nan,
                                                 "mean_y_severe": g.y[sev].mean() if sev.any() else np.nan}])])
        preds = pd.concat([preds, pr.assign(features=name)[["storm_id", "fips", "features", "y", "pred"]]])
        sets[name] = dict(ref="F0" if honest else "A", family="honest" if honest else "after the fact")
    per.to_parquet(CNN / "eval_per_storm.parquet", index=False)
    preds.to_parquet(CNN / "eval_predictions.parquet", index=False)

    rows = []
    for n, cfg in sets.items():
        g = per[per.features == n]
        row = {"features": n, "family": cfg["family"], "storms": len(g), "mae_mean": g.mae.mean(),
               "spearman_mean": g.spearman.mean(),
               "severe_pred_over_actual": g.mean_pred_severe.sum() / g.mean_y_severe.sum(), "ref": cfg["ref"]}
        if cfg["ref"]:
            for metric in ("mae", "spearman"):
                m, lo, hi = boot_diff(per, n, cfg["ref"], metric)
                row[f"{metric}_diff"], row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"] = m, lo, hi
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(CNN / "eval_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summ.drop(columns=["family"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
