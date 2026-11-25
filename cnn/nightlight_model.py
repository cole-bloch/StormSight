"""Learning outages at the 3 km scale from night-light labels, then adding them up into counties.

Night lights (cnn/nightlights.py) give an outage measurement for every lit 3 km HRRR cell, so each
storm provides thousands of training examples instead of a few hundred counties. Every input is
honest, known before the storm:

    forecast       NHC chance of 34 / 50 / 64 kt winds at the cell, distance to the forecast track,
                   forecast peak wind (the honest forecast maps, data/processed/cnn/fcmaps)
    the place      the cell's normal night brightness (roughly how many people live there), tree cover
                   and trees along roads inside the cell (USFS canopy for the year before the storm,
                   from cnn/roadside_canopy.py)
    the county     the honest county features of model F and the county's ordinary-day outage history

Two models predict the share of light lost in each cell:
    cell XGBoost   one row per cell
    cell CNN       a small fully convolutional network that reads the whole forecast and land grid
                   around each storm and draws a light-loss map, so it can use the neighbourhood
Both are trained only on other storms: XGBoost leave-one-storm-out, the CNN in five folds that keep
whole storms together. Their cell predictions are added up into counties (weighted by brightness)
and tested two ways: on their own against EAGLE-I, and as an extra input to the county model.
For the county model, the training storms' night-light predictions are themselves made without
seeing the held-out storm (inner five-fold split), so nothing about the held-out storm leaks in.

    .venv/bin/python cnn/nightlight_model.py --stage table     (build the cell table)
    .venv/bin/python cnn/nightlight_model.py --stage xgb       (cell XGBoost + county tests)
    .venv/bin/python cnn/nightlight_model.py --stage cnn       (cell CNN; PyTorch, separate process)
    .venv/bin/python cnn/nightlight_model.py --stage county    (county tests of the CNN predictions)
Outputs in data/processed/cnn/nightlights/: cells.parquet, cell_pred_xgb.parquet, cell_pred_cnn.parquet,
county_eval_summary.csv, county_eval_per_storm.parquet
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

CNN = op.PROC / "cnn"
NL = CNN / "nightlights"
CELLS = NL / "cells.parquet"
FC_CH = ["p34", "p50", "p64", "track_km", "vmax_kt"]
PLACE = ["log_base", "n_px", "tcc", "tcc_road", "road_dense", "road_share"]
GRID_W = 1799


def county_table():
    """The county model's honest table, with the outage history added."""
    from evaluate import feature_sets, load_extras
    from history_features import HIST
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, extra = load_extras(d)
    d = d.merge(pd.read_parquet(CNN / "history_storm_county.parquet")[["storm_id", "fips"] + HIST],
                on=["storm_id", "fips"], how="left")
    F = feature_sets(extra, {})["F"]["feats"]
    return d, F, HIST


def canopy_cells():
    """Canopy blocks (3 km, county by county) mapped onto HRRR cells, per canopy year."""
    from pyproj import Transformer
    from roadside_canopy import TCC
    from nightlights import Cells
    import rasterio
    b = pd.read_parquet(CNN / "canopy_blocks.parquet")
    with rasterio.open(TCC.format(y=2019)) as r:
        crs = r.crs
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform(b.x.values, b.y.values)
    b["cell"] = Cells().query(lat, lon)
    g = b.groupby(["year", "cell"])[["n_px", "sum_tcc", "n_road", "sum_tcc_road", "n_dense"]].sum()
    return pd.DataFrame({"tcc": g.sum_tcc / g.n_px, "tcc_road": g.sum_tcc_road / g.n_road.where(g.n_road > 0),
                         "road_dense": g.n_dense / g.n_road.where(g.n_road > 0),
                         "road_share": g.n_road / g.n_px}).reset_index()


def stage_table():
    d, F, H = county_table()
    can = canopy_cells()
    parts = []
    for f in sorted(NL.glob("AL*.parquet")):
        sid = f.stem
        c = pd.read_parquet(f)
        with np.load(CNN / f"fcmaps/{sid}.npz") as z:
            for k in FC_CH:
                c[k] = np.nan_to_num(z[k].ravel()[c.cell.values])
        yr = int(d.loc[d.storm_id == sid, "year"].iloc[0]) - 1
        c = c.merge(can[can.year == yr].drop(columns="year"), on="cell", how="left")
        c["log_base"] = np.log10(c.base)
        c = c.merge(d.loc[d.storm_id == sid, ["storm_id", "fips", "y"] + F + H], on=["storm_id", "fips"], how="inner")
        parts.append(c)
    t = pd.concat(parts, ignore_index=True)
    t.to_parquet(CELLS, index=False)
    print(f"{len(t):,} cells from {t.storm_id.nunique()} storms; mean light loss {np.average(t.loss, weights=t.base):.3f}")


def folds(storms, k=5, salt=""):
    return {s: zlib.crc32((salt + s).encode()) % k for s in storms}


CELL_XGB = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                min_child_weight=5, tree_method="hist", n_jobs=8)


def fit_cell(train, feats):
    import xgboost as xgb
    m = xgb.XGBRegressor(**CELL_XGB, objective="reg:logistic", random_state=0)
    m.fit(train[feats], train.loss, sample_weight=np.sqrt(train.base))
    return m


def to_county(cells, pred):
    w = cells.base.to_numpy()
    g = pd.DataFrame({"storm_id": cells.storm_id.values, "fips": cells.fips.values, "w": w, "wp": w * pred})
    g = g.groupby(["storm_id", "fips"], as_index=False)[["w", "wp"]].sum()
    return g.assign(nl_pred=g.wp / g.w)[["storm_id", "fips", "nl_pred"]]


def trusted_storms(train_on, storms):
    """Which storms the cell models may learn from. 'all'; 'agree': night lights agreed with that
    storm's own EAGLE-I record (within-storm Spearman >= 0.2); 'hurricane': forecast to reach 64 kt.
    Both use only information about the training storms themselves."""
    if train_on == "all":
        return set(storms)
    if train_on == "agree":
        v = pd.read_csv(NL / "nl_validation.csv")
        return set(v.loc[v.spearman >= 0.2, "storm_id"])
    fc = pd.read_parquet(CNN / "forecast_storm_county.parquet").groupby("storm_id").fc_track_vmax_kt.max()
    return set(fc[fc >= 64].index)


def stage_xgb(train_on="all"):
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    t = pd.read_parquet(CELLS)
    d, F, H = county_table()
    feats = FC_CH + PLACE + F + H
    storms = sorted(t.storm_id.unique())
    keep = trusted_storms(train_on, storms)
    tag = "xgb" if train_on == "all" else f"xgb_{train_on}"
    print(f"training on {len(keep)} of {len(storms)} storms ({train_on})", flush=True)

    # outer: each held-out storm predicted by a model that never saw it
    def outer(h):
        m = fit_cell(t[(t.storm_id != h) & t.storm_id.isin(keep)], feats)
        te = t[t.storm_id == h]
        return te[["storm_id", "fips", "cell", "base", "loss"]].assign(pred=m.predict(te[feats]))
    pred = pd.concat(Parallel(n_jobs=4)(delayed(outer)(h) for h in storms), ignore_index=True)
    pred.to_parquet(NL / f"cell_pred_{tag}.parquet", index=False)
    rho = [spearmanr(g.loss, g.pred).statistic for _, g in pred.groupby("storm_id") if len(g) > 50]
    print(f"cell level: mean within-storm Spearman {np.nanmean(rho):.3f} over {len(rho)} storms", flush=True)

    # inner: for each held-out storm, night-light predictions for the training storms made without it
    def inner(h):
        tr = t[t.storm_id != h]
        fo = folds(sorted(tr.storm_id.unique()), salt=h)
        out = []
        for k in range(5):
            ins = [s for s, f in fo.items() if f != k and s in keep]
            m = fit_cell(tr[tr.storm_id.isin(ins)], feats)
            te = tr[tr.storm_id.map(fo) == k]
            out.append(to_county(te, m.predict(te[feats])))
        return pd.concat(out).assign(held_out=h)
    inn = pd.concat(Parallel(n_jobs=4)(delayed(inner)(h) for h in storms), ignore_index=True)
    inn.to_parquet(NL / f"county_inner_{tag}.parquet", index=False)
    county_tests(tag, to_county(pred, pred.pred.to_numpy()), inn)


def county_tests(tag, outer_county, inner_county):
    """Score night-light county predictions alone and as an input to the county model."""
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    from evaluate import boot_diff, fit_xgb, predict
    d, F, H = county_table()
    storms = sorted(outer_county.storm_id.unique())
    d = d[d.storm_id.isin(storms)]
    base = F + H

    def fold(h):
        tr = d[d.storm_id != h].merge(inner_county[inner_county.held_out == h][["storm_id", "fips", "nl_pred"]],
                                      on=["storm_id", "fips"], how="left")
        te = d[d.storm_id == h].merge(outer_county, on=["storm_id", "fips"], how="left")
        rows = []
        for name, feats in ((f"F+HISTORY", base), (f"F+HISTORY+NL_{tag.upper()}", base + ["nl_pred"])):
            m = fit_xgb(tr, feats, "log", False)
            p = predict(m, te[feats], "log")
            rows.append({"held_out": h, "features": name, "mae": np.abs(te.y - p).mean(),
                         "spearman": spearmanr(te.y, p).statistic if te.y.nunique() > 1 and len(te) >= 5 else np.nan})
        ok = te.nl_pred.notna()
        rows.append({"held_out": h, "features": f"NL_{tag.upper()} alone", "mae": np.nan,
                     "spearman": spearmanr(te.y[ok], te.nl_pred[ok]).statistic if ok.sum() >= 5 else np.nan})
        return rows
    per = pd.DataFrame([r for rows in Parallel(n_jobs=8)(delayed(fold)(h) for h in storms) for r in rows])
    out = NL / "county_eval_per_storm.parquet"
    if out.exists():
        old = pd.read_parquet(out)
        per = pd.concat([old[~old.features.isin(per.features.unique())], per], ignore_index=True)
    per.to_parquet(out, index=False)
    rows = []
    for n in per.features.unique():
        g = per[per.features == n]
        row = {"features": n, "storms": g.spearman.notna().sum(), "spearman": g.spearman.mean(), "mae": g.mae.mean()}
        if n.startswith("F+HISTORY+"):
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, n, "F+HISTORY", m)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(NL / "county_eval_summary.csv", index=False)
    print(s.round(4).to_string())


SIZE = ["fc_track_vmax_kt", "fc_p50", "fc_p64", "storm_extent"]


def stage_interact(tag="xgb"):
    """Night-light prediction x forecast storm size: trust night lights when a strong storm is forecast.
    Storm size is honest: forecast peak wind on the track, the county's forecast chance of 50 / 64 kt
    winds, and storm_extent, the share of the storm's counties with at least a 10% forecast chance of
    50 kt winds."""
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    from evaluate import boot_diff, fit_xgb, predict
    d, F, H = county_table()
    d["storm_extent"] = d.groupby("storm_id").fc_p50.transform(lambda v: (v >= 10).mean())
    pred = pd.read_parquet(NL / f"cell_pred_{tag}.parquet")
    outer_c = to_county(pred, pred.pred.to_numpy())
    inner_c = pd.read_parquet(NL / f"county_inner_{tag}.parquet")
    storms = sorted(outer_c.storm_id.unique())
    d = d[d.storm_id.isin(storms)]

    def add(x):
        x = x.copy()
        x["nl_x_vmax"] = x.nl_pred * x.fc_track_vmax_kt / 100
        x["nl_x_p50"] = x.nl_pred * x.fc_p50 / 100
        x["nl_x_p64"] = x.nl_pred * x.fc_p64 / 100
        x["nl_x_extent"] = x.nl_pred * x.storm_extent
        return x
    INT = ["nl_x_vmax", "nl_x_p50", "nl_x_p64", "nl_x_extent"]
    base = F + H + ["storm_extent"]
    sets = {"F+HISTORY": F + H, "F+HISTORY+extent": base, f"+NL_{tag.upper()}": base + ["nl_pred"],
            f"+NL_{tag.upper()} x size": base + ["nl_pred"] + INT, f"+ only NL_{tag.upper()} x size": base + INT}

    def fold(h):
        tr = add(d[d.storm_id != h].merge(inner_c[inner_c.held_out == h][["storm_id", "fips", "nl_pred"]],
                                          on=["storm_id", "fips"], how="left"))
        te = add(d[d.storm_id == h].merge(outer_c, on=["storm_id", "fips"], how="left"))
        rows = []
        for name, feats in sets.items():
            p = predict(fit_xgb(tr, feats, "log", False), te[feats], "log")
            rows.append({"held_out": h, "features": name, "mae": np.abs(te.y - p).mean(),
                         "spearman": spearmanr(te.y, p).statistic if te.y.nunique() > 1 else np.nan})
        return rows
    per = pd.DataFrame([r for rows in Parallel(n_jobs=8)(delayed(fold)(h) for h in storms) for r in rows])
    rows = []
    for n in sets:
        g = per[per.features == n]
        row = {"features": n, "spearman": g.spearman.mean(), "mae": g.mae.mean()}
        if n != "F+HISTORY":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, n, "F+HISTORY", m)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(NL / f"interact_eval_{tag}.csv", index=False)
    per.to_parquet(NL / f"interact_per_storm_{tag}.parquet", index=False)
    print(s.round(4).to_string())


def stage_county(tag="cnn"):
    """County tests for the CNN's night-light predictions (made by cnn/nightlight_cnn.py)."""
    pred = pd.read_parquet(NL / f"cell_pred_{tag}.parquet")
    county_tests(tag, to_county(pred, pred.pred.to_numpy()), pd.read_parquet(NL / f"county_inner_{tag}.parquet"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["table", "xgb", "cnn", "county", "interact"], required=True)
    ap.add_argument("--tag", default="xgb")
    ap.add_argument("--train-on", choices=["all", "agree", "hurricane"], default="all")
    a = ap.parse_args()
    if a.stage == "cnn":
        sys.exit("run cnn/nightlight_cnn.py (PyTorch runs in its own process)")
    if a.stage == "interact":
        stage_interact(a.tag)
    else:
        {"table": stage_table, "xgb": lambda: stage_xgb(a.train_on), "county": lambda: stage_county(a.tag)}[a.stage]()
