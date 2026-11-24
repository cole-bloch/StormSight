"""More storms: the tropical storms that the landfall rule leaves out.

The 46-storm table (cnn/build_table.py) keeps only storms with a HURDAT2 landfall record ('L') at
tropical-storm or hurricane status. Storms that brushed the coast without landfall (Lee 2023), that
were already post-tropical when they came ashore (Nestor 2019, Olga 2019) or that made landfall as a
depression after being a tropical storm offshore (Julia 2016) are left out, although they still
brought tropical-storm-force wind to US counties. This script adds every 2015-2025 storm that

    * is not one of the storms the landfall rule already selects, and
    * has a best-track fix of at least 34 kt within 100 km of a lower-48 county,

and also the two 2015 landfalls (Ana, Bill) that the 46-storm table dropped only because Sentinel-2
images did not exist yet. Arthur 2014 is not added, because EAGLE-I starts after it.

Reference time: the storm's first landfall record within 25 km of a county (any status), otherwise
the time of its closest 34-kt fix to land. The label window, the 300 km buffer, the 34-kt track
trimming and the EAGLE-I cleaning rules are exactly those of the 46-storm table. The Sentinel-2
requirement is dropped, because the honest models (F + outage history, the storm transformer) do
not use the satellite images.

Stages (each one caches its outputs, so a stage can be rerun alone):
    table     storms, pairs and EAGLE-I labels; also the daily outage record of counties that are
              new to the project, for their outage history. Each yearly EAGLE-I file is downloaded,
              scanned and deleted in turn.
    features  honest forecast features, NHC wind probabilities, soil moisture, county features for
              new counties, and ordinary-day outage history
    eval      leave-one-storm-out XGBoost (F + outage history) with and without the extra storms

    .venv/bin/python cnn/expand_storms.py [--stage table|features|eval|all]
Outputs: data/processed/modeling_table_extra.parquet, and in data/processed/cnn/:
eaglei_daily_extra.parquet, forecast_storm_county_extra.parquet, extra_storm_county_extra.parquet,
extra_county_extra.parquet, history_storm_county_extra.parquet, expand/ (evaluation)
"""
import argparse
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from build_table import FS_DIR, USABLE, YEARS as MAIN_YEARS, figshare_files

CNN = op.PROC / "cnn"
MAIN = op.PROC / "modeling_table.parquet"
EXTRA = op.PROC / "modeling_table_extra.parquet"
DAILY_EXTRA = CNN / "eaglei_daily_extra.parquet"
OUT = CNN / "expand"
YEARS = range(2015, 2026)
NEAR_KM = 100
PRIOR_YEARS = 2                       # outage history uses the 730 days before each storm


# ------------------------------------------------------------------ stage 1: storms, pairs, labels

def fetch(f, tries=8):
    """build_table.fetch, but a broken connection resumes where it stopped instead of failing."""
    import hashlib
    import time
    import requests
    dest = FS_DIR / f["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        have = dest.stat().st_size if dest.exists() else 0
        if have == f["size"]:
            break
        try:
            with requests.get(f["download_url"], stream=True, timeout=600,
                              headers={"Range": f"bytes={have}-"} if have else {}) as r:
                r.raise_for_status()
                with open(dest, "ab" if have and r.status_code == 206 else "wb") as out:
                    for chunk in r.iter_content(1 << 22):
                        out.write(chunk)
        except requests.RequestException as e:
            print(f"  download interrupted ({type(e).__name__}), retrying", flush=True)
            time.sleep(10 * (k + 1))
    h = hashlib.md5()
    with open(dest, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    assert h.hexdigest() == f["computed_md5"], f"MD5 mismatch for {dest}"
    return dest


def extra_storms(fixes, counties):
    sel = op.select_storms(fixes, counties, MAIN_YEARS)
    in_table = set(pd.read_parquet(MAIN, columns=["storm_id"]).storm_id)
    # landfalling storms that the 46-storm table dropped only for lacking Sentinel-2 images (2015)
    lf = sel[~sel.index.isin(in_table) & sel.year.isin(list(YEARS))].assign(
        ref_kind="landfall", ref_status="TS/HU", ref_dist_km=0.0)
    f = fixes[fixes.time.dt.year.isin(list(YEARS)) & ~fixes.storm_id.isin(set(sel.index))
              & (fixes.vmax_kt >= 34)].copy()
    land = counties[["fips", "state", "geometry"]]
    f = gpd.sjoin_nearest(f, land, how="left", distance_col="d_land").drop_duplicates(["storm_id", "time"])
    rows = []
    for sid, t in f.groupby("storm_id"):
        if t.d_land.min() > NEAR_KM * 1000:
            continue
        lf_rec = t[(t.record_id == "L") & (t.d_land <= 25_000)].sort_values("time")
        r = lf_rec.iloc[0] if len(lf_rec) else t.loc[t.d_land.idxmin()]
        rows.append({"storm_id": sid, "name": r["name"].title(), "landfall_time": r.time, "landfall_state": r.state,
                     "landfall_vmax_kt": r.vmax_kt, "landfall_pmin_mb": r.pmin_mb, "landfall_x": r.x,
                     "landfall_y": r.y, "ref_kind": "landfall" if len(lf_rec) else "closest approach",
                     "ref_status": r.status, "ref_dist_km": r.d_land / 1000})
    s = pd.DataFrame(rows).set_index("storm_id")
    s["year"] = s.landfall_time.dt.year
    s["win_start"] = s.landfall_time - op.WIN_BEFORE
    s["win_end"] = s.landfall_time + op.WIN_AFTER
    s["lifetime_vmax_kt"] = fixes.groupby("storm_id").vmax_kt.max().reindex(s.index)
    return pd.concat([lf[s.columns], s]).sort_values("landfall_time")


def stage_table():
    from history_features import DAILY, daily_year
    hurdat, _ = op.parse_hurdat2(op.latest_hurdat2())
    counties = op.load_counties()
    fixes = op.track_fixes(hurdat)
    storms = extra_storms(fixes, counties)
    print(storms[["name", "landfall_time", "ref_kind", "ref_status", "landfall_vmax_kt", "ref_dist_km"]]
          .round(1).to_string(), flush=True)
    denom, _ = op.load_denominators()
    pairs = op.build_pairs(storms, fixes, counties, min_kt=34)
    print(f"{len(storms)} extra storms, {len(pairs):,} pairs", flush=True)

    # counties that are new to the project need their own daily outage record for the history features
    old_daily = pd.read_parquet(DAILY, columns=["fips"]).fips.unique()
    new_fips = set(pairs.fips) - set(old_daily)
    label_years = set(storms.year)
    hist_years = {y - k for y in label_years for k in range(PRIOR_YEARS + 1)} if new_fips else set()
    print(f"{len(new_fips)} counties are new to the project; EAGLE-I years needed: "
          f"labels {sorted(label_years)}, history {sorted(hist_years)}", flush=True)

    fs = figshare_files()
    rows, seen, rng, daily = [], {}, {}, []
    for y in sorted(label_years | hist_years):
        name = f"eaglei_outages_{y}.csv"
        if name not in fs:
            print(f"EAGLE-I {y}: not in the release, skipped")
            continue
        print(f"EAGLE-I {y}: downloading {fs[name]['size'] / 1e9:.2f} GB", flush=True)
        path = fetch(fs[name])
        if y in label_years:
            ys, yp = storms[storms.year == y], pairs[pairs.year == y]
            r, meta = op.scan_eaglei(y, path, set(yp.fips), list(zip(ys.win_start, ys.win_end)))
            rows.append(r)
            seen[y] = set(meta["fips_seen"])
            rng[y] = (meta["first_time"], meta["last_time"])
        if y in hist_years:
            daily.append(daily_year(path, new_fips))
        path.unlink()
    if daily:
        pd.concat(daily, ignore_index=True).to_parquet(DAILY_EXTRA, index=False)

    lab = op.build_labels(pairs, pd.concat(rows, ignore_index=True), seen, rng, denom)
    lab = lab.merge(counties[["fips", "cx", "cy"]], on="fips")
    by_storm = lab.groupby("storm_id").agg(observed=("label_status", lambda s: (s == "observed").mean()),
                                           truncated=("window_truncated", "any"))
    labelled = by_storm[(by_storm.observed > 0) & ~by_storm.truncated].index
    dropped = sorted(set(storms.index) - set(labelled))
    if dropped:
        print(f"dropped (no EAGLE-I labels or truncated window): {dropped}")
    d = lab[lab.storm_id.isin(labelled) & lab.label_status.isin(USABLE) & ~lab.window_truncated].copy()

    # the same derived columns as cnn/build_table.py
    d["y"] = d.peak_frac.clip(0, 1)
    d["signed_dist_km"] = d.side * d.dist_km
    for r in ("r34", "r50", "r64"):
        d[f"in_{r}"] = (d.dist_km <= d[f"{r}_max_near"]).astype(float)
    d["log_customers"] = np.log10(d.customers)
    d["log_pop_density"] = np.log10(d["pop"] / (d.ALAND / 1e6) + 1)
    d["landfall_vmax_kt"] = d.landfall_vmax_kt.astype(float)
    d["landfall_pmin_mb"] = d.landfall_pmin_mb.astype(float)
    d = d.merge(storms[["ref_kind", "ref_status", "ref_dist_km"]], left_on="storm_id", right_index=True)
    d = d.drop(columns=["geometry"], errors="ignore")
    d.to_parquet(EXTRA, index=False)
    print(f"extra table: {d.storm_id.nunique()} storms, {len(d):,} pairs, {d.fips.nunique():,} counties, "
          f"{int((d.y > 0.2).sum()):,} severe -> {EXTRA}")
    print(d.groupby(["storm_id", "name"]).agg(pairs=("y", "size"), median_y=("y", "median"),
                                              max_y=("y", "max")).round(3).to_string())


# ------------------------------------------------------------------ stage 2: honest features

def retrying_requests(tries=6):
    """NHC's servers sometimes drop the connection; retry every request a few times."""
    import time
    import requests
    if getattr(requests.get, "_retrying", False):
        return
    plain = requests.get

    def get(*a, **k):
        for i in range(tries):
            try:
                return plain(*a, **k)
            except requests.RequestException:
                if i == tries - 1:
                    raise
                time.sleep(5 * (i + 1))
    get._retrying = True
    requests.get = get


def stage_features():
    retrying_requests()
    import extra_data as ed
    import forecast_features
    from history_features import DAILY, history_features
    d = pd.read_parquet(EXTRA)

    forecast_features.main(36, table=EXTRA, suffix="_extra")

    out_s = CNN / "extra_storm_county_extra.parquet"
    if not out_s.exists():
        counties = op.load_counties()
        counties = counties[counties.fips.isin(d.fips.unique())].reset_index(drop=True)
        soil = []
        for sid, g in d.groupby("storm_id"):          # early HRRR versions may lack the soil field
            try:
                soil.append(ed.soil_features(g))
            except Exception as e:
                print(f"soil moisture unavailable for {sid}: {e!r}"[:160])
                soil.append(g[["storm_id", "fips"]].drop_duplicates().assign(soil_moisture=np.nan))
        es = ed.nhc_features(d, counties).merge(pd.concat(soil), on=["storm_id", "fips"], how="outer")
        es.to_parquet(out_s, index=False)

    out_c = CNN / "extra_county_extra.parquet"
    if not out_c.exists():
        have = set(pd.read_parquet(CNN / "extra_county.parquet").fips)
        counties = op.load_counties()
        counties = counties[counties.fips.isin(set(d.fips) - have)].reset_index(drop=True)
        print(f"county features for {len(counties)} new counties", flush=True)
        ec = pd.DataFrame(index=counties.fips.values)
        if len(counties):
            for p in [ed.eia_features(counties), ed.svi_features(), ed.transmission_features(counties),
                      ed.coast_features(counties), ed.dem_features(counties)]:
                ec = ec.join(p)
        ec.index.name = "fips"
        ec.reset_index().to_parquet(out_c, index=False)

    out_h = CNN / "history_storm_county_extra.parquet"
    if not out_h.exists():
        # every storm's window (the 46 and the extra ones) is left out of the ordinary days
        both = pd.concat([pd.read_parquet(MAIN), d], ignore_index=True)
        daily = pd.read_parquet(DAILY)
        if DAILY_EXTRA.exists():
            daily = pd.concat([daily, pd.read_parquet(DAILY_EXTRA)], ignore_index=True)
        h = history_features(both, daily)
        h[h.storm_id.isin(d.storm_id.unique())].to_parquet(out_h, index=False)
        print(f"history features -> {out_h}")


# ------------------------------------------------------------------ stage 3: evaluation

def load_all():
    """The 46-storm table and the extra storms, each with its honest features, stacked."""
    from evaluate import EXTRA_COUNTY, NHC_FEATS, load_extras
    from forecast_features import FC_NHC
    from history_features import HIST
    main, extra_cols = load_extras(pd.read_parquet(MAIN))
    main = main.merge(pd.read_parquet(CNN / "history_storm_county.parquet")[["storm_id", "fips"] + HIST],
                      on=["storm_id", "fips"], how="left")
    x = pd.read_parquet(EXTRA)
    county = pd.concat([pd.read_parquet(CNN / "extra_county.parquet"),
                        pd.read_parquet(CNN / "extra_county_extra.parquet")]).drop_duplicates("fips")
    x = x.merge(county[["fips"] + EXTRA_COUNTY], on="fips", how="left")
    es = pd.read_parquet(CNN / "extra_storm_county_extra.parquet").drop(columns=["nhc_advisory"], errors="ignore")
    x = x.merge(es, on=["storm_id", "fips"], how="left")
    x[NHC_FEATS] = x[NHC_FEATS].fillna(0)
    fc = pd.read_parquet(CNN / "forecast_storm_county_extra.parquet").drop(columns=["fc_advisory_issued"])
    x = x.merge(fc, on=["storm_id", "fips"], how="left")
    x[FC_NHC] = x[FC_NHC].fillna(0)
    x = x.merge(pd.read_parquet(CNN / "history_storm_county_extra.parquet")[["storm_id", "fips"] + HIST],
                on=["storm_id", "fips"], how="left")
    main["extra_storm"], x["extra_storm"] = False, True
    return pd.concat([main, x], ignore_index=True), extra_cols


def stage_eval():
    from joblib import Parallel, delayed
    from evaluate import feature_sets, run_fold
    from history_features import HIST
    OUT.mkdir(exist_ok=True)
    d, extra_cols = load_all()
    feats = feature_sets(extra_cols, {})["F"]["feats"] + HIST
    print(d.groupby("extra_storm")[feats].apply(lambda g: g.isna().mean()).T.round(3).to_string())
    old = sorted(d.loc[~d.extra_storm, "storm_id"].unique())
    new = sorted(d.loc[d.extra_storm, "storm_id"].unique())

    def fold(train_storms, held):
        sub = d[d.storm_id.isin(train_storms) | (d.storm_id == held)]
        return run_fold(sub, held, "x", {"feats": feats}, {})
    jobs = [("46 storms", h, old) for h in old] + [("all storms", h, old + new) for h in old + new]
    res = Parallel(n_jobs=8)(delayed(fold)(tr, h) for _, h, tr in jobs)
    per = pd.DataFrame([dict(r[0], training=j[0]) for r, j in zip(res, jobs)])
    preds = pd.concat([r[1].assign(training=j[0]) for r, j in zip(res, jobs)], ignore_index=True)
    per.to_parquet(OUT / "per_storm.parquet", index=False)
    preds.to_parquet(OUT / "predictions.parquet", index=False)

    a = per[per.training == "46 storms"].set_index("held_out")
    b = per[per.training == "all storms"].set_index("held_out")
    diff = (b.spearman.reindex(old) - a.spearman.reindex(old)).dropna().to_numpy()
    bs = np.random.default_rng(0).choice(diff, (4000, len(diff))).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"\non the original 46 storms: rho {a.spearman.mean():.3f} (trained on 46) -> "
          f"{b.spearman.reindex(old).mean():.3f} (trained on all {len(old) + len(new)}), "
          f"change {diff.mean():+.4f} ({lo:+.4f} to {hi:+.4f}), {int((diff > 0).sum())}/{len(diff)} storms better")
    print(f"MAE on the 46: {a.mae.mean():.4f} -> {b.mae.reindex(old).mean():.4f}")
    print(f"extra storms, held out one at a time: rho {b.spearman.reindex(new).mean():.3f}, "
          f"MAE {b.mae.reindex(new).mean():.4f}")
    names = d.drop_duplicates("storm_id").set_index("storm_id").name
    print(b.loc[new, ["n_test", "spearman", "mae"]].join(names).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["table", "features", "eval", "all"])
    st = ap.parse_args().stage
    if st in ("table", "all"):
        stage_table()
    if st in ("features", "all"):
        stage_features()
    if st in ("eval", "all"):
        stage_eval()
