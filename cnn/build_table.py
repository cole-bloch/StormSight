"""Rebuild the leave-one-storm-out modeling table (46 storms, ~10.6k county-storm pairs) used by
data_sufficiency.ipynb and save it to data/processed/modeling_table.parquet.

Same rules as the notebook (track trimmed to >= 34 kt, 300 km buffer, cleaned EAGLE-I peaks,
Sentinel-2 status from the cached Earth Engine checks). Differences: EAGLE-I always comes from the
public figshare release, and each yearly CSV is downloaded, scanned and deleted in turn so the
raw files never need ~12 GB of disk at once (pass --keep-raw to keep them).

    .venv/bin/python cnn/build_table.py
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op

YEARS = range(2014, 2026)
USABLE = ["observed", "likely_zero"]
OUT = op.PROC / "modeling_table.parquet"
FS_DIR = op.RAW / "eaglei_figshare"

FEAT_A = ["dist_km", "signed_dist_km", "speed_kmh", "vmax_kt_near", "pmin_mb_near", "r34_max_near", "r50_max_near",
          "r64_max_near", "in_r34", "in_r50", "in_r64", "track_vmax_kt", "landfall_vmax_kt", "landfall_pmin_mb",
          "dist_landfall_km", "log_customers", "log_pop_density"]
FEAT_NDVI = ["ndvi_mean", "veg_frac", "low_frac", "valid_frac"]


def figshare_files():
    api = requests.get("https://api.figshare.com/v2/articles/24237376", timeout=60).json()
    return {f["name"]: f for f in api["files"]}


def fetch(f):
    dest = FS_DIR / f["name"]
    if dest.exists() and dest.stat().st_size == f["size"]:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.md5()
    with requests.get(f["download_url"], stream=True, timeout=600) as r, open(dest, "wb") as out:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 22):
            out.write(chunk)
            h.update(chunk)
    assert h.hexdigest() == f["computed_md5"], f"MD5 mismatch for {dest}"
    return dest


def main(keep_raw=False):
    hurdat, _ = op.parse_hurdat2(op.latest_hurdat2())
    counties = op.load_counties()
    fixes = op.track_fixes(hurdat)
    storms = op.select_storms(fixes, counties, YEARS)
    denom, _ = op.load_denominators()
    pairs = op.build_pairs(storms, fixes, counties, min_kt=34)
    print(f"{len(storms)} storms, {len(pairs):,} pairs")

    fs = figshare_files()
    rows, seen, rng = [], {}, {}
    for y in sorted(set(storms.year)):
        name = f"eaglei_outages_{y}.csv"
        if name not in fs:
            continue
        ys, yp = storms[storms.year == y], pairs[pairs.year == y]
        wins = list(zip(ys.win_start, ys.win_end))
        path = FS_DIR / name
        # scan_eaglei's cache key needs the file's size; a placeholder of the right size is not enough,
        # so download whenever the cached scan is missing.
        print(f"EAGLE-I {y}: downloading {fs[name]['size'] / 1e9:.2f} GB", flush=True)
        path = fetch(fs[name])
        r, meta = op.scan_eaglei(y, path, set(yp.fips), wins)
        if not keep_raw:
            path.unlink()
        rows.append(r)
        seen[y] = set(meta["fips_seen"])
        rng[y] = (meta["first_time"], meta["last_time"])
    lab = op.build_labels(pairs, pd.concat(rows, ignore_index=True), seen, rng, denom)
    lab = lab.merge(counties[["fips", "cx", "cy"]], on="fips")

    # Storm-level availability, as in the notebook: labels present and window not truncated.
    by_storm = lab.groupby("storm_id").agg(observed=("label_status", lambda s: (s == "observed").mean()),
                                           truncated=("window_truncated", "any"))
    labelled = by_storm[(by_storm.observed > 0) & ~by_storm.truncated].index

    s2 = pd.concat([pd.read_parquet(p) for p in sorted((op.PROC / "s2_cache").glob("*.parquet"))], ignore_index=True)
    s2_tbl = s2.groupby("storm_id").agg(scenes_median=("n_scenes", "median"))
    s2_ok = s2_tbl[s2_tbl.scenes_median > 0].index           # not "DROP: no Sentinel-2 before landfall"

    d = lab[lab.storm_id.isin(labelled.intersection(s2_ok)) & lab.label_status.isin(USABLE)
            & ~lab.window_truncated].copy()
    d = d.merge(s2.drop(columns=["s2_product"]), on=["storm_id", "fips"], how="left")
    d["y"] = d.peak_frac.clip(0, 1)
    d["signed_dist_km"] = d.side * d.dist_km
    for r in ("r34", "r50", "r64"):
        d[f"in_{r}"] = (d.dist_km <= d[f"{r}_max_near"]).astype(float)
    d["log_customers"] = np.log10(d.customers)
    d["log_pop_density"] = np.log10(d["pop"] / (d.ALAND / 1e6) + 1)
    d["landfall_vmax_kt"] = d.landfall_vmax_kt.astype(float)
    d["landfall_pmin_mb"] = d.landfall_pmin_mb.astype(float)
    d = d.drop(columns=["geometry"], errors="ignore")
    d.to_parquet(OUT, index=False)
    print(f"modeling table: {d.storm_id.nunique()} storms, {len(d):,} pairs, {d.fips.nunique():,} counties, "
          f"{int((d.y > 0.2).sum()):,} severe -> {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-raw", action="store_true")
    main(ap.parse_args().keep_raw)
