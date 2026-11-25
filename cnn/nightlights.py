"""Outage maps from space: where the lights went out after each storm (NASA Black Marble).

EAGLE-I gives one outage number per county per storm, about 10,500 numbers in total, and that is
too few for a CNN to learn from. NASA's Black Marble product (VIIRS, VNP46A2) photographs the
Earth's night lights every night at about 500 m, corrected for moonlight and viewing angle. When a
neighbourhood loses power, its lights disappear, so comparing the nights just after a storm with
the month before it gives an outage map with thousands of separate places per storm.

Labels (this script, --stage labels): for each storm,
    before   the monthly cloud-free composite (VNP46A3, all angles, snow free) for the calendar month
             before landfall: the normal brightness of every 500 m pixel
    after    the daily nights (VNP46A2, BRDF corrected, not gap filled) for the first 6 nights that
             start at least 3 hours after landfall; a pixel's night counts only if it is high
             quality and confidently or probably clear of cloud
    loss     1 - (after / before), from the median of the first two clear nights, kept only for
             pixels that are normally lit (at least 5 nW/cm^2/sr) and clipped to 0..1
Pixels are then pooled into the 3 km HRRR grid cells (brightness-weighted), and summed into counties
to check the night-light outage against EAGLE-I.

Night-light labels describe what happened, so they are used only as training answers, never as
inputs; everything the models see is honest forecast-time information.

    .venv/bin/python cnn/nightlights.py --stage labels
Outputs in data/processed/cnn/nightlights/: <storm_id>.parquet (one row per lit HRRR cell),
and nl_county.parquet / nl_validation.csv (county check against EAGLE-I)
"""
import argparse
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op

warnings.filterwarnings("ignore")
CNN = op.PROC / "cnn"
OUT = CNN / "nightlights"
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
GRID = "HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/"
LIT = 5.0                      # nW/cm^2/sr: below this a pixel is too dark to measure an outage
NIGHTS = 6
OVERPASS_UTC_H = 7             # Suomi-NPP crosses the US around 1:30 am local, about 06-08 UTC
PRE_NIGHTS, PRE_LAST = 14, 3   # "before": median of clear nights 3 to 16 days before landfall
PROMPT = 1                     # use a pixel only if it had a clear night within 2 nights of the storm passing
NIGHT_FIELDS = ["DNB_BRDF-Corrected_NTL", "Mandatory_Quality_Flag", "QF_Cloud_Mask"]


def clear_values(n, iy, ix):
    """Radiance at the given pixels where the night is high quality and clear, otherwise NaN."""
    v = n["DNB_BRDF-Corrected_NTL"][iy, ix].astype(np.float32)
    qf = n["QF_Cloud_Mask"][iy, ix]
    ok = (n["Mandatory_Quality_Flag"][iy, ix] == 0) & (((qf >> 6) & 3) <= 1) & (qf != 65535) & (v >= 0)
    return np.where(ok, v, np.nan)


def token():
    r = requests.post("https://urs.earthdata.nasa.gov/api/users/find_or_create_token",
                      auth=requests.utils.get_netrc_auth("https://urs.earthdata.nasa.gov"), timeout=60)
    r.raise_for_status()
    return r.json()["access_token"]


def granules(short, start, end, bbox):
    r = requests.get(CMR, params={"short_name": short, "temporal": f"{start:%Y-%m-%dT%H:%M:%SZ},{end:%Y-%m-%dT%H:%M:%SZ}",
                                  "bounding_box": ",".join(map(str, bbox)), "page_size": 200}, timeout=60)
    r.raise_for_status()
    out = []
    for e in r.json()["feed"]["entry"]:
        href = next((l["href"] for l in e["links"] if l["href"].startswith("https") and l["href"].endswith(".h5")), None)
        if href:
            name = href.rsplit("/", 1)[1]
            out.append({"name": name, "href": href, "tile": name.split(".")[2], "date": name.split(".")[1][1:]})
    return pd.DataFrame(out)


def fetch(href, tok, fields):
    """Download one HDF5 file to a temporary place, read the wanted fields, delete it."""
    import h5py
    for attempt in range(4):
        try:
            with tempfile.NamedTemporaryFile(suffix=".h5", dir=OUT) as tmp:
                with requests.get(href, headers={"Authorization": f"Bearer {tok}"}, stream=True, timeout=(20, 60)) as r:
                    r.raise_for_status()
                    for chunk in r.iter_content(1 << 22):
                        tmp.write(chunk)
                tmp.flush()
                with h5py.File(tmp.name) as f:
                    return {k: f[GRID + k][()] for k in fields}
        except Exception:
            if attempt == 3:
                raise


def storm_labels(sid, arrivals, bbox, tok, cells, cty):
    """Night-light loss for one storm, pooled into HRRR cells. arrivals: fips -> time the storm passed
    closest to that county. Each pixel's 'after' nights start with the first overpass at least 3 hours
    after the storm passed its county. Returns a DataFrame (or None)."""
    import geopandas as gpd
    t0 = min(arrivals.values()) + pd.Timedelta(hours=3)
    t1 = max(arrivals.values()) + pd.Timedelta(hours=3)
    first = (t0 - pd.Timedelta(hours=OVERPASS_UTC_H)).normalize() + pd.Timedelta(days=1)
    n_nights = int(np.ceil((t1 - t0) / pd.Timedelta(days=1))) + NIGHTS
    dates = [first + pd.Timedelta(days=j) for j in range(n_nights)]
    nights = granules("VNP46A2", first, dates[-1] + pd.Timedelta(hours=23), bbox)
    landfall = min(arrivals.values())
    month = (landfall.normalize().replace(day=1) - pd.Timedelta(days=1)).replace(day=1)
    base = granules("VNP46A3", month + pd.Timedelta(days=1), month + pd.Timedelta(days=20), bbox)
    if nights.empty or base.empty:
        return None
    base = base[base.date == f"{month:%Y%j}"]
    pre_dates = [landfall.normalize() - pd.Timedelta(days=j) for j in range(PRE_LAST, PRE_LAST + PRE_NIGHTS)]
    pre = granules("VNP46A2", pre_dates[-1], pre_dates[0] + pd.Timedelta(hours=23), bbox)
    # which HRRR cells belong to which affected county, and the first usable night for each
    box = (cells.lon >= bbox[0] - 0.1) & (cells.lon <= bbox[2] + 0.1) & (cells.lat >= bbox[1] - 0.1) & (cells.lat <= bbox[3] + 0.1)
    idx = np.where(box)[0]
    pts = gpd.GeoDataFrame({"cell": idx}, geometry=gpd.points_from_xy(cells.lon[idx], cells.lat[idx]), crs=4326)
    hit = gpd.sjoin(pts, cty.loc[list(arrivals)].reset_index()[["fips", "geometry"]], predicate="within")
    overpass = np.array([d_ + pd.Timedelta(hours=OVERPASS_UTC_H) for d_ in dates])
    k0_by_fips = {f: int(np.searchsorted(overpass, t + pd.Timedelta(hours=3))) for f, t in arrivals.items()}
    cell_k0 = pd.Series(hit.fips.map(k0_by_fips).values, index=hit.cell.values)
    cell_k0 = cell_k0[~cell_k0.index.duplicated()]
    cell_fips = pd.Series(hit.fips.values, index=hit.cell.values)
    cell_fips = cell_fips[~cell_fips.index.duplicated()]
    rows = []
    for tile in sorted(set(nights.tile) & set(base.tile)):
        b = fetch(base[base.tile == tile].href.iloc[0], tok, ["AllAngle_Composite_Snow_Free", "lat", "lon"])
        B = b["AllAngle_Composite_Snow_Free"].astype(np.float32)
        B[(B < 0) | ~np.isfinite(B)] = np.nan
        iy, ix = np.where(B >= LIT)
        lat, lon = b["lat"][iy], b["lon"][ix]
        cell = cells.query(lat, lon)
        keep = np.isin(cell, cell_k0.index.values)
        if not keep.any():
            continue
        iy, ix, lat, lon, cell = iy[keep], ix[keep], lat[keep], lon[keep], cell[keep]
        k0 = cell_k0.loc[cell].to_numpy()
        P = np.full((len(pre_dates), len(iy)), np.nan, np.float32)
        for _, g in pre[pre.tile == tile].iterrows():
            day = pd.Timestamp(pd.to_datetime(g.date, format="%Y%j"))
            if day in pre_dates:
                P[pre_dates.index(day)] = clear_values(fetch(g.href, tok, NIGHT_FIELDS), iy, ix)
        n_pre = np.isfinite(P).sum(0)
        before = np.where(n_pre >= 3, np.nanmedian(P, axis=0), B[iy, ix])     # monthly composite as fallback
        tn = nights[nights.tile == tile]
        V = np.full((n_nights, len(iy)), np.nan, np.float32)
        for _, g in tn.iterrows():
            day = pd.Timestamp(pd.to_datetime(g.date, format="%Y%j"))
            if day not in dates:                        # the search can return a neighbouring day
                continue
            j = dates.index(day)
            V[j] = clear_values(fetch(g.href, tok, NIGHT_FIELDS), iy, ix)
        V[np.arange(n_nights)[:, None] < k0[None]] = np.nan            # before the storm reached this county
        V[np.arange(n_nights)[:, None] >= (k0 + NIGHTS)[None]] = np.nan   # only the first NIGHTS nights after it
        order = np.argsort(np.isnan(V), axis=0, kind="stable")
        post = np.nanmedian(np.take_along_axis(V, order[:2], axis=0), axis=0)
        n_clear = np.isfinite(V).sum(0)
        first_night = np.where(n_clear > 0, np.argmax(np.isfinite(V), axis=0) - k0, -1)
        loss = np.clip(1 - post / before, -1, 1)          # brighter-than-usual allowed, so noise averages out
        ok = np.isfinite(loss) & (before >= LIT)
        rows.append(pd.DataFrame({"cell": cell[ok], "base": before[ok], "loss": loss[ok], "n_clear": n_clear[ok],
                                  "first_night": first_night[ok], "nightly_base": (n_pre >= 3)[ok]}))
    if not rows:
        return None
    px = pd.concat(rows, ignore_index=True)
    px = px[(px.first_night >= 0) & (px.first_night <= PROMPT)]       # measured before restoration got far
    if px.empty:
        return None
    px["wl"] = px.base * px.loss
    c = px.groupby("cell").agg(base=("base", "sum"), wl=("wl", "sum"), n_px=("loss", "size"),
                               first_night=("first_night", "median"), nightly_base=("nightly_base", "mean")).reset_index()
    c["loss"] = (c.wl / c.base).clip(0, 1)
    c["fips"] = cell_fips.loc[c.cell].values
    return c.drop(columns="wl").assign(storm_id=sid)


class Cells:
    """Nearest HRRR grid cell for a set of points."""

    def __init__(self):
        from scipy.spatial import cKDTree
        g = np.load(CNN / "hrrr/grid.npz")
        self.lat, lon = g["lat"].ravel(), g["lon"].ravel()
        self.lon = np.where(lon > 180, lon - 360, lon)
        self.c = np.cos(np.radians(32))
        self.tree = cKDTree(np.c_[self.lat, self.lon * self.c])

    def query(self, lat, lon):
        return self.tree.query(np.c_[lat, lon * self.c])[1]


def county_check(cells=None):
    """Brightness-weighted night-light loss per county, compared with EAGLE-I within each storm."""
    from scipy.stats import spearmanr
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    rows = []
    for f in sorted(OUT.glob("AL*.parquet")):
        c = pd.read_parquet(f)
        c["wl"] = c.base * c.loss
        g = c.groupby("fips").agg(base=("base", "sum"), wl=("wl", "sum"), n_cells=("cell", "size")).reset_index()
        rows.append(g.assign(storm_id=f.stem, nl_loss=g.wl / g.base).drop(columns="wl"))
    nl = pd.concat(rows, ignore_index=True)
    nl.to_parquet(OUT / "nl_county.parquet", index=False)
    m = d[["storm_id", "fips", "y", "name"]].merge(nl, on=["storm_id", "fips"])
    per = []
    for sid, g in m.groupby("storm_id"):
        if len(g) >= 10 and g.y.nunique() > 1:
            per.append({"storm_id": sid, "name": g.name.iloc[0], "counties": len(g),
                        "spearman": spearmanr(g.y, g.nl_loss).statistic,
                        "mean_y": g.y.mean(), "mean_nl_loss": g.nl_loss.mean()})
    per = pd.DataFrame(per).sort_values("spearman")
    per.to_csv(OUT / "nl_validation.csv", index=False)
    print(per.round(3).to_string(index=False))
    print(f"mean within-storm Spearman (night lights vs EAGLE-I): {per.spearman.mean():.3f} over {len(per)} storms; "
          f"{m.fips.nunique()} counties, {len(m)} county-storm pairs with night-light data")


def stage_labels(workers=3):
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    cty = op.load_counties().to_crs(4326).set_index("fips")
    cells = Cells()
    tok = token()
    storms = {sid: dict(zip(g.fips, pd.to_datetime(g.time_near))) for sid, g in d.groupby("storm_id")}

    def job(item):
        sid, arrivals = item
        out = OUT / f"{sid}.parquet"
        if out.exists():
            return f"{sid}: done before"
        b = cty.loc[list(arrivals)].total_bounds
        try:
            c = storm_labels(sid, arrivals, [round(x, 3) for x in b], tok, cells, cty)
        except Exception as e:
            return f"{sid}: failed {e!r}"
        if c is None:
            return f"{sid}: no night-light files"
        c.to_parquet(out, index=False)
        return f"{sid}: {len(c):,} lit cells, brightness-weighted loss {np.average(c.loss, weights=c.base):.3f}"

    from concurrent.futures import as_completed
    with ThreadPoolExecutor(workers) as ex:
        for fu in as_completed([ex.submit(job, it) for it in storms.items()]):
            print(fu.result(), flush=True)
    county_check(cells)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["labels", "check"], required=True)
    a = ap.parse_args()
    stage_labels() if a.stage == "labels" else county_check()
