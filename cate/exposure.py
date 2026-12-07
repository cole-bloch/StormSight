"""Which counties were inside the 34 / 50 / 64 kt wind zone of each storm (the "treatment" for the CATE score).

Three versions per (storm, county), each a yes/no for 34, 50 and 64 kt:

    noaa_k34 ...      NOAA's after-the-fact record (HURDAT2 wind radii, four quadrants, interpolated in time and around
                      the compass exactly as boundary/labels.py wind_mask does), checked every hour from 72 h before
                      landfall to the end of the outage window. This is the treatment used to score the outage model.
    noaaf_k34 ...     the same record, but only at the 3-hourly satellite frame times the U-Net has (72 h before to
                      36 h after landfall). Like-for-like yardstick for the U-Net.
    unet_k34 ...      Anthony's U-Net (boundary/, saved maps pred_v4/): the county centroid's pixel has ring probability
                      >= 0.5 in at least one frame. Every frame was drawn by a U-Net that never saw that storm.

The county is its centroid (cnn/radii_features.py county_latlon). Nothing here is a forecast: it is used to measure
models, not as a model input.

    .venv/bin/python cate/exposure.py [PRED_DIR]   -> cate/data/exposure.parquet
    PRED_DIR = folder with the U-Net maps (default data/processed/boundary/pred_v4; they are not in git)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / "cnn")]
from radii_features import county_latlon  # noqa: E402

_spec = importlib.util.spec_from_file_location("boundary_common", ROOT / "boundary/common.py")
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

KTS = (34, 50, 64)
KEY = ["storm_id", "fips"]


def polar(lat0, lon0, lat, lon):
    """Distance (km) and compass bearing (degrees) of points from a centre (as boundary/labels.py polar)."""
    p1, p2 = np.radians(lat0), np.radians(lat)
    dl = np.radians(lon - lon0)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    brg = np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))
    return dist, brg % 360


def inside(s, dist, brg, kt):
    """boundary/labels.py wind_mask at points."""
    r = np.nan_to_num(np.array([s[f"r{kt}_{q}"] for q in ("ne", "se", "sw", "nw")], float)) * bc.NM_KM
    if r.max() <= 0:
        return np.zeros(dist.shape, bool)
    return dist < np.interp(brg, [-45, 45, 135, 225, 315, 405], [r[3], r[0], r[1], r[2], r[3], r[0]])


def noaa_exposure(tr, times, clat, clon):
    """Counties inside NOAA's K-kt ring at any of `times` (tr = this storm's best track)."""
    out = {kt: np.zeros(len(clat), bool) for kt in KTS}
    for t in times:
        if not (tr.time.iloc[0] <= t <= tr.time.iloc[-1]):
            continue
        x = (tr.time - t).dt.total_seconds().to_numpy() / 3600.0
        s = {}
        for c in ["lat", "lon", *bc.RADII]:
            v = tr[c].to_numpy(float)
            ok = ~np.isnan(v)
            s[c] = float(np.interp(0.0, x[ok], v[ok])) if ok.any() else np.nan
        dist, brg = polar(s["lat"], s["lon"], clat, clon)
        for kt in KTS:
            out[kt] |= inside(s, dist, brg, kt)
    return out


def main(pred_dir):
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["landfall_time", "win_end"])
    met = pd.read_parquet(ROOT / "data/processed/boundary/metrics_v4.parquet", columns=["storm_id", "time"])
    tracks = bc.best_tracks()
    LAT, LON, _ = bc.grid()
    rows, missing = [], 0
    for sid, g in mt.groupby("storm_id", sort=True):
        fips = g.fips.to_numpy()
        clat, clon = county_latlon(fips)
        tr = tracks[tracks.storm_id == sid].sort_values("time")
        lf, end = pd.Timestamp(g.landfall_time.iloc[0]), pd.Timestamp(g.win_end.iloc[0])
        hourly = pd.date_range(lf - pd.Timedelta(hours=72), end, freq="1h")
        frames = pd.to_datetime(met.time[met.storm_id == sid]).sort_values()
        full, atf = noaa_exposure(tr, hourly, clat, clon), noaa_exposure(tr, frames, clat, clon)
        i = np.clip(np.rint((LAT[0] - clat) / bc.STEP).astype(int), 0, len(LAT) - 1)
        j = np.clip(np.rint((clon - LON[0]) / bc.STEP).astype(int), 0, len(LON) - 1)
        in_box = (clat <= LAT[0]) & (clat >= LAT[-1]) & (clon >= LON[0]) & (clon <= LON[-1])
        un = {kt: np.zeros(len(fips)) for kt in KTS}
        n = 0
        for t in frames:
            f = pred_dir / f"{t:%Y%m%d%H}.npz"
            if not f.exists():
                missing += 1
                continue
            z = np.load(f)
            n += 1
            for kt in KTS:
                un[kt] = np.maximum(un[kt], z[f"wind{kt}"][i, j] / 255.0)
        out = pd.DataFrame({"storm_id": sid, "fips": fips, "n_frames": n})
        for kt in KTS:
            out[f"noaa_k{kt}"], out[f"noaaf_k{kt}"] = full[kt], atf[kt]
            out[f"unet_p{kt}"] = np.where(in_box & (n > 0), un[kt], np.nan)
            out[f"unet_k{kt}"] = out[f"unet_p{kt}"] >= 0.5
        rows.append(out)
    d = pd.concat(rows, ignore_index=True)
    assert len(d) == len(mt) == 10567 and not d.duplicated(KEY).any()
    for a, b in ((50, 34), (64, 50)):                      # NOAA's rings are nested
        assert not (d[f"noaa_k{a}"] & ~d[f"noaa_k{b}"]).any()
    (HERE / "data").mkdir(exist_ok=True)
    d.to_parquet(HERE / "data/exposure.parquet", index=False)
    print(f"{len(d)} pairs, {d.storm_id.nunique()} storms, {missing} U-Net frames missing")
    for kt in KTS:
        a, b, u = d[f"noaa_k{kt}"], d[f"noaaf_k{kt}"], d[f"unet_k{kt}"]
        print(f"{kt} kt: NOAA all hours {a.sum():5d} pairs in {d.storm_id[a].nunique():2d} storms | NOAA at frame times "
              f"{b.sum():5d} | U-Net {u.sum():5d} | U-Net vs NOAA at frame times: agree {100 * (u == b).mean():.1f}%, "
              f"of NOAA's {100 * (u & b).sum() / max(b.sum(), 1):.0f}% found, of U-Net's {100 * (u & b).sum() / max(u.sum(), 1):.0f}% right")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed/boundary/pred_v4")
