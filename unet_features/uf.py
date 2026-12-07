"""U-Net and NOAA storm-outline inputs for the outage model (PLAN.md sections 3, 5 and 8).

For each (storm, county): frame f = the latest U-Net frame of that storm with time <= issued - 1 h. If f is more than
6 h old, every outline input is NaN. Only the U-Net's saved outputs are read (metrics_v4.parquet); the U-Net itself is
never run. Every frame was drawn by a U-Net that never saw that storm (5 folds by storm, folds.csv).

    u_r34_km u_r50_km u_r64_km u_rshield_km   ring / cloud-shield size as an equivalent radius, sqrt(area / pi)
    u_r34_chg12 u_r64_chg12                    radius at f minus radius 12 h earlier
    u_m34 u_m50 u_m64                          radius minus rc_dist_km (> 0: county inside the ring along NHC's track)
    u_dist_now_km                              county centroid to the U-Net's own centre at f
    u_age_h                                    age of f at the advisory issue time
    n_*                                        the same from NOAA's after-the-fact record (labels.parquet): NOT honest,
                                               a yardstick only
    placebo                                    the STATE inputs of another storm (one fixed permutation), same hours
                                               before landfall; u_dist_now_km shuffled between counties of the storm
    m_p34 m_p50 m_p64 (extra, not in the plan) the U-Net's ring probability at the county's own pixel at f, from the
                                               saved maps pred_v4/ (shape-aware; only where the maps are on disk)

    .venv/bin/python unet_features/uf.py [L12_pc]      runs the PLAN section 8 checks 2-5 and prints them
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model_fixes"))
from common import KEY, features, load  # noqa: E402  (puts cnn/ and the repo root on sys.path)
from radii_features import county_latlon  # noqa: E402

B = ROOT / "data/processed/boundary"
MAX_AGE_H, GAP_H = 6.0, 1.0
RINGS = ("34", "50", "64")
STATE = ["u_r34_km", "u_r50_km", "u_r64_km", "u_rshield_km", "u_r34_chg12", "u_r64_chg12", "u_age_h"]
PLACE = ["u_m34", "u_m50", "u_m64", "u_dist_now_km"]
UNET = STATE + PLACE
NOAA = [c.replace("u_", "n_", 1) for c in UNET]
MAPS = ["m_p34", "m_p50", "m_p64"]
NHC_NOW = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_p34", "rc_p50", "rc_p64"]


def _radius(km2):
    return np.sqrt(np.asarray(km2, float) / np.pi)


def frames():
    """One row per (storm, frame): U-Net radii and centre, NOAA radii and centre, and each one's change over 12 h."""
    m = pd.read_parquet(B / "metrics_v4.parquet", columns=["storm_id", "time", "hours_to_landfall", "track_lat", "track_lon",
                                                           "shield_pred_km2", "wind34_pred_km2", "wind50_pred_km2",
                                                           "wind64_pred_km2"])
    m["time"] = m.time.astype("datetime64[ns]")
    f = m[["storm_id", "time", "hours_to_landfall"]].copy()
    for k in RINGS:
        f[f"u_r{k}_km"] = _radius(m[f"wind{k}_pred_km2"])
    f["u_rshield_km"] = _radius(m.shield_pred_km2)
    f["u_lat"], f["u_lon"] = m.track_lat, m.track_lon
    lab = pd.read_parquet(B / "labels.parquet", columns=["storm_id", "time", "lat", "lon", "shield_km2", "wind34_km2",
                                                         "wind50_km2", "wind64_km2"])
    lab["time"] = lab.time.astype("datetime64[ns]")
    f = f.merge(lab, on=["storm_id", "time"], how="left", validate="one_to_one")
    for k in RINGS:
        f[f"n_r{k}_km"] = _radius(f.pop(f"wind{k}_km2"))
    f["n_rshield_km"] = _radius(f.pop("shield_km2"))
    f = f.rename(columns={"lat": "n_lat", "lon": "n_lon"})
    prev = f[["storm_id", "time"] + [f"{p}_r{k}_km" for p in "un" for k in ("34", "64")]].copy()
    prev["time"] = prev.time + pd.Timedelta(hours=12)
    f = f.merge(prev, on=["storm_id", "time"], how="left", suffixes=("", "_prev"), validate="one_to_one")
    for p in "un":
        for k in ("34", "64"):
            f[f"{p}_r{k}_chg12"] = f[f"{p}_r{k}_km"] - f.pop(f"{p}_r{k}_km_prev")
    return f.sort_values(["time", "storm_id"]).reset_index(drop=True)


def _gc_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def _map_probs(t, clat, clon, pred_dir):
    """Ring probabilities at the counties' pixels in the saved U-Net map of frame time t (NaN if the map is missing)."""
    import importlib.util
    global _BC
    if "_BC" not in globals():
        sp = importlib.util.spec_from_file_location("boundary_common", ROOT / "boundary/common.py")
        _BC = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(_BC)
    f = pred_dir / f"{pd.Timestamp(t):%Y%m%d%H}.npz"
    if not f.exists():
        return np.full((3, len(clat)), np.nan)
    LAT, LON, _ = _BC.grid()
    i = np.clip(np.rint((LAT[0] - clat) / _BC.STEP).astype(int), 0, len(LAT) - 1)
    j = np.clip(np.rint((clon - LON[0]) / _BC.STEP).astype(int), 0, len(LON) - 1)
    z = np.load(f)
    return np.stack([z[f"wind{k}"][i, j] / 255.0 for k in RINGS])


def build(d, pred_dir=None):
    """d: a model table (needs storm_id, fips, issued, rc_dist_km). Returns d's KEY plus UNET, NOAA, the placebo
    columns (same names with suffix _pl), MAPS (if pred_dir has the saved maps) and the frame bookkeeping."""
    fr = frames()
    o = d[KEY + ["issued", "rc_dist_km"]].copy()
    o["row"] = np.arange(len(o))
    o["cut"] = pd.to_datetime(o.issued).astype("datetime64[ns]") - pd.Timedelta(hours=GAP_H)
    has = o.cut.notna()
    a = pd.merge_asof(o[has].sort_values("cut"), fr.rename(columns={"time": "frame_time"}), left_on="cut",
                      right_on="frame_time", by="storm_id", direction="backward")
    o = o.merge(a.drop(columns=KEY + ["issued", "rc_dist_km", "cut"]), on="row", how="left", validate="one_to_one")
    o = o.sort_values("row").reset_index(drop=True)
    assert (o.storm_id.values == d.storm_id.values).all() and (o.fips.values == d.fips.values).all()
    # check 3, no look-ahead: the frame is at least 1 h older than the advisory
    got = o.frame_time.notna()
    assert (o.frame_time[got] <= pd.to_datetime(o.issued[got]) - pd.Timedelta(hours=GAP_H)).all()
    # age counted from the cut-off (issued - 1 h): reproduces the plan's measured 88.2% coverage and median age 2 h
    o["u_age_h"] = (pd.to_datetime(o.issued) - pd.Timedelta(hours=GAP_H) - o.frame_time).dt.total_seconds() / 3600
    fresh = (got & (o.u_age_h <= MAX_AGE_H)).to_numpy()
    o["n_age_h"] = o.u_age_h
    clat, clon = county_latlon(o.fips.to_numpy())
    for p in "un":
        for k in RINGS:
            o[f"{p}_m{k}"] = o[f"{p}_r{k}_km"] - o.rc_dist_km
        o[f"{p}_dist_now_km"] = _gc_km(clat, clon, o[f"{p}_lat"].to_numpy(float), o[f"{p}_lon"].to_numpy(float))
    o.loc[~fresh, UNET + NOAA] = np.nan

    # placebo: another storm's STATE at the same hours before landfall (one cycle through a fixed shuffle: no storm
    # can get itself); u_m* recomputed with this county's rc_dist_km; u_dist_now_km shuffled within the storm
    rng = np.random.default_rng(0)
    storms = np.array(sorted(d.storm_id.unique()))
    perm = rng.permutation(storms)
    donor = dict(zip(perm, np.roll(perm, -1)))
    by = {s: g.sort_values("hours_to_landfall") for s, g in fr.groupby("storm_id")}
    pl = pd.DataFrame(np.nan, index=o.index, columns=[c + "_pl" for c in UNET])
    for s in storms:
        rows = np.flatnonzero((o.storm_id == s).to_numpy() & fresh)
        if not len(rows) or donor[s] not in by:
            continue
        g = by[donor[s]]
        h = g.hours_to_landfall.to_numpy(float)
        j = np.abs(o.hours_to_landfall.to_numpy(float)[rows][:, None] - h[None, :]).argmin(1)
        for c in STATE[:-1]:
            pl.loc[rows, c + "_pl"] = g[c].to_numpy(float)[j]
        pl.loc[rows, "u_age_h_pl"] = o.u_age_h.to_numpy()[rows]             # the age is this advisory's, not a storm fact
        for k in RINGS:
            pl.loc[rows, f"u_m{k}_pl"] = pl.loc[rows, f"u_r{k}_km_pl"].to_numpy() - o.rc_dist_km.to_numpy()[rows]
        pl.loc[rows, "u_dist_now_km_pl"] = o.u_dist_now_km.to_numpy()[rows][rng.permutation(len(rows))]
    o = pd.concat([o, pl], axis=1)
    o["placebo_donor"] = o.storm_id.map(donor)

    if pred_dir is not None and Path(pred_dir).exists():
        P = np.full((len(o), 3), np.nan)
        ft = o.frame_time.to_numpy()
        for t in pd.unique(o.frame_time[fresh]):
            rows = np.flatnonzero(fresh & (ft == t))
            P[rows] = _map_probs(t, clat[rows], clon[rows], Path(pred_dir)).T
        for j, c in enumerate(MAPS):
            o[c] = P[:, j]
    keep = KEY + ["issued", "frame_time", "hours_to_landfall"] + UNET + NOAA + [c + "_pl" for c in UNET] + ["placebo_donor"]
    return o[keep + [c for c in MAPS if c in o]], fresh


def checks(d, o, fresh):
    """PLAN section 8, checks 2-5. Raises on failure; returns the printed lines."""
    from scipy.stats import spearmanr
    out = []
    assert len(o) == 10567 and not o.duplicated(KEY).any(), "feature table: not one row per (storm_id, fips)"
    out.append(f"check 2  rows {len(o)}, one per (storm, county); every pair has a frame: {bool(o.frame_time.notna().all())}; "
               f"frame at most 6 h old: {100 * fresh.mean():.1f}% of pairs (median age {np.nanmedian(o.u_age_h[fresh]):.0f} h)")
    out.append("         share NaN per input: " + ", ".join(f"{c} {100 * o[c].isna().mean():.1f}%" for c in UNET))
    got = o.frame_time.notna()
    assert (o.frame_time[got] <= pd.to_datetime(o.issued[got]) - pd.Timedelta(hours=GAP_H)).all()
    out.append("check 3  no look-ahead: every frame time <= issued - 1 h")
    folds = pd.read_csv(B / "folds.csv")
    miss = sorted(set(d.storm_id) - set(folds.storm_id))
    assert not miss, f"storms without a held-out U-Net fold: {miss}"
    out.append(f"check 4  all {d.storm_id.nunique()} storms are in folds.csv (each storm's frames come from a U-Net that never saw it)")
    fr = frames()
    r = spearmanr(fr.u_r34_km, fr.n_r34_km, nan_policy="omit").statistic
    assert 0.5 <= r <= 0.8, f"ring sanity: Spearman {r:.2f}"
    out.append(f"check 5  ring sanity: Spearman of U-Net vs NOAA 34 kt radius over {len(fr)} frames = {r:.2f}")
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "L12_pc"
    d, _ = load(name, table_dir=ROOT / "model_fixes/data")
    o, fresh = build(d, B / "pred_v4")
    print("\n".join(checks(d, o, fresh)))
    print(o[UNET + NOAA].describe().T[["count", "mean", "50%", "max"]].round(1).to_string())
