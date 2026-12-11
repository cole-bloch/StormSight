"""The home-made pipeline's tree stages, run on any set of network outputs (XGBoost side; never import PyTorch here).

Same code and settings as homemade/paths.py (storm-forecast trees), homemade/build.py (path, 200 simulated paths, own
wind chances) and homemade/run.py (four-XGBoost average, 5 seeds), for the final version "pictures_global_unet", but
with the inputs and the output folder as arguments, so each joint-training run gets its own copy:

    readings   the satellite network's tracking readings (storm_id, time, lat, lon, vmax_kt, mslp_mb, 12 radii)
    ufeat      the boundary U-Net's wind-area features around those readings (satellite/unet_features.py columns)
    land       per-county land measures (land_u_* columns, one row per fips)

The storm-forecast trees (homemade/paths.py) run in joint_training/trees.py, a separate process, because
satellite/common.py and model_fixes/common.py share a module name.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "homemade"), str(ROOT / "best_model"), str(ROOT)]
import build as HB  # noqa: E402  (homemade/build.py: imports outage_pipeline only)
import bench as lab  # noqa: E402
from finalists import FINAL  # noqa: E402
import outage_pipeline as op  # noqa: E402

DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
VARIANT, S_GROUPS = "pictures_global_unet", "SGU"
FOUR = FINAL["mean of four"]
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
GEO = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax"]
NOW, CHANCE = ["o_vmax_now", "o_mslp_now"], ["o_p34", "o_p50", "o_p64", "o_spread_km"]
LAND = [f"land_u_{c}" for c in ("tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall",
                                "trees_near_built", "water_frac", "crop_frac")]
LEADS = HB.LEADS


def base_readings():
    """The pipeline's readings: the 2000-2015 copy for 2016-2017 storms, the main network for 2018-2025."""
    early = pd.read_parquet(ROOT / "homemade/data/readings_2016_2017.parquet")
    main = pd.read_parquet(ROOT / "data/satellite/test_predictions.parquet")
    return pd.concat([early, main], ignore_index=True)


def trees(src):
    """Cases and storm-forecast trees for the readings in folder src (joint_training/trees.py, own process)."""
    src = Path(src)
    if not (src / "paths.parquet").exists():
        subprocess.run([sys.executable, str(HERE / "trees.py"), str(src)], check=True)
    c, p = pd.read_parquet(src / "cases.parquet"), pd.read_parquet(src / "paths.parquet")
    for x in (c, p):
        x["time"] = pd.to_datetime(x.time)
    return c, p


# ------------------------------------------------------------------ stage 2: path, Monte Carlo, wind chances (homemade/build.py)

def own(p, c, readings, lead, out_own, out_tracks, out_points=None):
    """homemade/build.py main() for one variant at storm lead `lead` (not per county), on these inputs."""
    out_own, out_tracks = Path(out_own), Path(out_tracks)
    if out_own.exists() and out_tracks.exists():
        z = np.load(out_tracks)
        return pd.read_parquet(out_own), {k: z[k] for k in z.files}
    N, KM, QUADS = HB.N, HB.KM, HB.QUADS
    ours = readings
    c = c[["storm_id", "time", "s_lat", "s_lon", "s_vmax", "now_lat", "now_lon", "now_vmax"]]
    d_sid, D = HB.donors(p, c)
    mt = pd.read_parquet(op.PROC / "modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy", "landfall_time", "win_start"])
    base = pd.read_parquet(ROOT / "outage/table.parquet", columns=["storm_id", "fips"])
    assert (base.storm_id.values == mt.storm_id.values).all() and (base.fips.values == mt.fips.values).all()
    rng = np.random.default_rng(HB.SEED)
    rows, tracks, pts = [], {}, {}
    mt["pos"] = mt.groupby("storm_id").cumcount()
    nrow = mt.groupby("storm_id").size()
    for sid, g in mt.groupby("storm_id", sort=True):
        lf, ws = pd.Timestamp(g.landfall_time.iloc[0]), pd.Timestamp(g.win_start.iloc[0])
        cap = lf - pd.Timedelta(hours=lead)
        q = p[(p.storm_id == sid) & (p.time <= cap)]
        out = pd.DataFrame({"storm_id": sid, "fips": g.fips.to_numpy()})
        if q.empty:
            q = p[(p.storm_id == sid) & (p.time < lf)]
            if q.empty:
                rows.append(out)
                continue
            t0 = q.time.min()
        else:
            t0 = q.time.max()
        q = q[q.time == t0].set_index("lead").reindex(LEADS).dropna(subset=["lat"])
        s = q.iloc[0]
        past = ours[(ours.storm_id == sid) & (ours.time < t0) & (ours.time >= max(ws, t0 - pd.Timedelta(hours=72)))].sort_values("time")
        lat = np.r_[past.lat, s.s_lat, q.lat]
        lon = np.r_[past.lon, s.s_lon, q.lon]
        vmax = np.r_[past.vmax_kt, s.s_vmax, q.vmax].astype(float)
        T = np.r_[past.time.to_numpy(), np.datetime64(t0), (t0 + pd.to_timedelta(q.index.to_numpy(), "h")).to_numpy()].astype("datetime64[ns]")
        npast, P = len(past), g[["cx", "cy"]].to_numpy()
        Fm = np.c_[HB.TO_M.transform(lon, lat)]
        geo = HB.geometry(P, Fm, vmax, T)
        for j, col in enumerate(GEO):
            out[col] = geo[:, j]
        hn, he = HB.heading(s.s_lat, s.s_lon, q.lat.get(24, q.lat.iloc[-1]), q.lon.get(24, q.lon.iloc[-1]))
        lead_ix = [0] + [1 + LEADS.index(L) for L in q.index]
        pool = np.flatnonzero(d_sid != sid)
        clon, clat = HB.TO_LL.transform(P[:, 0], P[:, 1])
        S = np.empty((N, len(g), 5), np.float32)
        inside = np.zeros((3, len(g)))
        R = {k: q[[f"r{k}_{x}" for x in QUADS]].to_numpy(float) * op.NM_TO_KM for k in (34, 50, 64)}
        draws = []
        for n in range(N):
            j_d = rng.choice(pool)
            draws.append(j_d)
            e = D[j_d][lead_ix]
            dn, de = e[:, 0] * hn - e[:, 1] * he, e[:, 0] * he + e[:, 1] * hn
            la = np.r_[past.lat, np.r_[s.s_lat, q.lat] + dn / KM]
            lo = np.r_[past.lon, np.r_[s.s_lon, q.lon] + de / (KM * np.cos(np.radians(np.r_[s.s_lat, q.lat])))]
            vm = np.r_[past.vmax_kt, np.maximum(np.r_[s.s_vmax, q.vmax] + e[:, 2], 15.0)].astype(float)
            S[n] = HB.geometry(P, np.c_[HB.TO_M.transform(lo, la)], vm, T)
            hit = np.zeros((3, len(g)), bool)
            for i in range(len(q)):
                y = (clat - la[npast + 1 + i]) * KM
                x = (clon - lo[npast + 1 + i]) * KM * np.cos(np.radians(la[npast + 1 + i]))
                quad = np.where(y >= 0, np.where(x >= 0, 0, 3), np.where(x >= 0, 1, 2))
                dist = np.hypot(x, y)
                for j, k in enumerate((34, 50, 64)):
                    hit[j] |= dist <= R[k][i][quad]
            inside += hit
        tracks[sid] = np.full((N, nrow[sid], 5), np.nan, np.float32)
        tracks[sid][:, g.pos.to_numpy()] = S
        for j, k in enumerate((34, 50, 64)):
            out[f"o_p{k}"] = inside[j] / N
        out["o_vmax_now"], out["o_mslp_now"] = s.s_vmax, s.s_mslp
        out["o_spread_km"] = S[:, :, 0].std(0)
        out["own_t0"], out["own_h_before_landfall"], out["own_leads"] = t0, (lf - t0).total_seconds() / 3600, len(q)
        rows.append(out)
        # everything the joint trainer needs to rebuild this path with gradients
        pts[sid] = dict(t0=t0, past_time=past.time.to_numpy(), leads=np.array(q.index, int), lead_ix=np.array(lead_ix),
                        hn=hn, he=he, donors=D[np.array(draws)][:, lead_ix], fips=g.fips.to_numpy())
    new = base.merge(pd.concat(rows, ignore_index=True), on=["storm_id", "fips"], how="left", validate="one_to_one")
    new.to_parquet(out_own, index=False)
    np.savez_compressed(out_tracks, **tracks)
    if out_points is not None:
        pd.to_pickle(pts, out_points)
    return new, tracks


# ------------------------------------------------------------------ stage 3: outage model (homemade/run.py, final row)

def land_from_tiles(t):
    """County land measures = mean over the county's tiles that are mostly cloud-free (as homemade/run.py)."""
    u = [x.replace("land_", "") for x in LAND]
    return t[t.u_valid > 0.5].groupby("fips")[u].mean().add_prefix("land_").reset_index()


def table(own_df, land, lead=12):
    """The outage table at storm lead `lead` with our path inputs and the given land measures."""
    d, _, Z = lab.load(f"L{lead}")
    assert (own_df.storm_id.values == d.storm_id.values).all() and (own_df.fips.values == d.fips.values).all()
    d = pd.concat([d.reset_index(drop=True), own_df.drop(columns=["storm_id", "fips"])], axis=1)
    d = d.merge(land, on="fips", how="left", validate="many_to_one")
    assert d.own_dist_km.notna().all() and d[LAND[0]].notna().all()
    d[lab.G_FC] = d[GEO].to_numpy()
    return d, Z


def refit(d, Z, tracks, name, storms=None, extra=NOW + CHANCE + LAND, seeds=range(5)):
    """Leave-one-storm-out four-XGBoost average (5 seeds each), predicting only `storms` (default all).
    Returns predictions in d's row order (NaN for storms not predicted)."""
    all_s = sorted(d.storm_id.unique())
    held = all_s if storms is None else sorted(storms)
    splits = [([h], [s for s in all_s if s != h]) for h in held]
    ps = []
    for s in FOUR:
        s = dict(s)
        s["drop"] = [c for c in NHC if c in Z]
        s["extra"] = list(extra)
        ps.append(lab.bag(lab.loso(d, Z, tracks, s, seeds, name, splits=splits, tag=f"_{len(held)}")).pred.to_numpy())
    return np.mean(ps, axis=0)


def headline():
    """Anthony's saved final predictions (homemade/run.py, pictures_global_unet, 12 h) and the table they belong to."""
    d = pd.read_parquet(ROOT / "followup/data/table.parquet")
    return d, pd.read_parquet(ROOT / "followup/data/headline_pred.parquet")
