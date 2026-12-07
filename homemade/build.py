"""Stage 3: turn our own forecast path into the outage model's storm inputs, with Monte Carlo over our own errors.

For each outage storm, at t0 = our last satellite reading at least 12 h before landfall (if there is none, the first before landfall):
    path        our past readings, the reading at t0, and our forecasts 6 to 72 h ahead (homemade/paths.py)
    geometry    the outage model's five track inputs (distance, side, forward speed, wind at closest approach,
                strongest wind on the track) measured on that path                      -> columns own_*
    Monte Carlo 200 simulated paths: our path plus the errors our forecast really made on ANOTHER storm (all leads of
                one past case together, so errors stay consistent along the path; turned into along / across the
                direction of motion). The five track inputs on each simulated path  -> tracks[storm] = [200, counties, 5]
    own wind chances   share of the 200 simulated paths on which the county falls inside our forecast 34 / 50 / 64 kt
                radius at some lead                                                     -> o_p34, o_p50, o_p64
    U-Net wind chances   the same with the U-Net's own 34 / 50 / 64 kt zone (as drawn at t0) carried along the simulated
                paths                                                                   -> o_u34, o_u50, o_u64
    storm now   our reading of peak wind and pressure at t0                             -> o_vmax_now, o_mslp_now
No NHC forecast is read. Landfall time only picks t0 (for 'strict' variants NOAA's advisory data time caps t0).
    .venv/bin/python homemade/build.py [variant]   -> homemade/data/own_<variant>.parquet, tracks_<variant>.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import outage_pipeline as op  # noqa: E402

N, SEED, KM = 200, 0, 111.19
LEADS = (6, 12, 18, 24, 36, 48, 60, 72)
QUADS = ("ne", "se", "sw", "nw")
GEO = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax"]
TO_M = Transformer.from_crs(4326, op.CRS_M, always_xy=True)


def geometry(P, F, vmax, T):
    keep = vmax >= 34 if (vmax >= 34).sum() >= 2 else np.ones(len(vmax), bool)
    dist, side, A, speed, _ = op._nearest_on_track(P, F, vmax[:, None], T, keep)
    return np.c_[dist / 1000, side * dist / 1000, speed, A[:, 0], np.full(len(P), vmax[keep].max())]


def heading(lat0, lon0, lat1, lon1):
    """Unit vector (north, east) of the motion from point 0 to point 1."""
    dn, de = (lat1 - lat0) * KM, (lon1 - lon0) * KM * np.cos(np.radians(lat0))
    n = np.hypot(dn, de)
    return (dn / n, de / n) if n > 1 else (1.0, 0.0)


def donors(p, c):
    """One row per past case with answers at every lead: errors along / across its motion and in wind, leads 0..72."""
    w = p.pivot_table(index=["storm_id", "time"], columns="lead", values=["lat", "lon", "vmax", "y_lat", "y_lon", "y_vmax"])
    w = w.dropna()
    c = c.drop_duplicates(["storm_id", "time"]).set_index(["storm_id", "time"]).loc[w.index]
    ok = c.now_lat.notna().to_numpy()
    w, c = w[ok], c[ok]
    out = []
    for (sid, t), r in w.iterrows():
        k = c.loc[(sid, t)]
        hn, he = heading(k.s_lat, k.s_lon, r[("lat", 24)], r[("lon", 24)])
        e = [((k.now_lat - k.s_lat) * KM, (k.now_lon - k.s_lon) * KM * np.cos(np.radians(k.s_lat)), k.now_vmax - k.s_vmax)]
        e += [((r[("y_lat", L)] - r[("lat", L)]) * KM, (r[("y_lon", L)] - r[("lon", L)]) * KM * np.cos(np.radians(r[("lat", L)])),
               r[("y_vmax", L)] - r[("vmax", L)]) for L in LEADS]
        e = np.array(e)
        out.append((sid, np.c_[e[:, 0] * hn + e[:, 1] * he, -e[:, 0] * he + e[:, 1] * hn, e[:, 2]]))   # along, across (right), wind
    return np.array([o[0] for o in out]), np.stack([o[1] for o in out])


def main(variant="final", lead=12):
    pc = str(lead).endswith("pc")              # per-county clock (Cole's "B" tables): each county has its own forecast time
    lead = int(str(lead).replace("pc", ""))
    sfx = f"_L{lead}_pc" if pc else "" if lead == 12 else f"_L{lead}"
    strict = variant.startswith("strict")
    src = "_lag12" if strict else ""
    # strict clock: besides the 12 h model lag (paths.py), our picture may be no newer than the observation time of the
    # NOAA advisory the comparison row uses (its "syn"); storms with no advisory keep the normal rule
    syn = pd.read_parquet(ROOT / f"model_fixes/data/table_L{lead}.parquet", columns=["storm_id", "syn"]).drop_duplicates("storm_id").set_index("storm_id").syn
    p = pd.read_parquet(HERE / f"data/paths_v2{src}.parquet")
    p = p[p.variant == variant]
    c = pd.read_parquet(HERE / f"data/cases_v2{src}.parquet", columns=["storm_id", "time", "s_lat", "s_lon", "s_vmax", "now_lat", "now_lon", "now_vmax"])
    ours = pd.read_parquet(ROOT / "data/satellite/test_predictions.parquet")
    early = HERE / "data/readings_2016_2017.parquet"
    if early.exists():
        ours = pd.concat([pd.read_parquet(early), ours], ignore_index=True)
    d_sid, D = donors(p, c)
    print(f"{variant}: {len(D)} past cases with errors at every lead; mean |across| error at 0/12/24/48/72 h: "
          + " / ".join(f"{np.abs(D[:, i, 1]).mean():.0f}" for i in (0, 2, 4, 6, 8)) + " km", flush=True)
    mt = pd.read_parquet(op.PROC / "modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy", "landfall_time", "win_start"])
    base = pd.read_parquet(ROOT / "outage/table.parquet", columns=["storm_id", "fips"])
    assert (base.storm_id.values == mt.storm_id.values).all() and (base.fips.values == mt.fips.values).all()
    cen = TO_M.itransform  # noqa: F841
    rng = np.random.default_rng(SEED)
    # U-Net wind zones (equivalent radius of the 34 / 50 / 64 kt area it draws), per frame; each storm's frames come
    # from a U-Net that never saw that storm (boundary/ folds)
    um = pd.read_parquet(ROOT / "data/processed/boundary/metrics_v4.parquet",
                         columns=["storm_id", "time", "wind34_pred_km2", "wind50_pred_km2", "wind64_pred_km2"])
    um["time"] = um.time.astype("datetime64[ns]")
    rows, tracks, pts = [], {}, {}
    if pc:   # the county's clock = observation time of the NOAA advisory the per-county table uses for it; our picture may not be newer
        tpc = pd.read_parquet(ROOT / f"model_fixes/data/table_L{lead}_pc.parquet", columns=["storm_id", "fips", "syn"])
        assert (tpc.storm_id.values == mt.storm_id.values).all() and (tpc.fips.values == mt.fips.values).all()
        mt["clock"] = pd.to_datetime(tpc.syn).to_numpy()
    else:
        mt["clock"] = pd.NaT
    mt["pos"] = mt.groupby("storm_id").cumcount()
    nrow = mt.groupby("storm_id").size()
    for (sid, clock), g in mt.groupby(["storm_id", "clock"], sort=True, dropna=False):
        lf, ws = pd.Timestamp(g.landfall_time.iloc[0]), pd.Timestamp(g.win_start.iloc[0])
        cap = pd.Timestamp(clock) if pc else lf - pd.Timedelta(hours=lead)
        if strict and sid in syn.index and pd.notna(syn[sid]):
            cap = min(cap, pd.Timestamp(syn[sid]))
        q = p[(p.storm_id == sid) & (p.time <= cap)]
        out = pd.DataFrame({"storm_id": sid, "fips": g.fips.to_numpy()})
        if q.empty and pc:                            # no picture yet at this county's clock: no path for these pairs
            rows.append(out)
            continue
        if q.empty:                                   # no reading 12 h ahead (the storm formed late): the first one before
            q = p[(p.storm_id == sid) & (p.time < lf)]     # landfall
            if q.empty:
                rows.append(out)
                print(f"{sid}: no reading before landfall", flush=True)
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
        F = np.c_[TO_M.transform(lon, lat)]
        pts[(sid, t0) if pc else sid] = dict(lat=lat, lon=lon, vmax=vmax, T=T)
        geo = geometry(P, F, vmax, T)
        for j, col in enumerate(GEO):
            out[col] = geo[:, j]
        hn, he = heading(s.s_lat, s.s_lon, q.lat.get(24, q.lat.iloc[-1]), q.lon.get(24, q.lon.iloc[-1]))
        lead_ix = [0] + [1 + LEADS.index(L) for L in q.index]
        pool = np.flatnonzero(d_sid != sid)
        clat, clon = TO_LL.transform(P[:, 0], P[:, 1])[1], TO_LL.transform(P[:, 0], P[:, 1])[0]
        S = np.empty((N, len(g), 5), np.float32)
        inside = np.zeros((3, len(g)))
        R = {k: q[[f"r{k}_{x}" for x in QUADS]].to_numpy(float) * op.NM_TO_KM for k in (34, 50, 64)}
        uf_ = um[(um.storm_id == sid) & (um.time <= t0) & (um.time >= t0 - pd.Timedelta(hours=6))].sort_values("time")
        RU = None if uf_.empty else [float(np.sqrt(uf_[f"wind{k}_pred_km2"].iloc[-1] / np.pi)) for k in (34, 50, 64)]
        inside_u = np.zeros((3, len(g)))
        for n in range(N):
            e = D[rng.choice(pool)][lead_ix]
            dn, de = e[:, 0] * hn - e[:, 1] * he, e[:, 0] * he + e[:, 1] * hn
            la = np.r_[past.lat, np.r_[s.s_lat, q.lat] + dn / KM]
            lo = np.r_[past.lon, np.r_[s.s_lon, q.lon] + de / (KM * np.cos(np.radians(np.r_[s.s_lat, q.lat])))]
            vm = np.r_[past.vmax_kt, np.maximum(np.r_[s.s_vmax, q.vmax] + e[:, 2], 15.0)].astype(float)
            S[n] = geometry(P, np.c_[TO_M.transform(lo, la)], vm, T)
            hit, hit_u = np.zeros((3, len(g)), bool), np.zeros((3, len(g)), bool)
            for i in range(len(q)):                                    # forecast points only (leads 6..72)
                y = (clat - la[npast + 1 + i]) * KM
                x = (clon - lo[npast + 1 + i]) * KM * np.cos(np.radians(la[npast + 1 + i]))
                quad = np.where(y >= 0, np.where(x >= 0, 0, 3), np.where(x >= 0, 1, 2))
                dist = np.hypot(x, y)
                for j, k in enumerate((34, 50, 64)):
                    hit[j] |= dist <= R[k][i][quad]
                    if RU is not None:                                 # the U-Net's zone as drawn now, carried along our path
                        hit_u[j] |= dist <= RU[j]
            inside += hit
            inside_u += hit_u
        if sid not in tracks:
            tracks[sid] = np.full((N, nrow[sid], 5), np.nan, np.float32)
        tracks[sid][:, g.pos.to_numpy()] = S
        for j, k in enumerate((34, 50, 64)):
            out[f"o_p{k}"] = inside[j] / N
            out[f"o_u{k}"] = inside_u[j] / N if RU is not None else np.nan
        out["o_vmax_now"], out["o_mslp_now"] = s.s_vmax, s.s_mslp
        out["o_spread_km"] = S[:, :, 0].std(0)
        out["own_t0"], out["own_h_before_landfall"], out["own_leads"] = t0, (lf - t0).total_seconds() / 3600, len(q)
        rows.append(out)
        if not pc:
            print(f"{sid}: t0 {t0:%Y-%m-%d %H} ({(lf - t0).total_seconds() / 3600:.0f} h before landfall), {npast} past readings, "
                  f"{len(q)} leads", flush=True)
    new = pd.concat(rows, ignore_index=True)
    new = base.merge(new, on=["storm_id", "fips"], how="left", validate="one_to_one")
    new.to_parquet(HERE / f"data/own_{variant}{sfx}.parquet", index=False)
    np.savez_compressed(HERE / f"data/tracks_{variant}{sfx}.npz", **tracks)
    pd.to_pickle(pts, HERE / f"data/points_{variant}{sfx}.pkl")
    print(f"{new.own_dist_km.notna().groupby(new.storm_id).any().sum()} of {new.storm_id.nunique()} storms have our path")


TO_LL = Transformer.from_crs(op.CRS_M, 4326, always_xy=True)

if __name__ == "__main__":
    main(*sys.argv[1:])
