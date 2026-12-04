"""Build the lead-dependent inputs and the 200 simulated tracks for one lead time (PLAN.md Phase 1).

    .venv/bin/python short_lead/build_lead.py --lead 36                version A: one advisory per storm, the latest
                                                                      issued >= 36 h before landfall
    .venv/bin/python short_lead/build_lead.py --lead 12 --per-county   version B: each county gets the latest advisory
                                                                      that still expected the storm >= 12 h from it
    --prepend auto|on|off   put the operational track so far (start positions of earlier advisories since
                            landfall - 24 h) in front of the forecast track; auto = on for leads <= 18 h

The lead-independent columns (county data, outage history, true-track geometry) come from outage/table.parquet. The
lead-dependent ones are rebuilt here with Anthony's own functions, following cnn/overnight_scripts/e21.py (storm lead),
cnn/forecast_features.py, cnn/rolling_features.py and cnn/mc_rolling.py (per-county lead):

    rc_dist_km rc_signed_dist_km rc_speed_kmh rc_vmax_near_kt rc_track_vmax_kt   forecast-track geometry
    rc_vmax_now_kt rc_pmin_now_mb rc_lead_h                                      storm state at the advisory
    rc_p34 rc_p50 rc_p64                                                         NHC wind probabilities
    fc_soil_moisture                                                             HRRR analysis at the synoptic time
    ge_*                                                                         GEFS control gusts (00 UTC run)
plus bookkeeping columns: issued (advisory issue time), syn (synoptic time), rc_notice_h (forecast hours until the
storm's closest approach to the county), ge_run_age_h, past_pts (number of past-track points used).

Prepend mode (new, leads <= 18 h): duplicate forecast points are dropped and the current position is timed at the
issue time (older advisories label it hour 0, 3 or 6). Everything else is identical to Anthony's code.

Outputs: short_lead/data/table_L{H}[_pc][_prep|_noprep].parquet and tracks_L{H}[...].npz
"""
import argparse
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "cnn")]
warnings.filterwarnings("ignore")
import outage_pipeline as op  # noqa: E402
from extra_data import wsp_archive, wsp_probs  # noqa: E402
from forecast_features import forecast_track  # noqa: E402
from gefs_features import GE, county_features, init_for, run_maps  # noqa: E402
from mc_tracks import geometry, perturb  # noqa: E402
from radii_features import county_latlon  # noqa: E402
from rolling_features import all_advisories  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, CACHE = HERE / "data", HERE / "data/cache"
CACHE.mkdir(parents=True, exist_ok=True)
GEO = ["rc_dist_km", "rc_signed_dist_km", "rc_speed_kmh", "rc_vmax_near_kt", "rc_track_vmax_kt"]
LEAD_DEP = GEO + ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_p34", "rc_p50", "rc_p64", "fc_soil_moisture"] + GE
N_TRACKS, SCALE, SEED = 200, 1.0, 0
H = np.timedelta64(1, "h")


def name(lead, per_county, prepend_flag):
    return f"L{lead}" + ("_pc" if per_county else "") + ("" if prepend_flag == "auto" else f"_{'prep' if prepend_flag == 'on' else 'noprep'}")


# ------------------------------------------------------------------ advisories (parsed once, cached)

def advisories(sid):
    f = CACHE / f"adv_{sid}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    out = []
    for issued, pts in all_advisories(sid):
        F, vmax, T, syn = forecast_track(pts, issued)
        out.append(dict(issued=pd.Timestamp(issued), syn=pd.Timestamp(syn), F=F, vmax=vmax, T=T,
                        tau=pts.TAU.astype(float).to_numpy(), pnow=float(pts.MSLP.astype(float).iloc[0])))
    f.write_bytes(pickle.dumps(out))
    return out


def clean_forecast(a, F=None, vmax=None):
    """Prepend mode: forecast points without duplicates, current position timed at the issue time."""
    F = a["F"] if F is None else F
    vmax = a["vmax"] if vmax is None else vmax
    tau = a["tau"]
    first = np.r_[True, tau[1:] != tau[:-1]]
    T = a["T"].copy()
    T[0] = np.datetime64(a["issued"])
    ok = first & ((np.arange(len(tau)) == 0) | (T > T[0]))
    return F[ok], vmax[ok], T[ok], ok


def past_track(adv, k, win_start):
    """Start positions, intensities and issue times of the advisories issued before adv[k], from win_start on."""
    js = [j for j in range(k) if win_start <= adv[j]["issued"] < adv[k]["issued"]]
    js = [j for i, j in enumerate(js) if i + 1 == len(js) or adv[js[i + 1]]["issued"] != adv[j]["issued"]]
    if not js:
        return None
    t = np.array([np.datetime64(adv[j]["issued"]) for j in js])
    assert (t < np.datetime64(adv[k]["issued"])).all() and (np.diff(t) > np.timedelta64(0)).all()
    return dict(F=np.stack([adv[j]["F"][0] for j in js]), vmax=np.array([adv[j]["vmax"][0] for j in js]), T=t)


def full_track(a, past, prepend, F=None, vmax=None):
    """Track (F, vmax, T) for the geometry: the (possibly perturbed) forecast, with the past track in front if prepend."""
    if not prepend:
        return (a["F"] if F is None else F), (a["vmax"] if vmax is None else vmax), a["T"]
    F, vmax, T, _ = clean_forecast(a, F, vmax)
    if past is None:
        return F, vmax, T
    return np.r_[past["F"], F], np.r_[past["vmax"], vmax], np.r_[past["T"], T]


def notice(P, a):
    """Hours from issue until the forecast's closest approach to each county (whole forecast track, Anthony's rule)."""
    _, _, _, _, tfull = op._nearest_on_track(P, a["F"], a["vmax"][:, None], a["T"], np.ones(len(a["vmax"]), bool))
    return (tfull - np.datetime64(a["issued"])) / H


# ------------------------------------------------------------------ context inputs (cached per storm and time)

_WSP = None


def wsp_county(sid, syn, cen):
    """NHC >= 34/50/64 kt probabilities (%) at the county centroids, from the latest product at or before syn."""
    global _WSP
    _WSP = _WSP or wsp_archive()
    tt = max([t for t in _WSP if t <= syn.strftime("%Y%m%d%H")], default=None)
    if tt is None:
        return np.full((3, len(cen)), np.nan)
    assert pd.to_datetime(tt, format="%Y%m%d%H") <= syn
    f = CACHE / f"wsp_{sid}_{tt}.npy"
    if f.exists():
        return np.load(f)
    try:
        z = op.download(f"https://www.nhc.noaa.gov/gis/forecast/archive/{tt}_wsp_120hr{_WSP[tt]}.zip",
                        op.RAW / f"nhc_wsp/{tt}_wsp_120hr{_WSP[tt]}.zip")
        out = np.stack([wsp_probs(z, tt, _WSP[tt], kt, cen) for kt in (34, 50, 64)])
    except Exception as e:
        print(f"  {sid} wsp {tt}: {e!r}"[:150], flush=True)
        return np.full((3, len(cen)), np.nan)
    np.save(f, out)
    return out


_PIX = None


def soil_county(sid, syn, fips):
    """HRRR moisture availability (MSTAV) averaged over each county's grid cells, at syn or the closest earlier hour."""
    global _PIX
    f = CACHE / f"soil_{sid}_{syn:%Y%m%d%H}.npy"
    if f.exists():
        return np.load(f)
    if _PIX is None:
        pf = CACHE / "hrrr_pix.pkl"
        if not pf.exists():
            from evaluate import hrrr_pixels
            pf.write_bytes(pickle.dumps(hrrr_pixels(pd.read_parquet(op.PROC / "modeling_table.parquet", columns=["fips"]))))
        _PIX = pickle.loads(pf.read_bytes())
    from herbie import Herbie
    soil = None
    for back in range(0, 7):
        try:
            Hb = Herbie(syn - pd.Timedelta(hours=back), model="hrrr", product="sfc", fxx=0, verbose=False,
                        save_dir=op.RAW / "hrrr")
            m = Hb.xarray(":MSTAV:0 m underground", remove_grib=True)
            soil = m[list(m.data_vars)[0]].values.ravel()
            break
        except Exception:
            continue
    out = np.full(len(fips), np.nan) if soil is None else np.array([np.nanmean(soil[_PIX[x]]) for x in fips])
    np.save(f, out)
    return out


def gefs_county(syn, clat, clon):
    init = init_for(syn)
    assert init <= syn - pd.Timedelta(hours=6)
    m = run_maps(init)
    if m is None:
        return np.full((len(clat), len(GE)), np.nan), np.nan
    return county_features(m, clat, clon), (syn - init).total_seconds() / 3600


# ------------------------------------------------------------------ build

def build(lead, per_county, prepend_flag="auto"):
    prepend = lead <= 18 if prepend_flag == "auto" else prepend_flag == "on"
    nm = name(lead, per_county, prepend_flag)
    t0 = time.time()
    base = pd.read_parquet(ROOT / "outage/table.parquet")
    mt = pd.read_parquet(op.PROC / "modeling_table.parquet", columns=["storm_id", "fips", "cx", "cy", "landfall_time",
                                                                      "win_start", "win_end"])
    assert (base.storm_id.values == mt.storm_id.values).all() and (base.fips.values == mt.fips.values).all()
    counties = op.load_counties().set_index("fips")
    rng = np.random.default_rng(SEED)
    rows, tracks = [], {}
    for sid, g in mt.groupby("storm_id", sort=True):
        lf, ws, end = (pd.Timestamp(g[c].iloc[0]) for c in ("landfall_time", "win_start", "win_end"))
        fips = g.fips.to_numpy()
        P = counties.loc[fips, ["cx", "cy"]].to_numpy()
        Pmc = g[["cx", "cy"]].to_numpy()
        adv = advisories(sid)
        out = pd.DataFrame({"storm_id": sid, "fips": fips})
        if per_county:
            adv = [a for a in adv if a["issued"] < end]
            if not adv:
                rows.append(out)
                continue
            N = np.stack([notice(P, a) for a in adv])
            ok = N >= lead
            pick = np.where(ok.any(0), len(adv) - 1 - ok[::-1].argmax(0), 0)
            out["rc_had_notice"] = ok.any(0)
        else:
            early = [k for k, a in enumerate(adv) if a["issued"] <= lf - pd.Timedelta(hours=lead)]
            before = [k for k, a in enumerate(adv) if a["issued"] < lf]
            if not before:
                out["rc_lead_h"] = 0.0
                rows.append(out)
                print(f"{sid}: no advisory before landfall", flush=True)
                continue
            pick = np.full(len(fips), early[-1] if early else before[0])
        cen = gpd_centroids(counties, fips)
        clat, clon = county_latlon(fips)
        cols = {c: np.full(len(fips), np.nan) for c in LEAD_DEP + ["rc_notice_h", "ge_run_age_h", "past_pts", "adv_k"]}
        issued = np.empty(len(fips), "datetime64[ns]")
        syns = np.empty(len(fips), "datetime64[ns]")
        S = np.full((N_TRACKS, len(fips), 5), np.nan, np.float64)
        for k in np.unique(pick):
            a, m = adv[k], pick == k
            past = past_track(adv, k, ws) if prepend else None
            geo = geometry(P[m], *full_track(a, past, prepend))
            for j, c in enumerate(GEO):
                cols[c][m] = geo[:, j]
            cols["rc_vmax_now_kt"][m] = a["vmax"][0]
            cols["rc_pmin_now_mb"][m] = a["pnow"]
            cols["rc_lead_h"][m] = (lf - a["issued"]).total_seconds() / 3600
            cols["rc_notice_h"][m] = notice(P[m], a)
            cols["past_pts"][m] = 0 if past is None else len(past["T"])
            cols["adv_k"][m] = k
            pr = wsp_county(sid, a["syn"], cen)
            for j, c in enumerate(("rc_p34", "rc_p50", "rc_p64")):
                cols[c][m] = pr[j][m]
            cols["fc_soil_moisture"][m] = soil_county(sid, a["syn"], fips)[m]
            ge, age = gefs_county(a["syn"], clat[m], clon[m])
            for j, c in enumerate(GE):
                cols[c][m] = ge[:, j]
            cols["ge_run_age_h"][m] = age
            issued[m], syns[m] = np.datetime64(a["issued"]), np.datetime64(a["syn"])
            assert a["syn"] <= a["issued"]
            S[:, m] = np.stack([geometry(Pmc[m], *full_track(a, past, prepend, *perturb(a["F"], a["vmax"], a["tau"], rng, SCALE)))
                                for _ in range(N_TRACKS)])
        for c, v in cols.items():
            out[c] = v
        out["issued"], out["syn"] = issued, syns
        rows.append(out)
        tracks[sid] = S.astype(np.float32)
        print(f"{sid}: {len(np.unique(pick))} advisories used, lead {np.median(cols['rc_lead_h']):.0f} h, "
              f"past pts {np.nanmax(cols['past_pts']):.0f} ({time.time() - t0:.0f} s)", flush=True)
    new = pd.concat(rows, ignore_index=True)
    new[["rc_p34", "rc_p50", "rc_p64"]] = new[["rc_p34", "rc_p50", "rc_p64"]].fillna(0)
    d = base.drop(columns=LEAD_DEP).merge(new, on=["storm_id", "fips"], how="left", validate="one_to_one")
    assert (d.fips.values == base.fips.values).all()
    d.to_parquet(DATA / f"table_{nm}.parquet", index=False)
    np.savez_compressed(DATA / f"tracks_{nm}.npz", **tracks)
    print(f"wrote table_{nm}.parquet and tracks_{nm}.npz ({len(tracks)} storms with tracks) in {time.time() - t0:.0f} s")
    return d, tracks


def gpd_centroids(counties, fips):
    import geopandas as gpd
    return gpd.GeoSeries(counties.loc[fips].geometry.centroid, crs=op.CRS_M).to_crs(4326).values


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, required=True)
    ap.add_argument("--per-county", action="store_true")
    ap.add_argument("--prepend", default="auto", choices=["auto", "on", "off"])
    a = ap.parse_args()
    build(a.lead, a.per_county, a.prepend)
