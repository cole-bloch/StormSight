"""Monte Carlo over forecast-track error: does treating the forecast as uncertain make the honest model better?

The honest model is trained on one forecast per storm, and that forecast is wrong by an unknown amount.
Here we simulate many plausible tracks by adding NHC-sized errors (cross-track, along-track and
intensity, growing with forecast hour and correlated from one forecast point to the next), and use
them in three ways. Every variant has the same county/context inputs Z (exposure, county data, outage
history, NHC wind probabilities, soil moisture, the storm's state at advisory time) and the same five
track-geometry inputs G (distance, signed distance, forward speed, peak wind at the closest point,
strongest wind on the track); only where G comes from changes.

    REF        train on the real forecast, predict from the real forecast (the current best XGBoost)
    TRUTH-MC   train on the best track (the clean wind -> outage relation; past storms only), then for
               the held-out storm predict from N simulated tracks around its forecast and average
    TRUTH-PLUG the same model, predicting from the single forecast (shows what the averaging adds)
    AUG        train on K simulated forecasts per training storm (best track + simulated error), so the
               model sees many error realisations per storm instead of one; predict from the real forecast
    MCFEAT     REF plus summaries of a simple wind model over the N simulated tracks (mean and
               percentiles of wind, chance of 34/50/64 kt, distance spread)

The error sizes are approximate NHC official-forecast verification averages (Atlantic, recent years),
typed in from memory, so --scale reruns everything with the errors made smaller or larger.

    .venv/bin/python cnn/mc_tracks.py [--scale 1.0] [--n 200] [--k 20]
Outputs in data/processed/cnn/mc/: tracks.pkl, per_storm_s<scale>.parquet, predictions_s<scale>.parquet,
summary_s<scale>.csv
"""
import argparse
import pickle
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from evaluate import EXPOSURE, EXTRA_COUNTY, boot_diff, fit_xgb, load_extras, predict
from forecast_features import FC_NHC, RAW, forecast_track, parse_advdate
from history_features import HIST

CNN = op.PROC / "cnn"
OUT = CNN / "mc"
G = ["g_dist_km", "g_signed_km", "g_speed_kmh", "g_vmax_near", "g_track_vmax"]
Z = EXPOSURE + EXTRA_COUNTY + HIST + FC_NHC + ["fc_soil_moisture", "fc_vmax_now_kt", "fc_pmin_now_mb", "fc_lead_h"]
MCF = ["mc_wind_mean", "mc_wind_p10", "mc_wind_p50", "mc_wind_p90", "mc_p34", "mc_p50", "mc_p64",
       "mc_dist_mean", "mc_dist_p10", "mc_right"]
TAU = np.array([0, 12, 24, 36, 48, 60, 72, 96, 120.0])
TRACK_ERR_NM = np.array([8, 24, 37, 50, 65, 80, 95, 135, 185.0])     # mean radial error
INT_ERR_KT = np.array([2, 6, 8.5, 10.5, 12, 13, 14, 15, 17.0])       # mean absolute error
SERIAL = 0.9                                                          # error correlation between 12 h steps
RMAX_KM, DECAY = 40.0, 0.6


def geometry(P, F, vmax, T):
    """The five track inputs for county centroids P (n,2 in metres) from a track F, vmax, T."""
    keep = vmax >= 34 if (vmax >= 34).sum() >= 2 else np.ones(len(vmax), bool)
    dist, side, A, speed, _ = op._nearest_on_track(P, F, vmax[:, None], T, keep)
    return np.c_[dist / 1000, side * dist / 1000, speed, A[:, 0], np.full(len(P), vmax[keep].max())]


def perturb(F, vmax, tau, rng, scale):
    """One simulated track: AR(1) cross-track, along-track and intensity errors that grow with tau."""
    m = len(tau)
    z = rng.standard_normal((3, m))
    for k in range(1, m):
        r = SERIAL ** ((tau[k] - tau[k - 1]) / 12)
        z[:, k] = r * z[:, k - 1] + np.sqrt(1 - r * r) * z[:, k]
    s_trk = scale * np.interp(tau, TAU, TRACK_ERR_NM) * op.NM_TO_KM * 1000 / 1.2533
    s_int = scale * np.interp(tau, TAU, INT_ERR_KT) * 1.2533
    tan = np.gradient(F, axis=0) if m > 1 else np.array([[1.0, 0.0]])
    tan = tan / np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    nor = np.c_[tan[:, 1], -tan[:, 0]]
    return F + (s_trk * z[0])[:, None] * tan + (s_trk * z[1])[:, None] * nor, np.maximum(vmax + s_int * z[2], 15.0)


def chosen_advisories(d, tag=""):
    """storm -> (F, vmax, T, tau) of the honest advisory, read from the files forecast_features.py cached.
    tag: "" for the 36 h advisory, "_L48" etc. for the other lead times of forecast_features.py --lead."""
    path = OUT / f"tracks{tag}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    issued = pd.read_parquet(CNN / f"forecast_storm_county{tag}.parquet").groupby("storm_id").fc_advisory_issued.first()

    def load(f):
        try:
            with zipfile.ZipFile(f) as zf:
                shp = [n for n in zf.namelist() if n.endswith("pts.shp")]
            pts = gpd.read_file(f"zip://{f}!{shp[0]}")
            return parse_advdate(pts.ADVDATE.iloc[0]), pts
        except Exception:
            return None
    out = {}
    for sid in sorted(d.storm_id.unique()):
        t = issued.get(sid)
        if t is None or pd.isna(t):
            continue
        with ThreadPoolExecutor(8) as ex:
            adv = [a for a in ex.map(load, sorted(RAW.glob(f"{sid.lower()}_5day_*.zip"))) if a]
        hit = [a for a in adv if a[0] == t]
        if not hit:
            print(f"{sid}: cached advisory for {t} not found", flush=True)
            continue
        pts = hit[0][1].sort_values("TAU")
        F, vmax, T, syn = forecast_track(pts, t)
        out[sid] = dict(F=F, vmax=vmax, T=T, tau=pts.TAU.astype(float).to_numpy(), synoptic=syn)
    path.write_bytes(pickle.dumps(out))
    return out


def best_tracks(d, adv):
    """storm -> best track from the advisory's synoptic time to the end of the label window."""
    hurdat, _ = op.parse_hurdat2(sorted((op.RAW / "hurdat2").glob("hurdat2-*.txt"))[-1])
    fixes = op.track_fixes(hurdat)
    out = {}
    for sid, g in d.groupby("storm_id"):
        t0 = adv[sid]["synoptic"] if sid in adv else g.win_start.iloc[0]
        tr = fixes[(fixes.storm_id == sid) & fixes.time.between(min(t0, g.win_start.iloc[0]) if sid not in adv else t0,
                                                               g.win_end.iloc[0])].sort_values("time")
        tr = tr.drop_duplicates("time")
        out[sid] = dict(F=tr[["x", "y"]].to_numpy(), vmax=tr.vmax_kt.to_numpy(float), T=tr.time.to_numpy())
    return out


def synthetic_forecast(bt, a):
    """What a forecast with no error would have said: the best track read off at the advisory's hours."""
    t = (a["synoptic"] + pd.to_timedelta(a["tau"], "h")).to_numpy()
    ok = (t >= bt["T"].min()) & (t <= bt["T"].max())
    if ok.sum() < 2:
        return None
    x = (bt["T"] - bt["T"].min()) / np.timedelta64(1, "s")
    xi = (t[ok] - bt["T"].min()) / np.timedelta64(1, "s")
    F = np.c_[np.interp(xi, x, bt["F"][:, 0]), np.interp(xi, x, bt["F"][:, 1])]
    return F, np.interp(xi, x, bt["vmax"]), t[ok], a["tau"][ok]


def build(d, scale, n, k):
    """Per storm: geometry from the forecast, the best track, N tracks around the forecast (test-time
    Monte Carlo) and K simulated forecasts around the best track (training augmentation)."""
    adv = chosen_advisories(d)
    bt = best_tracks(d, adv)
    rng = np.random.default_rng(0)
    S = {}
    for sid, g in d.groupby("storm_id"):
        P = g[["cx", "cy"]].to_numpy()
        nan = np.full((len(g), len(G)), np.nan)
        b = bt[sid]
        s = dict(idx=g.index.to_numpy(), fc=nan, mc=None, aug=None,
                 truth=geometry(P, b["F"], b["vmax"], b["T"]) if len(b["F"]) else nan)
        if sid in adv:
            a = adv[sid]
            s["fc"] = geometry(P, a["F"], a["vmax"], a["T"])
            s["mc"] = np.stack([geometry(P, *perturb(a["F"], a["vmax"], a["tau"], rng, scale), a["T"]) for _ in range(n)])
            sf = synthetic_forecast(b, a)
            if sf is not None:
                s["aug"] = np.stack([geometry(P, *perturb(sf[0], sf[1], sf[3], rng, scale), sf[2]) for _ in range(k)])
        S[sid] = s
    return S


def mc_summaries(mc):
    """Simple wind model over the simulated tracks -> per-county summaries (n_county, len(MCF))."""
    dist, signed, vnear = mc[..., 0], mc[..., 1], mc[..., 3]
    w = vnear * np.minimum(1.0, (RMAX_KM / np.maximum(dist, 1.0)) ** DECAY)
    return np.c_[w.mean(0), np.percentile(w, 10, 0), np.percentile(w, 50, 0), np.percentile(w, 90, 0),
                 (w >= 34).mean(0), (w >= 50).mean(0), (w >= 64).mean(0), dist.mean(0), np.percentile(dist, 10, 0),
                 (signed > 0).mean(0)]


def frame(d, S, storms, key):
    """Rows of d for these storms with G filled from S[.][key]; 3-D arrays (samples) are stacked as extra rows."""
    parts = []
    for sid in storms:
        s = S[sid]
        g = s[key] if s[key] is not None else s["truth" if key == "aug" else "fc"]
        for gi in (g if g.ndim == 3 else [g]):
            parts.append(pd.concat([d.loc[s["idx"]].reset_index(drop=True), pd.DataFrame(gi, columns=G)], axis=1))
    return pd.concat(parts, ignore_index=True)


def fold(d, S, held, storms):
    train_s = [s for s in storms if s != held]
    test = frame(d, S, [held], "fc")
    n_c = len(test)
    preds = {}
    m_ref = fit_xgb(frame(d, S, train_s, "fc"), Z + G, "log", False)
    preds["REF"] = predict(m_ref, test[Z + G], "log")
    m_mcf = fit_xgb(frame(d, S, train_s, "fc"), Z + G + MCF, "log", False)
    preds["MCFEAT"] = predict(m_mcf, test[Z + G + MCF], "log")
    m_tr = fit_xgb(frame(d, S, train_s, "truth"), Z + G, "log", False)
    preds["TRUTH-PLUG"] = predict(m_tr, test[Z + G], "log")
    if S[held]["mc"] is not None:
        mc = frame(d, S, [held], "mc")
        p = predict(m_tr, mc[Z + G], "log").reshape(-1, n_c)
        preds["TRUTH-MC"] = p.mean(0)
        preds["REF-MC"] = predict(m_ref, mc[Z + G], "log").reshape(-1, n_c).mean(0)
    else:
        preds["TRUTH-MC"], preds["REF-MC"] = preds["TRUTH-PLUG"], preds["REF"]
    m_aug = fit_xgb(frame(d, S, train_s, "aug"), Z + G, "log", False)
    preds["AUG"] = predict(m_aug, test[Z + G], "log")
    preds["REF+TRUTH-MC"] = (preds["REF"] + preds["TRUTH-MC"]) / 2
    preds["REF+AUG"] = (preds["REF"] + preds["AUG"]) / 2
    y = test.y.to_numpy()
    sev = y > 0.2
    per = [{"held_out": held, "features": nme, "mae": np.abs(y - p).mean(),
            "spearman": spearmanr(y, p).statistic if len(np.unique(y)) > 1 and n_c >= 5 else np.nan,
            "mean_pred_severe": p[sev].mean() if sev.any() else np.nan,
            "mean_y_severe": y[sev].mean() if sev.any() else np.nan} for nme, p in preds.items()]
    return per, pd.DataFrame({"storm_id": held, "fips": test.fips.values, "y": y, **preds})


def main(scale, n, k):
    OUT.mkdir(exist_ok=True)
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    d, _ = load_extras(d)
    d = d.merge(pd.read_parquet(CNN / "history_storm_county.parquet"), on=["storm_id", "fips"], how="left")
    d = d.reset_index(drop=True)
    S = build(d, scale, n, k)
    mcf = np.full((len(d), len(MCF)), np.nan)
    for s in S.values():
        if s["mc"] is not None:
            mcf[s["idx"]] = mc_summaries(s["mc"])
    d[MCF] = mcf
    fc = np.concatenate([s["fc"] for s in S.values()])
    idx = np.concatenate([s["idx"] for s in S.values()])
    chk = np.nanmax(np.abs(fc[:, 0] - d.fc_dist_km.to_numpy()[idx]))
    print(f"scale {scale}: forecast geometry recomputed, max difference from fc_dist_km {chk:.2f} km; "
          f"{sum(s['mc'] is not None for s in S.values())} storms with an advisory, "
          f"{sum(s['aug'] is not None for s in S.values())} with simulated training forecasts", flush=True)
    storms = sorted(S)
    res = Parallel(n_jobs=8)(delayed(fold)(d, S, h, storms) for h in storms)
    per = pd.DataFrame([r for x in res for r in x[0]])
    per.to_parquet(OUT / f"per_storm_s{scale}.parquet", index=False)
    pd.concat([x[1] for x in res]).to_parquet(OUT / f"predictions_s{scale}.parquet", index=False)
    rows = []
    for nme in per.features.unique():
        g = per[per.features == nme]
        row = {"model": nme, "spearman": g.spearman.mean(), "mae": g.mae.mean(),
               "severe_pred_over_actual": g.mean_pred_severe.sum() / g.mean_y_severe.sum()}
        if nme != "REF":
            for m in ("spearman", "mae"):
                row[f"{m}_diff"], row[f"{m}_lo"], row[f"{m}_hi"] = boot_diff(per, nme, "REF", m)
            p = per.pivot(index="held_out", columns="features", values="spearman")
            row["storms_better"] = int((p[nme] > p["REF"]).sum())
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / f"summary_s{scale}.csv", index=False)
    with pd.option_context("display.width", 250):
        print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier on the simulated forecast errors")
    ap.add_argument("--n", type=int, default=200, help="simulated tracks per storm at prediction time")
    ap.add_argument("--k", type=int, default=20, help="simulated forecasts per training storm")
    a = ap.parse_args()
    main(a.scale, a.n, a.k)
