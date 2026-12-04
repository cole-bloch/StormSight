"""Phase 5 / version C (2b): update per-county forecasts with the outages already observed in counties the storm
has passed.

At county c's issue time t_c (its per-county-lead advisory, version B):
    passed counties   closest approach of the OPERATIONAL track known at t_c (start positions of the advisories
                      issued since landfall - 24 h, then the current forecast) at least MARGIN_H = 12 h before t_c
                      (77% of severe counties peak within 12 h of closest approach; fixed before any scoring)
    observed outage   max cleaned customers_out / customers, EAGLE-I rows with time <= t_c - 1 h only
                      (doubled-reading rule of outage_pipeline.build_labels() applied to those rows only)
    surprise S        density-weighted mean over passed counties of log10((obs + 0.001) / (pred + 0.001)),
                      shrunk to 0 when few have passed: S * n / (n + k)
Simple update: log10(pred_c + 0.001) += beta * S. beta and k are chosen inside leave-one-storm-out by grid search,
minimising the density-weighted mean absolute error over the training storms' eligible pairs (not passed, not peaked
at t_c). For held-out storm h, the training storms' S and predictions come from NESTED folds (models that saw
neither h nor that training storm), so nothing about h leaks into beta or k.

    .venv/bin/python short_lead/observed.py --lead 12          (needs table_L12_pc and results/pred_B_L12)
Writes results/pred_C_L{L}.parquet (pred = updated, pred_B = version B), results/nested_B_L{L}.parquet,
results/observed_L{L}.csv (signals per pair) and the fitted beta, k per fold in results/observed_fit_L{L}.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "cnn"), str(ROOT / "outage")]
import outage_pipeline as op  # noqa: E402
from best_xgboost import fold  # noqa: E402
from build_lead import advisories, clean_forecast, past_track  # noqa: E402
from eaglei_replay import clean, rows as eaglei_rows  # noqa: E402
from run_model import features, load  # noqa: E402

EPS = 1e-3
import os
MARGIN_H = int(os.environ.get("SL_MARGIN_H", 12))      # sensitivity runs only; the pre-set rule is 12 h
DELAY_H, NEAR_KM = 1, 200
BETAS = np.round(np.arange(0, 1.51, 0.1), 2)
KS = [0, 1, 2, 5, 10, 20, 50]
KEY = ["storm_id", "fips"]
H = np.timedelta64(1, "h")


# ------------------------------------------------------------------ replay (no model predictions involved)

def signals(L):
    """Per pair: t_c, passed/not-passed flags at t_c and the observed outage so far, for every county of the storm
    at every issue time used in that storm. Returns (pairs frame, {(sid, k): dict of arrays over the storm's counties})."""
    d = pd.read_parquet(HERE / f"data/table_L{L}_pc.parquet", columns=KEY + ["issued", "adv_k"])
    mt = pd.read_parquet(op.PROC / "modeling_table.parquet",
                         columns=KEY + ["cx", "cy", "win_start", "customers", "peak_time", "landfall_time"])
    d = d.merge(mt, on=KEY, how="left", validate="one_to_one")
    pairs = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["pop_density_per_km2"])
    d = d.merge(pairs, on=KEY, how="left", validate="one_to_one")
    eag = eaglei_rows()
    eag = {s: g for s, g in eag.groupby("storm_id")}
    rep = {}
    out = []
    for sid, g in d.groupby("storm_id", sort=True):
        g = g.reset_index(drop=True)
        P = g[["cx", "cy"]].to_numpy()
        adv = advisories(sid)
        ws = pd.Timestamp(g.win_start.iloc[0])
        e = eag.get(sid)
        for k in sorted(g.adv_k.dropna().unique().astype(int)):
            a = adv[k]
            t = a["issued"]
            F, vmax, T = clean_forecast(a)[:3]
            past = past_track(adv, k, ws)
            if past is not None:
                F, vmax, T = np.r_[past["F"], F], np.r_[past["vmax"], vmax], np.r_[past["T"], T]
            _, _, _, _, tnear = op._nearest_on_track(P, F, vmax[:, None], T, np.ones(len(vmax), bool))
            t64 = np.datetime64(t)
            passed = tnear <= t64 - MARGIN_H * H
            notpassed = tnear > t64
            obs = np.zeros(len(g))
            if e is not None:
                r = e[e.time <= t - pd.Timedelta(hours=DELAY_H)].copy()
                assert (r.time <= t - pd.Timedelta(hours=DELAY_H)).all()
                if len(r):
                    r["clean"] = clean(r)
                    mx = r.groupby("fips").clean.max()
                    obs = (g.fips.map(mx).fillna(0) / g.customers).clip(0, 1).to_numpy()
            # nearby observed outage: passed counties within NEAR_KM, weight exp(-distance / 100 km)
            dist = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(2)) / 1000
            wn = np.where(passed[None, :] & (dist <= NEAR_KM) & (dist > 0), np.exp(-dist / 100), 0.0)
            near = np.where(wn.sum(1) > 0, (wn * obs[None, :]).sum(1) / np.maximum(wn.sum(1), 1e-12), np.nan)
            rep[(sid, k)] = dict(fips=g.fips.to_numpy(), passed=passed, notpassed=notpassed, obs=obs, near=near,
                                 w=g.pop_density_per_km2.to_numpy(float), t=t)
        for i, row in g.iterrows():
            if pd.isna(row.adv_k):
                out.append(dict(storm_id=sid, fips=row.fips, eligible=False, n_passed=0))
                continue
            R = rep[(sid, int(row.adv_k))]
            out.append(dict(storm_id=sid, fips=row.fips, t_c=R["t"], adv_k=int(row.adv_k), n_passed=int(R["passed"].sum()),
                            passed_c=bool(R["passed"][i]), notpassed_c=bool(R["notpassed"][i]), own_obs=R["obs"][i],
                            near_obs=R["near"][i],
                            peaked_c=bool(pd.notna(row.peak_time) and pd.Timestamp(row.peak_time) <= R["t"])))
    s = pd.DataFrame(out)
    s["eligible"] = s.notpassed_c.fillna(False) & ~s.peaked_c.fillna(False).astype(bool)
    return s, rep


def surprise(s, rep, pred):
    """S_raw and n per pair from predictions `pred` (dict storm -> Series fips -> pred)."""
    per = {}
    for sid, k in set(zip(s.storm_id, s.adv_k.fillna(-1).astype(int))):
        R = rep.get((sid, k))
        if R is None or not R["passed"].any():
            per[(sid, k)] = 0.0
            continue
        m = R["passed"]
        p = pred[sid].reindex(R["fips"][m]).to_numpy()
        assert np.isfinite(p).all()
        per[(sid, k)] = float(np.average(np.log10(R["obs"][m] + EPS) - np.log10(p + EPS), weights=R["w"][m]))
    return np.array([per[(sid, k)] for sid, k in zip(s.storm_id, s.adv_k.fillna(-1).astype(int))])


def update(p, S, n, beta, k):
    shrink = n / (n + k) if k > 0 else (n > 0).astype(float)
    return np.clip(10 ** (np.log10(p + EPS) + beta * S * shrink) - EPS, 0, 1)


# ------------------------------------------------------------------ nested out-of-fold predictions

def _inner(d, Z, tracks, h):
    """All inner folds of outer fold h: each training storm s predicted by a model that saw neither h nor s."""
    dh = d[d.storm_id != h]
    out = []
    for s in sorted(dh.storm_id.unique()):
        r = fold(dh, Z, {s: tracks[s]} if s in tracks else {}, s)
        r.insert(0, "outer", h)
        out.append(r[["outer", "storm_id", "fips", "pred"]])
    return pd.concat(out, ignore_index=True)


def nested(L, n_jobs=8):
    f = HERE / f"results/nested_B_L{L}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    d, z = load(f"L{L}_pc")
    tracks = {k: z[k] for k in z.files}
    Z = features(True)
    storms = sorted(d.storm_id.unique())
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_inner)(d, Z, tracks, h) for h in storms)
    out = pd.concat(res, ignore_index=True)
    out.to_parquet(f, index=False)
    print(f"nested predictions L{L}: {len(storms) * (len(storms) - 1)} fits in {time.time() - t0:.0f} s", flush=True)
    return out


# ------------------------------------------------------------------ fit and apply

def run(L):
    s, rep = signals(L)
    pb = pd.read_parquet(HERE / f"results/pred_B_L{L}.parquet")
    s = s.merge(pb[KEY + ["y", "pred"]].rename(columns={"pred": "pred_B"}), on=KEY, how="left", validate="one_to_one")
    pairs =pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["pop_density_per_km2"])
    s = s.merge(pairs, on=KEY, how="left")
    nb = nested(L)
    outer_pred = {sid: g.set_index("fips").pred for sid, g in pb.groupby("storm_id")}
    s["S_raw"] = surprise(s, rep, outer_pred)
    fits, upd = [], np.full(len(s), np.nan)
    for h, ng in nb.groupby("outer"):
        inner_pred = {sid: g.set_index("fips").pred for sid, g in ng.groupby("storm_id")}
        tr = s[s.storm_id != h].merge(ng[KEY + ["pred"]].rename(columns={"pred": "p_in"}), on=KEY, how="left",
                                      validate="one_to_one")
        assert tr.p_in.notna().all()
        tr["S_in"] = surprise(tr, rep, inner_pred)
        e = tr[tr.eligible & (tr.n_passed > 0)]
        wt = e.pop_density_per_km2.to_numpy(float)
        best = (np.inf, 0.0, 0)
        for k in KS:
            for b in BETAS:
                loss = np.average(np.abs(update(e.p_in.to_numpy(), e.S_in.to_numpy(), e.n_passed.to_numpy(), b, k) - e.y), weights=wt)
                if loss < best[0] - 1e-12:
                    best = (loss, b, k)
        fits.append(dict(outer=h, beta=best[1], k=best[2], train_loss=best[0], n_train=len(e)))
        m = (s.storm_id == h).to_numpy()
        upd[m] = update(s.pred_B[m].to_numpy(), s.S_raw[m].to_numpy(), s.n_passed[m].to_numpy(), best[1], best[2])
    s["pred"] = upd
    fits = pd.DataFrame(fits)
    fits.to_csv(HERE / f"results/observed_fit_L{L}.csv", index=False)
    s.drop(columns=["pop_density_per_km2"]).to_csv(HERE / f"results/observed_L{L}.csv", index=False)
    out = s[KEY + ["y", "pred", "pred_B", "t_c", "eligible", "n_passed", "S_raw", "own_obs", "near_obs", "passed_c",
                   "notpassed_c", "peaked_c"]].rename(columns={"t_c": "issued"})
    out.to_parquet(HERE / f"results/pred_C_L{L}.parquet", index=False)
    print(f"L{L}: beta median {fits.beta.median():.2f} (range {fits.beta.min():.1f}-{fits.beta.max():.1f}), "
          f"k median {fits.k.median():.0f}; eligible pairs {s.eligible.sum()}, of which with passed counties "
          f"{(s.eligible & (s.n_passed > 0)).sum()}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, required=True)
    run(ap.parse_args().lead)
