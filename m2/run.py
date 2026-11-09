"""Milestone 2 prototype: train the fragility network, predict test storms from simulated scenarios, evaluate.

Train: storms with landfall <= 2021 (34 storms), BEST-TRACK hazard + static county features.
Test:  2022-2025 storms, forecast_leads rows at 72/48/24/12 h. Hazard comes only from the NHC advisory:
  sim      50 simulated tracks x 4 draws  (forecast uncertainty + storm latent + likelihood noise)
  nosim    unperturbed advisory  x 200 draws (no forecast-error simulation: the ablation)
  hindcast best-track hazard     x 200 draws (perfect-forecast upper bound; not a forecast)
Draws share one storm latent u per (storm, draw) across all counties and leads, so draws are coherent worlds
and regional totals can be summed draw by draw.
Writes m2/out/{metrics.csv, totals.csv, timing.csv, samples.npz}.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2 import model as M                                                   # noqa: E402
from m2.data import (pairs, split, Scaler, HAZARD, STATIC, OUT, LEADS, SEVERE,  # noqa: E402
                     TIMING_MIN_Y)

N_SEEDS, STEPS, WD, K = 5, 400, 1e-2, 4


def train_ensemble(P, train):
    a = P[P.storm_id.isin(train)]
    sc = Scaler().fit(a, HAZARD + STATIC)
    ids = {s: i for i, s in enumerate(sorted(a.storm_id.unique()))}
    nets = [M.train(sc.transform(a), a.y.to_numpy(np.float32), a.delay_h.to_numpy(), a.storm_id.map(ids).to_numpy(),
                    len(ids), seed=s, steps=STEPS, wd=WD)[0] for s in range(N_SEEDS)]
    return nets, sc


def draw(nets, sc, frames, storms, rng):
    """frames: list of DataFrames (row-aligned), one per draw. Returns share draws, delay draws, pi."""
    us = sorted(set(storms))
    Y, D, PI = [], [], []
    for f in frames:
        u = dict(zip(us, rng.standard_normal(len(us))))
        y, d, pi = M.sample(nets, sc.transform(f), np.array([u[s] for s in storms]), rng)
        Y.append(y); D.append(d); PI.append(pi)
    return np.array(Y), np.array(D), np.array(PI)


def roc_auc_score(label, score):
    """AUC as the Mann-Whitney U statistic: P(score of a random positive > score of a random negative)."""
    label = np.asarray(label, bool)
    r = rankdata(score)
    n1, n0 = label.sum(), (~label).sum()
    return (r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def crps(S, y):
    """Sample CRPS = E|X - y| - 0.5 E|X - X'| (X, X' independent draws), per row."""
    h = len(S) // 2
    return np.abs(S - y).mean(0) - 0.5 * np.abs(S[:h] - S[h:2 * h]).mean(0)


def crps_quantiles(Q, qs, y):
    """CRPS approximated by twice the mean pinball loss over the quantile levels."""
    e = y[:, None] - Q
    return 2 * np.mean(np.maximum(qs * e, (qs - 1) * e), axis=1)


def per_storm(fn, df, col):
    v = [fn(g[col].to_numpy(), g.y.to_numpy()) for _, g in df.groupby("storm_id") if g.y.nunique() > 1]
    return float(np.nanmean(v))


def main():
    rng = np.random.default_rng(0)
    train, test = split()
    P = pairs()
    nets, sc = train_ensemble(P, train)

    sim = pd.read_parquet(OUT / "scenarios.parquet")
    static = P[["storm_id", "fips", "y", "customers", "peak_time", *STATIC]]
    key = ["storm_id", "fips", "lead_bucket_h"]
    rows = sim[sim.scenario == -1][key].drop_duplicates().sort_values(key).reset_index(drop=True)
    rows = rows.merge(static, on=["storm_id", "fips"], how="left")
    storms = rows.storm_id.to_numpy()

    def frames_for(s):
        f = sim[sim.scenario == s].drop_duplicates(key)
        return rows[key].merge(f, on=key, how="left").merge(static, on=["storm_id", "fips"], how="left")

    sim_frames = {s: frames_for(s) for s in range(-1, sim.scenario.max() + 1)}
    S_sim, D_sim, _ = draw(nets, sc, [sim_frames[s] for s in range(sim.scenario.max() + 1) for _ in range(K)], storms, rng)
    S_nos, D_nos, _ = draw(nets, sc, [sim_frames[-1]] * 200, storms, rng)
    hind = rows[key].merge(P[["storm_id", "fips", *HAZARD, *STATIC]], on=["storm_id", "fips"], how="left")
    S_hind, _, _ = draw(nets, sc, [hind] * 200, storms, rng)
    arr_sim = np.array([sim_frames[s].arrival_time.to_numpy() for s in range(sim.scenario.max() + 1) for _ in range(K)])
    np.savez_compressed(OUT / "samples.npz", sim=S_sim.astype(np.float32), nosim=S_nos.astype(np.float32),
                        hind=S_hind.astype(np.float32))
    rows.to_parquet(OUT / "rows.parquet", index=False)

    base = pd.read_parquet(OUT / "baselines.parquet")
    ev = rows[key + ["y", "customers"]].merge(base, on=key, how="left")
    qcols = [c for c in base.columns if c.startswith("q")]
    qs = np.array([float(c[1:]) for c in qcols])
    Qb = ev[qcols].to_numpy()

    # ---------------- county metrics per lead
    preds = {}
    for name, S in [("sim", S_sim), ("nosim", S_nos), ("hindcast", S_hind)]:
        preds[name] = dict(mean=S.mean(0), med=np.median(S, 0), p_sev=(S >= SEVERE).mean(0), crps=crps(S, ev.y.to_numpy()),
                           lo=np.quantile(S, 0.1, 0), hi=np.quantile(S, 0.9, 0))
    preds["xgb"] = dict(mean=ev.xgb.to_numpy(), med=ev.xgb.to_numpy(), p_sev=ev.xgb.to_numpy(),
                        crps=np.abs(ev.xgb.to_numpy() - ev.y.to_numpy()), lo=None, hi=None)
    i10, i50, i90 = [int(np.argmin(np.abs(qs - a))) for a in (0.1, 0.5, 0.9)]
    preds["qxgb"] = dict(mean=Qb.mean(1), med=Qb[:, i50], p_sev=(Qb >= SEVERE).mean(1),
                         crps=crps_quantiles(Qb, qs, ev.y.to_numpy()), lo=Qb[:, i10], hi=Qb[:, i90])
    rec = []
    for lead in LEADS:
        m = (ev.lead_bucket_h == lead).to_numpy()
        e = ev[m].copy()
        sev = (e.y >= SEVERE).to_numpy()
        for name, pr in preds.items():
            e["pm"], e["pmed"] = pr["mean"][m], pr["med"][m]
            r = dict(lead=lead, model=name, n=int(m.sum()), storms=e.storm_id.nunique(),
                     rho=per_storm(lambda a, b: spearmanr(a, b)[0], e, "pm"),
                     mae=per_storm(lambda a, b: np.mean(np.abs(a - b)), e, "pmed"),
                     auc=roc_auc_score(sev, pr["p_sev"][m]) if 0 < sev.sum() < len(sev) else np.nan,
                     crps=float(np.mean(pr["crps"][m])))
            if pr["lo"] is not None:
                r["cov80"] = float(np.mean((e.y >= pr["lo"][m]) & (e.y <= pr["hi"][m])))
            rec.append(r)
    met = pd.DataFrame(rec)
    met.to_csv(OUT / "metrics.csv", index=False)
    print(met.round(3).to_string(index=False))

    # ---------------- reliability of P(severe) (pooled over leads)
    rel = []
    for name in ["sim", "nosim", "qxgb"]:
        p = preds[name]["p_sev"]
        bins = np.array([0, .05, .15, .3, .5, .7, 1.0001])
        b = np.digitize(p, bins) - 1
        for k in range(len(bins) - 1):
            sel = b == k
            if sel.sum() >= 20:
                rel.append(dict(model=name, bin=k, p_mean=p[sel].mean(), freq=(ev.y.to_numpy()[sel] >= SEVERE).mean(),
                                n=int(sel.sum())))
    pd.DataFrame(rel).to_csv(OUT / "reliability.csv", index=False)

    # ---------------- regional totals: sum of county peaks, customers out
    tot = []
    for (sid, lead), g in ev.groupby(["storm_id", "lead_bucket_h"]):
        idx = g.index.to_numpy()
        c = g.customers.to_numpy()
        actual = float((g.y * c).sum())
        for name, S in [("sim", S_sim), ("nosim", S_nos)]:
            T = S[:, idx] @ c
            tot.append(dict(storm_id=sid, lead=lead, model=name, actual=actual, mean=T.mean(), lo=np.quantile(T, .1),
                            hi=np.quantile(T, .9), p_above_actual=(T >= actual).mean()))
        Tq = Qb[idx] .T @ c
        tot.append(dict(storm_id=sid, lead=lead, model="qxgb (summed quantiles)", actual=actual, mean=float(Qb[idx].mean(1) @ c),
                        lo=float(Qb[idx, i10] @ c), hi=float(Qb[idx, i90] @ c), p_above_actual=np.nan))
        tot.append(dict(storm_id=sid, lead=lead, model="xgb", actual=actual, mean=float(g.xgb @ c), lo=np.nan, hi=np.nan,
                        p_above_actual=np.nan))
    tot = pd.DataFrame(tot)
    tot["covered80"] = (tot.actual >= tot.lo) & (tot.actual <= tot.hi)
    tot.to_csv(OUT / "totals.csv", index=False)
    print("\nregional-total 80% coverage by model:\n", tot.dropna(subset=["lo"]).groupby("model").covered80.mean().round(2))

    # ---------------- peak timing (counties with >= 5% out and a recorded peak)
    a = P[P.storm_id.isin(train)]
    med_delay = float(a.loc[(a.y >= TIMING_MIN_Y), "delay_h"].median())
    m = ((ev.y >= TIMING_MIN_Y) & rows.peak_time.notna()).to_numpy()
    def hours(t):        # datetimes -> float hours since epoch (NaT -> nan)
        t = pd.to_datetime(pd.Series(np.asarray(t).ravel()))
        return ((t - pd.Timestamp("1970-01-01")) / pd.Timedelta(hours=1)).to_numpy().reshape(np.shape(t.values))

    arr0 = hours(sim_frames[-1].arrival_time.to_numpy())
    arr_h = hours(arr_sim.ravel()).reshape(arr_sim.shape)
    t_pk = arr_h + np.clip(D_sim, -23, 24 * 7)            # predicted peak time per draw (hours)
    actual = hours(rows.peak_time.to_numpy())
    tim = pd.DataFrame({"storm_id": storms, "fips": rows.fips, "lead": ev.lead_bucket_h, "y": ev.y,
                        "err_model_h": np.nanmedian(t_pk, 0) - actual,
                        "err_base_h": arr0 + med_delay - actual,
                        "lo_h": np.nanquantile(t_pk, .1, 0) - actual,
                        "hi_h": np.nanquantile(t_pk, .9, 0) - actual})[m]
    tim.to_csv(OUT / "timing.csv", index=False)
    tsum = tim.groupby("lead").agg(n=("y", "size"), mae_model_h=("err_model_h", lambda x: x.abs().median()),
                                   mae_base_h=("err_base_h", lambda x: x.abs().median()),
                                   cov80=("lo_h", lambda x: np.nan))
    tsum["cov80"] = tim.groupby("lead").apply(lambda g: ((g.lo_h <= 0) & (g.hi_h >= 0)).mean())
    print(f"\npeak timing (median abs error, h; baseline = forecast arrival + train median delay {med_delay:.1f} h):\n",
          tsum.round(2))
    tsum.to_csv(OUT / "timing_summary.csv")


if __name__ == "__main__":
    main()
