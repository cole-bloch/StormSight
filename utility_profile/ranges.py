"""Part B (PLAN.md section 8): 80% ranges whose residual pool depends on the predicted level, kept only if nothing
gets worse.

Baseline = fix 6 (model_fixes/fix6_intervals.py, its "chosen" method): log10(track prediction + e) + quantiles of the
OTHER storms' true-track residuals; joint or joint-scaled per held-out storm (_choose_one).
New = the same, but the residual pool is conditional on the predicted level: the other storms' pairs are split into
3 bins at the terciles of their true-track predictions (computed on the pool, without the held-out storm); each
county of the held-out storm uses the pool of the bin its mean prediction falls in. The joint / joint-scaled choice
per held-out storm is the fix-6 choice (unchanged). Point predictions are unchanged (asserted).
Version B uses run_split on table L12_pc (NOT run_C, which would add observed outages).

Scores per lead: 80% coverage (unweighted u, density-weighted w) all / severe / non-severe / 2016-19 / 2020-25,
mean width, CRPS (19 levels), state-total coverage; storm-bootstrap 95% interval of the severe-coverage gain.
Keep rule (all must hold at all three leads, else keep fix 6 everywhere):
  1 overall coverage (u) in 77-83%, overall and in each half    2 severe coverage (u and w) up, bootstrap lo > 0
  3 non-severe coverage (u) >= 75%                               4 CRPS (u) not higher
  5 state-total coverage not down by > 2 pts                     6 mean width (u) not up by > 25%

    .venv/bin/python utility_profile/ranges.py [--point NAME]   -> results/ranges.csv, results/ranges_rule.csv
"""
import argparse
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from harness import HERE, KEY, LEADS, MF, ROOT, load_lead, mf, reference, run

sys.path.insert(0, str(MF))
from fix6_intervals import E, LV, QS, _choose_one, coverage, interval  # noqa: E402
from run_m3 import crps_quantiles  # noqa: E402

I10, I90 = list(QS).index(0.1), list(QS).index(0.9)


def point(lead, extra=(), d=None, tracks=None):
    if d is None:
        d, tracks = load_lead(lead)
    pm, ex = run(lead, extra=extra, d=d, tracks=tracks, per_track=True)
    ptt = run(lead, extra=extra, d=d, tracks=tracks, truetrack=True)
    return pm.reset_index(drop=True), ex, ptt


def build(pm, ex, ptt):
    P = {k: v for e in ex for k, v in e.items() if k != "train"}
    storms = sorted(pm.storm_id.unique())
    ptt = ptt.set_index(KEY).loc[pd.MultiIndex.from_frame(pm[KEY])].reset_index()
    w_all = pm[KEY].merge(mf.pairs(), on=KEY, how="left").pop_density_per_km2.to_numpy(float)
    idx = {s: np.flatnonzero(pm.storm_id.to_numpy() == s) for s in storms}
    for s in storms:
        assert np.allclose(P[s].mean(0), pm.pred.to_numpy()[idx[s]], atol=1e-9)
    y_all, pt_all = pm.y.to_numpy(), ptt.pred.to_numpy()
    R = {s: np.log10(y_all[idx[s]] + E) - np.log10(pt_all[idx[s]] + E) for s in storms}
    T = {s: pt_all[idx[s]] for s in storms}
    Sd = {s: np.log10(P[s] + E).std(0) for s in storms}
    y = {s: y_all[idx[s]] for s in storms}
    w = {s: w_all[idx[s]] for s in storms}
    return storms, idx, P, R, T, Sd, y, w, w_all


def ranges(pm, ex, ptt, seed=0):
    storms, idx, P, R, T, Sd, y, w, w_all = build(pm, ex, ptt)
    ch = Parallel(n_jobs=8)(delayed(_choose_one)(h, storms, P, R, Sd, y, w) for h in storms)
    cmap = pd.DataFrame(ch, columns=["storm_id", "method", "a", "b"]).set_index("storm_id").method
    Q = {m: np.zeros((len(pm), len(QS))) for m in ("fix6", "new")}
    Sdraw = {m: {} for m in Q}
    rng = np.random.default_rng(seed)
    pred = pm.pred.to_numpy()
    for h in storms:
        pool = np.concatenate([R[t] for t in storms if t != h])
        spool = np.concatenate([Sd[t] for t in storms if t != h])
        tpool = np.concatenate([T[t] for t in storms if t != h])
        ii = idx[h]
        sc = cmap[h] == "joint-scaled"
        Q["fix6"][ii] = interval(P[h], pool, spool, sc)
        cut = np.quantile(tpool, [1 / 3, 2 / 3])
        bp = np.digitize(tpool, cut)                       # pool bins 0, 1, 2
        bh = np.digitize(pred[ii], cut)                    # held-out counties' bins (by their mean prediction)
        for b in range(3):
            m = bh == b
            if m.any():
                Q["new"][ii[m]] = interval(P[h][:, m], pool[bp == b], spool[bp == b], sc)
        # joint draws for state totals: draw k = track k + ONE residual quantile u_k shared by the storm's counties
        u = rng.uniform(0, 1, len(P[h]))
        lp = np.log10(P[h] + E)
        for name in Q:
            add = np.zeros_like(lp)
            for b in (range(3) if name == "new" else [None]):
                m = np.ones(len(ii), bool) if b is None else (bh == b)
                pl = pool if b is None else pool[bp == b]
                sp = spool if b is None else spool[bp == b]
                if not m.any():
                    continue
                if sc:
                    s0 = np.median(sp)
                    add[:, m] = np.quantile(pl / (s0 + sp), u)[:, None] * (s0 + Sd[h][m])[None, :]
                else:
                    add[:, m] = np.quantile(pl, u)[:, None]
            Sdraw[name][h] = np.clip(10 ** (lp + add) - E, 0, 1)
    return Q, Sdraw, cmap, w_all


def state_cov(pm, Sdraw):
    meta = pm[KEY + ["y"]].merge(pd.read_parquet(ROOT / "data/processed/modeling_table.parquet",
                                                columns=KEY + ["customers"]), on=KEY, how="left").merge(
        pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["state"]), on=KEY,
        how="left")
    out = {}
    for name, Sd in Sdraw.items():
        cov = []
        for (sid, st), g in meta.groupby(["storm_id", "state"]):
            pos = np.searchsorted(np.flatnonzero(pm.storm_id.to_numpy() == sid), g.index.to_numpy())
            Tt = Sd[sid][:, pos] @ g.customers.to_numpy(float)
            act = float(g.y.to_numpy() @ g.customers.to_numpy(float))
            cov.append(np.quantile(Tt, .1) <= act <= np.quantile(Tt, .9))
        out[name] = 100 * np.mean(cov)
    return out


def scores(lead, pm, Q, w_all, stc, n_boot=1000, seed=0):
    yr = pm[KEY].merge(mf.pairs(), on=KEY, how="left").year.to_numpy()
    y = pm.y.to_numpy()
    sev = y > 0.2
    one = np.ones(len(y))
    rows = {}
    for name, q in Q.items():
        lo, hi = q[:, I10], q[:, I90]
        r = dict(lead=lead, method=name)
        for sub, mk in (("all", np.ones(len(y), bool)), ("severe", sev), ("nonsevere", ~sev),
                        ("2016-19", yr <= 2019), ("2020-25", yr >= 2020)):
            r[f"cov_u_{sub}"] = 100 * coverage(lo[mk], hi[mk], y[mk], one[mk])
            r[f"cov_w_{sub}"] = 100 * coverage(lo[mk], hi[mk], y[mk], w_all[mk])
        r["width_u"], r["width_w"] = np.mean(hi - lo), np.average(hi - lo, weights=w_all)
        cr = crps_quantiles(q, QS, y)
        r["crps_u"], r["crps_w"] = cr.mean(), np.average(cr, weights=w_all)
        r["state_cov"] = stc[name]
        rows[name] = r
    # storm bootstrap of the severe-coverage gain
    sid = pm.storm_id.to_numpy()
    storms = np.array(sorted(set(sid)))
    ix = {s: np.flatnonzero(sid == s) for s in storms}
    cin = {n: (y >= q[:, I10]) & (y <= q[:, I90]) for n, q in Q.items()}
    rng = np.random.default_rng(seed)
    du, dw = [], []
    for _ in range(n_boot):
        ii = np.concatenate([ix[s] for s in rng.choice(storms, len(storms))])
        m = sev[ii]
        a, b = cin["new"][ii][m], cin["fix6"][ii][m]
        du.append(100 * (a.mean() - b.mean()))
        ww = w_all[ii][m]
        dw.append(100 * (np.average(a, weights=ww) - np.average(b, weights=ww)))
    r = rows["new"]
    r["d_sev_u"], r["d_sev_w"] = r["cov_u_severe"] - rows["fix6"]["cov_u_severe"], r["cov_w_severe"] - rows["fix6"]["cov_w_severe"]
    r["d_sev_u_lo"], r["d_sev_u_hi"] = np.percentile(du, [2.5, 97.5])
    r["d_sev_w_lo"], r["d_sev_w_hi"] = np.percentile(dw, [2.5, 97.5])
    return list(rows.values())


def rule(df):
    out = []
    for lead, g in df.groupby("lead", sort=False):
        o, n = g[g.method == "fix6"].iloc[0], g[g.method == "new"].iloc[0]
        checks = {
            "1 overall coverage 77-83% (all, 2016-19, 2020-25)": all(77 <= n[f"cov_u_{s}"] <= 83 for s in ("all", "2016-19", "2020-25")),
            "2 severe coverage up (u and w), bootstrap lo > 0": n.d_sev_u_lo > 0 and n.d_sev_w_lo > 0,
            "3 non-severe coverage >= 75%": n.cov_u_nonsevere >= 75,
            "4 CRPS not higher": n.crps_u <= o.crps_u,
            "5 state-total coverage not down > 2 pts": n.state_cov >= o.state_cov - 2,
            "6 width not up > 25%": n.width_u <= 1.25 * o.width_u,
        }
        for k, v in checks.items():
            out.append(dict(lead=lead, check=k, ok=bool(v)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", default="reference", help="'reference' or a variant name from part A")
    a = ap.parse_args()
    rows = []
    for lead in LEADS:
        if a.point == "reference":
            pm, ex, ptt = point(lead)
            ref = reference(lead).set_index(KEY).loc[pd.MultiIndex.from_frame(pm[KEY])].reset_index()
            assert np.abs(pm.pred.to_numpy() - ref.pred.to_numpy()).max() == 0, "point predictions changed"
        else:
            from variants import table_with  # noqa: E402  (part A winner)
            d, tracks, extra = table_with(lead, a.point)
            pm, ex, ptt = point(lead, extra, d, tracks)
        Q, Sdraw, cmap, w_all = ranges(pm, ex, ptt)
        stc = state_cov(pm, Sdraw)
        rs = scores(lead, pm, Q, w_all, stc)
        rows += rs
        out = pm[KEY + ["y", "pred"]].copy()
        for m, q in Q.items():
            out[f"{m}_lo"], out[f"{m}_hi"] = q[:, I10], q[:, I90]
        out.to_parquet(HERE / f"results/pred_ranges_{lead}.parquet", index=False)
        for r in rs:
            print(f"{lead} {r['method']:<5} cover all {r['cov_u_all']:.1f}% (w {r['cov_w_all']:.1f}) | severe "
                  f"{r['cov_u_severe']:.1f}% (w {r['cov_w_severe']:.1f}) | non-severe {r['cov_u_nonsevere']:.1f} | "
                  f"halves {r['cov_u_2016-19']:.1f}/{r['cov_u_2020-25']:.1f} | width {r['width_u']:.3f} | "
                  f"CRPS {r['crps_u']:.4f} | states {r['state_cov']:.1f}%"
                  + (f" | severe gain u {r['d_sev_u']:+.1f} [{r['d_sev_u_lo']:+.1f}, {r['d_sev_u_hi']:+.1f}], "
                     f"w {r['d_sev_w']:+.1f} [{r['d_sev_w_lo']:+.1f}, {r['d_sev_w_hi']:+.1f}]" if r['method'] == 'new' else ""),
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / f"results/ranges{'' if a.point == 'reference' else '_' + a.point}.csv", index=False)
    rl = rule(df)
    rl.to_csv(HERE / f"results/ranges_rule{'' if a.point == 'reference' else '_' + a.point}.csv", index=False)
    print(rl.to_string(index=False))
    print("KEEP new ranges" if rl.ok.all() else "REMOVE new ranges (keep fix 6): " +
          "; ".join(f"{r.lead} {r.check}" for r in rl[~rl.ok].itertuples()))
