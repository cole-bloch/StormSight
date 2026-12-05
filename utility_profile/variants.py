"""Step 6: variants V1-V3 at A12, B12, A36 vs the reference (PLAN.md section 5), placebos, per-feature information.

    V1  reference inputs + utility profile u_*        V2  reference inputs + county profile c_*
    V3  V1 + u_track (the utility's mean log10 residual in storms that made landfall >= 3 days earlier; for fold h
        from the nested predictions of fold h, so h's outcome never enters; training storms' track records use the
        same fold's nested predictions: a weak training-side leak, noted in the report)
    placebo   within each storm, whole profile rows shuffled among the storm's utilities (V1, V3: u_* and u_track
              together) or counties (V2), seed 0, refit, score
Rule (pre-set, model_fixes/common.py passes()): at A12 or B12: error-removed gain 95% CI lower bound > 0, hit not
down > 1 pt, gain > 0 in 2016-19 and 2020-25, placebo gain < half the real gain.

    .venv/bin/python utility_profile/variants.py run      -> results/summary.csv, results/pred_V*_{lead}.parquet
    .venv/bin/python utility_profile/variants.py info     -> results/feature_info.csv
    .venv/bin/python utility_profile/variants.py gust V1  -> results/summary_gust.csv (winner on gust-filled tables)
"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from harness import HERE, KEY, LEADS, ROOT, S, Z, load_lead, mf, reference, run
from nested import nested

FT = ["calm", "g30", "g40", "slope", "rain", "restore", "n40"]
U_F, C_F = [f"u_{k}" for k in FT], [f"c_{k}" for k in FT]
EPS = 1e-3
R = HERE / "results"


def util_map():
    ip = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["utility_id"])
    return ip.groupby("fips").utility_id.agg(lambda s: s.mode().iloc[0])


def util_perm(P):
    """Placebo donor map, per storm: utility -> the utility whose profile (and track record) it gets. Seed 0."""
    rng = np.random.default_rng(0)
    perm = {}
    for sid, g in P.groupby("storm_id", sort=True):
        us = np.array(sorted(g.util.dropna().unique()))
        perm[sid] = pd.Series(us[rng.permutation(len(us))], index=us)
    return perm


def profiles(placebo=None):
    """profiles.parquet with util; placebo in (None, 'util', 'county'): whole rows shuffled within each storm."""
    P = pd.read_parquet(HERE / "data/profiles.parquet")
    P["util"] = P.fips.map(util_map())
    if placebo is None:
        return P
    out = []
    if placebo == "county":
        rng = np.random.default_rng(0)
        for sid, g in P.groupby("storm_id", sort=True):
            g = g.copy()
            g[C_F] = g[C_F].to_numpy()[rng.permutation(len(g))]
            out.append(g)
        return pd.concat(out, ignore_index=True)
    perm = util_perm(P)
    for sid, g in P.groupby("storm_id", sort=True):
        g = g.copy()
        us = g.drop_duplicates("util").set_index("util")[U_F]
        g[U_F] = us.loc[g.util.map(perm[sid])].to_numpy()
        out.append(g)
    return pd.concat(out, ignore_index=True)


def table_with(lead, name, gust=False, placebo=False):
    d, tracks = load_lead(lead, gust)
    P = profiles(("county" if name == "V2" else "util") if placebo else None)
    d = d.merge(P[KEY + U_F + C_F + ["util"]], on=KEY, how="left", validate="one_to_one")
    extra = {"V1": U_F, "V2": C_F, "V3": U_F}[name]
    return d, tracks, extra


# ------------------------------------------------------------------ V3: track record, per fold

def track_record(d, nb, h, perm=None):
    """u_track per pair for fold h from the nested predictions of fold h (storm h itself has none)."""
    lf = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "landfall_time"]).groupby(
        "storm_id").landfall_time.first()
    r = nb[nb.outer == h][KEY + ["pred"]].merge(d[KEY + ["y", "util"]], on=KEY, how="left")
    r["res"] = np.log10(r.y + EPS) - np.log10(r.pred + EPS)
    r["lf"] = r.storm_id.map(lf)
    out = np.full(len(d), np.nan)
    sid = d.storm_id.to_numpy()
    for s in np.unique(sid):
        e = r[r.lf <= lf[s] - pd.Timedelta(days=3)]
        if not len(e):
            continue
        m = e.groupby("util").res.mean()
        ii = np.flatnonzero(sid == s)
        u = d.util.iloc[ii]
        if perm is not None:                               # placebo: each utility gets its donor's track record
            u = u.map(perm[s])
        out[ii] = u.map(m).to_numpy(float)
    return out


def _v3_fold(d, Zx, tracks, h, train, ut):
    dd = d.copy()
    dd["u_track"] = ut
    return mf.xfold(dd, Zx, tracks, [h], train)


def run_v3(lead, d, tracks, placebo=False):
    nb = nested(lead)
    storms = sorted(d.storm_id.unique())
    perm = util_perm(profiles()) if placebo else None   # same donors as the shuffled u_* rows
    Zx = Z(lead) + U_F + ["u_track"]
    uts = [track_record(d, nb, h, perm) for h in storms]
    res = Parallel(n_jobs=8)(delayed(_v3_fold)(d, Zx, tracks, h, [s for s in storms if s != h], ut)
                             for h, ut in zip(storms, uts))
    return pd.concat(res, ignore_index=True)


# ------------------------------------------------------------------ runs

def predict(lead, name, gust=False, placebo=False):
    d, tracks, extra = table_with(lead, name, gust, placebo)
    if name == "V3":
        return run_v3(lead, d, tracks, placebo)
    return run(lead, extra=extra, d=d, tracks=tracks)


def evaluate(lead, name, p, ref, placebo=None):
    row = mf.evaluate(p, ref, f"{name} {lead}", placebo=placebo)
    row.update(lead=lead, variant=name)
    return row


def main_run():
    rows = []
    for lead in LEADS:
        ref = reference(lead)
        for name in ("V1", "V2", "V3"):
            t0 = time.time()
            p = predict(lead, name)
            p.to_parquet(R / f"pred_{name}_{lead}.parquet", index=False)
            row = evaluate(lead, name, p, ref)
            if row["passes"]:                              # rules 1-3 met: the placebo decides
                pp = predict(lead, name, placebo=True)
                pp.to_parquet(R / f"pred_{name}_placebo_{lead}.parquet", index=False)
                row = evaluate(lead, name, p, ref, placebo=pp)
            rows.append(row)
            print(mf.show(row) + f" ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(R / "summary.csv", index=False)


def main_info():
    """Spearman of each profile feature with the A12 residual, and the gain from adding each feature alone (A12)."""
    from scipy.stats import spearmanr
    ref = reference("A12")
    d, tracks, _ = table_with("A12", "V1")
    x = ref[KEY + ["y", "pred"]].merge(d[KEY + U_F + C_F], on=KEY)
    res = np.log10(x.y + EPS) - np.log10(x.pred + EPS)
    rows = []
    for f in U_F + C_F:
        m = x[f].notna()
        rho = spearmanr(x[f][m], res[m]).statistic
        p = run("A12", extra=[f], d=d, tracks=tracks)
        c, md, mr = S.compare(S.attach(p[KEY + ["y", "pred"]]), S.attach(ref[KEY + ["y", "pred"]]), n_boot=200)
        rows.append(dict(feature=f, rho_resid=rho, hit_w=md["hit_w"], d_hit_w=c["d_hit_w"], d_removed_w=c["d_removed_w"],
                         d_removed_w_lo=c["d_removed_w_lo"], d_removed_w_hi=c["d_removed_w_hi"]))
        print(f"{f:<10} rho with A12 residual {rho:+.3f} | alone: hit {md['hit_w']:.1f}% ({c['d_hit_w']:+.1f}), "
              f"error removed {c['d_removed_w']:+.2f} [{c['d_removed_w_lo']:+.2f}, {c['d_removed_w_hi']:+.2f}]", flush=True)
    pd.DataFrame(rows).to_csv(R / "feature_info.csv", index=False)


def main_gust(name):
    rows = []
    for lead in ("A12", "B12"):
        d, tracks = load_lead(lead, gust=True)
        ref = run(lead, d=d, tracks=tracks)
        p = predict(lead, name, gust=True)
        pp = predict(lead, name, gust=True, placebo=True)
        rows.append(evaluate(lead, f"{name} gust-filled", p, ref, placebo=pp))
        print(mf.show(rows[-1]), flush=True)
    pd.DataFrame(rows).to_csv(R / "summary_gust.csv", index=False)


if __name__ == "__main__":
    {"run": main_run, "info": main_info, "gust": lambda: main_gust(sys.argv[2])}[sys.argv[1]]()
