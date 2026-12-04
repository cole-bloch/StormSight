"""Phase 4-6 analysis tables from the saved predictions (no model runs).

    .venv/bin/python short_lead/analysis.py
Writes in results/:
    notice.csv          per version and lead: median REAL notice (hours from the forecast's issue time to the storm's
                        actual closest approach to each county; time_near is used for this analysis only, never as an
                        input) and the headline scores, on all pairs
    notice_matched.csv  version B (and C) at each lead vs version A interpolated to the same median real notice
    late_counties.csv   scores on counties the storm reached more than 12 h after landfall (where per-county lead
                        should help), A vs B at each lead
    helene.csv          B - A and C - B differences with and without Helene (AL092024)
    observed_eval.csv   version C vs B on eligible pairs (not passed, not peaked at their issue time), with bootstrap
    cases.csv           Helene, Ian and Michael: per-county B and C forecasts at 12 h and 6 h per-county lead
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402

R = HERE / "results"
LEADS = [72, 48, 36, 24, 18, 12, 9, 6, 3]
C_LEADS = [24, 12, 6, 3]
CASES = {"AL092024": "Helene", "AL092022": "Ian", "AL142018": "Michael"}


def load(v, L):
    f = R / f"pred_{v}_L{L}.parquet"
    if not f.exists():
        return None
    p = pd.read_parquet(f)
    if "obs_S" in p and "S_raw" not in p:
        p["S_raw"] = p.obs_S
    d = S.attach(p[["storm_id", "fips", "y", "pred"]].copy())
    for c in ("issued", "eligible", "pred_B", "n_passed", "S_raw", "own_obs", "rc_lead_h"):
        if c in p:
            d[c] = p[c].to_numpy() if len(p) == len(d) and (p.fips.values == d.fips.values).all() else \
                d[["storm_id", "fips"]].merge(p, on=["storm_id", "fips"], how="left")[c].to_numpy()
    d["real_notice_h"] = (pd.to_datetime(d.time_near) - pd.to_datetime(d.issued)).dt.total_seconds() / 3600
    return d


def notice_table():
    rows = []
    for v in ("A", "B", "C", "C2"):
        for L in LEADS:
            d = load(v, L)
            if d is None:
                continue
            m = S.metrics(d)
            sev = d.y > 0.2
            rows.append(dict(version=v, lead=L, notice_med=d.real_notice_h.median(),
                             notice_med_severe=d.real_notice_h[sev].median(), **m))
    t = pd.DataFrame(rows)
    t.to_csv(R / "notice.csv", index=False)
    return t


def notice_matched(t):
    a = t[t.version == "A"].sort_values("notice_med")
    rows = []
    for _, r in t[t.version != "A"].iterrows():
        x = r.notice_med
        inside = a.notice_med.min() <= x <= a.notice_med.max()
        hit_a = np.interp(x, a.notice_med, a.hit_w) if inside else np.nan
        rem_a = np.interp(x, a.notice_med, a.removed_w) if inside else np.nan
        rows.append(dict(version=r.version, lead=r.lead, notice_med=x, hit_w=r.hit_w, hit_w_A_same_notice=hit_a,
                         gain_hit_w=r.hit_w - hit_a, removed_w=r.removed_w, removed_w_A_same_notice=rem_a,
                         gain_removed_w=r.removed_w - rem_a))
    out = pd.DataFrame(rows)
    out.to_csv(R / "notice_matched.csv", index=False)
    return out


def late_counties():
    rows = []
    for L in LEADS:
        a, b = load("A", L), load("B", L)
        if a is None or b is None:
            continue
        late = ((pd.to_datetime(a.time_near) - pd.to_datetime(a.landfall_time)).dt.total_seconds() / 3600 > 12).to_numpy()
        c, mb, ma = S.compare(b, a, mask=late)          # compare(new, ref) -> (diffs, new metrics, ref metrics)
        rows.append(dict(lead=L, pairs=int(late.sum()), severe=int((a.y[late] > 0.2).sum()), hit_w_A=ma["hit_w"],
                         hit_w_B=mb["hit_w"], rand_w=ma["rand_w"], removed_w_A=ma["removed_w"],
                         removed_w_B=mb["removed_w"], **c))
    out = pd.DataFrame(rows)
    out.to_csv(R / "late_counties.csv", index=False)
    return out


def helene():
    rows = []
    for L in LEADS:
        for new, ref in (("B", "A"), ("C", "B"), ("C2", "B")):
            n, r = load(new, L), load(ref, L)
            if n is None or r is None:
                continue
            for lab, keep in (("all 46 storms", None), ("without Helene", (n.storm_id != "AL092024").to_numpy())):
                mask = keep if new == "B" else (n.eligible.fillna(False).astype(bool).to_numpy() & (True if keep is None else keep))
                c, mn, mr = S.compare(n, r, mask=mask)
                rows.append(dict(compare=f"{new} - {ref}", lead=L, storms=lab, d_hit_w=c["d_hit_w"], lo=c["d_hit_w_lo"],
                                 hi=c["d_hit_w_hi"], d_removed_w=c["d_removed_w"], d_removed_w_lo=c["d_removed_w_lo"],
                                 d_removed_w_hi=c["d_removed_w_hi"], storms_better=c["storms_better_maew"]))
    out = pd.DataFrame(rows)
    out.to_csv(R / "helene.csv", index=False)
    return out


def observed_eval():
    rows, cases = [], []
    for v, L in [(v, L) for v in ("C", "C2") for L in C_LEADS]:
        c_ = load(v, L)
        if c_ is None:
            continue
        b = c_.assign(pred=c_.pred_B)
        el = c_.eligible.fillna(False).astype(bool).to_numpy()
        withobs = el & (c_.n_passed > 0).to_numpy()
        for lab, mask in (("eligible (not passed, not peaked)", el), ("eligible with passed counties", withobs),
                          ("all pairs", None)):
            if mask is not None and mask.sum() < 50:
                continue
            c, mc, mb = S.compare(c_, b, mask=mask)
            rows.append(dict(version=v, lead=L, subset=lab, pairs=mc["pairs"], severe=mc["severe"], hit_w_B=mb["hit_w"],
                             hit_w_C=mc["hit_w"], rand_w=mc["rand_w"], removed_w_B=mb["removed_w"],
                             removed_w_C=mc["removed_w"], hit_u_B=mb["hit_u"], hit_u_C=mc["hit_u"], **c))
        for sid, name in CASES.items():
            g = c_[c_.storm_id == sid]
            mt = pd.read_parquet(HERE.parent / "data/processed/modeling_table.parquet",
                                 columns=["storm_id", "fips", "county", "state"])
            g = g.merge(mt, on=["storm_id", "fips"], how="left")
            for _, r in g.iterrows():
                cases.append(dict(version=v, storm=name, lead=L, county=f"{r.county}, {r.state}", fips=r.fips, y=r.y, pred_B=r.pred_B,
                                  pred_C=r.pred, S_raw=r.S_raw, n_passed=r.n_passed, own_obs=r.own_obs,
                                  eligible=r.eligible, issued=r.issued))
    out = pd.DataFrame(rows)
    out.to_csv(R / "observed_eval.csv", index=False)
    pd.DataFrame(cases).to_csv(R / "cases.csv", index=False)
    return out


if __name__ == "__main__":
    t = notice_table()
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(t[["version", "lead", "notice_med", "hit_w", "rand_w", "removed_w", "hit_u", "rho", "auc"]].round(2).to_string(index=False))
        print(notice_matched(t).round(2).to_string(index=False))
        print(late_counties()[["lead", "pairs", "severe", "hit_w_A", "hit_w_B", "d_hit_w", "d_hit_w_lo", "d_hit_w_hi",
                               "d_removed_w"]].round(2).to_string(index=False))
        print(helene().round(2).to_string(index=False))
        o = observed_eval()
        if len(o):
            print(o[["version", "lead", "subset", "pairs", "severe", "hit_w_B", "hit_w_C", "d_hit_w", "d_hit_w_lo", "d_hit_w_hi",
                     "removed_w_B", "removed_w_C", "d_removed_w_lo", "d_removed_w_hi", "storms_better_maew"]].round(2).to_string(index=False))
