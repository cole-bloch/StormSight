"""Accuracy-vs-lead curve for one version (PLAN.md Phases 2 and 4).

    .venv/bin/python short_lead/curve.py A            storm lead, leads 72 ... 3 h
    .venv/bin/python short_lead/curve.py B            per-county lead
    --leads 36,24      only these leads      --rebuild   rebuild tables even if they exist

For each lead: build the inputs (build_lead.py, cached), run the best XGBoost (run_model.py), and score
on all pairs and on pairs NOT yet peaked at their issue time (peak_time > issued; PLAN.md 4.3), plus the paired
bootstrap difference against the same version at 36 h (all pairs). Writes short_lead/results/curve_<version>.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
from build_lead import build, name  # noqa: E402
from run_model import run  # noqa: E402

LEADS = [72, 48, 36, 24, 18, 12, 9, 6, 3]


def realised(p):
    """Median real lead (h from issue to landfall) over storms that had an advisory, and the 10-90% range."""
    s = p.groupby("storm_id").rc_lead_h.median().dropna()
    s = s[s > 0]
    return s.median(), s.quantile(0.1), s.quantile(0.9)


def not_peaked(p):
    return ~(pd.to_datetime(p.peak_time) <= pd.to_datetime(p.issued)).to_numpy()


def score_run(version, lead, p, ref=None):
    d = S.attach(p)
    med, lo, hi = realised(d)
    rows = []
    for subset, mask in (("all pairs", None), ("not yet peaked", not_peaked(d))):
        m = S.metrics(d, mask)
        row = dict(version=version, lead=lead, subset=subset, realised_lead_med=med, realised_lead_p10=lo,
                   realised_lead_p90=hi, notice_med=np.nanmedian(d.rc_notice_h), **m)
        if ref is not None and subset == "all pairs":
            c, _, _ = S.compare(d, S.attach(ref))
            row.update({f"vs36_{k}": v for k, v in c.items()})
        rows.append(row)
    return rows


def main(version, leads, rebuild=False):
    pc = version == "B"
    rows, preds = [], {}
    order = [36] + [L for L in leads if L != 36]                       # 36 h first: it is the reference
    for L in order:
        nm = name(L, pc, "auto")
        if rebuild or not (HERE / f"data/table_{nm}.parquet").exists():
            build(L, pc)
        preds[L] = run(nm, out=f"{version}_L{L}")
        if L in leads:
            rows += score_run(version, L, preds[L], None if L == 36 else preds[36])
            r = rows[-2]
            print(f"  {version} {L:2d} h (real {r['realised_lead_med']:.0f} h): " + S.fmt(r), flush=True)
    out = HERE / f"results/curve_{version}.csv"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_csv(out)
        new = pd.concat([old[~old.lead.isin(leads)], new], ignore_index=True)
    new.sort_values(["lead", "subset"], ascending=[False, True]).to_csv(out, index=False)
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("version", choices=["A", "B"])
    ap.add_argument("--leads", default=",".join(map(str, LEADS)))
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    main(a.version, [int(x) for x in a.leads.split(",")], a.rebuild)
