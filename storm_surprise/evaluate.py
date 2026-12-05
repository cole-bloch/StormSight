"""Score every variant on the fair set E_L (and E_L with n_passed > 0) vs version B; apply the section 5 rule.

    .venv/bin/python storm_surprise/evaluate.py [--leads 24 18 12 6] [--tag _gust]
Writes results/summary{tag}.csv and prints one line per row.
"""
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from harness import HERE, KEY, SL, Lead, score, show

VARIANTS = ["U0", "U1", "U2", "M", "Mn"]
R = HERE / "results"


def light(L, tag="", pb=None):
    ld = Lead(L, pb=pb, tag=tag)
    return SimpleNamespace(L=L, pb=ld.pb, E=ld.E, En=ld.En, s=ld.s)


def _one(lt, v, st, tag):
    f = R / f"pred_{v}_L{lt.L}{tag}.parquet"
    if v == "C (info)":
        f = SL / f"results/pred_C2_L{lt.L}.parquet"
    if not f.exists():
        return None
    p = lt.pb[KEY].merge(pd.read_parquet(f)[KEY + ["y", "pred"]], on=KEY, how="left", validate="one_to_one")
    fp = R / f"pred_{v}_placebo_L{lt.L}{tag}.parquet"
    pl = None
    if fp.exists():
        pl = lt.pb[KEY].merge(pd.read_parquet(fp)[KEY + ["y", "pred"]], on=KEY, how="left", validate="one_to_one")
    return score(p, lt, v, mask=st, placebo=pl)


def b_row(lt, st):
    """Version B on the set, as a row (no difference; from the reference fields of a self-comparison)."""
    r = score(lt.pb, lt, "B", mask=st, n_boot=10)
    for k in list(r):
        if k.startswith("d_") or k.startswith("placebo"):
            r[k] = 0.0 if not k.endswith(("_lo", "_hi")) else np.nan
    r["rules123"], r["passes_ss"] = False, False
    return r


def run(leads, tag="", extra=("C (info)",), lights=None):
    rows, jobs = [], []
    lights = lights or {L: light(L) for L in leads}
    for L in leads:
        lt = lights[L]
        for st in ("E", "En"):
            rows.append(b_row(lt, st))
            for v in VARIANTS + [x for x in extra if L in (24, 12, 6, 3)]:
                jobs.append((lt, v, st))
    res = Parallel(n_jobs=6)(delayed(_one)(lt, v, st, tag) for lt, v, st in jobs)
    rows += [r for r in res if r is not None]
    df = pd.DataFrame(rows)
    df["L_order"] = df.L.map({24: 0, 18: 1, 12: 2, 6: 3}).fillna(9)
    order = {v: i for i, v in enumerate(["B"] + VARIANTS + list(extra))}
    df = df.sort_values(["set", "L_order", "label"], key=lambda c: c.map(order) if c.name == "label" else c)
    return df.drop(columns="L_order")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", type=int, nargs="+", default=[24, 18, 12, 6])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    df = run(a.leads, a.tag)
    df.to_csv(R / f"summary{a.tag}.csv", index=False)
    for _, r in df.iterrows():
        print(show(r))
