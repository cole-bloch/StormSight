"""Steps 4-6: the variants of PLAN.md section 4 and their placebos, per lead.

    U0 U1 U2   simple update (no refits; seconds)
    M  Mn      XGBoost with the surprise as inputs (46 fits per lead; ~10-20 s)
    placebo    the same with (S, n) taken from a random unit of another storm (seed 0); Mn has no placebo

    .venv/bin/python storm_surprise/run.py --leads 24 12 6 --variants U0 U1 U2
Writes results/pred_{V}_L{L}.parquet, results/pred_{V}_placebo_L{L}.parquet, results/fit_{V}_L{L}.csv (U only).
"""
import argparse
import time

from harness import HERE, Lead, placebo_map, run_M, run_U

PCOLS = {"U0": ["S0", "n"], "U1": ["S1", "n1"], "U2": ["S2", "n"], "M": ["S1", "S2", "n"]}


def go(L, variants, placebo=True, lead=None, tag=""):
    lead = lead or Lead(L, tag=tag)
    R = HERE / "results"
    for v in variants:
        t0 = time.time()
        if v.startswith("U"):
            p, fits = run_U(lead, v)
            fits.to_csv(R / f"fit_{v}_L{L}{tag}.csv", index=False)
            msg = f"beta median {fits.beta.median():+.1f} (range {fits.beta.min():+.1f}..{fits.beta.max():+.1f}), " \
                  f"k median {fits.k.median():.0f}"
        else:
            p = run_M(lead, near=(v == "Mn"))
            msg = ""
        p.to_parquet(R / f"pred_{v}_L{L}{tag}.parquet", index=False)
        if placebo and v in PCOLS:
            pm = placebo_map(lead, PCOLS[v])
            if v.startswith("U"):
                pp, pf = run_U(lead, v, placebo=pm)
                pf.to_csv(R / f"fit_{v}_placebo_L{L}{tag}.csv", index=False)
                msg += f"; placebo beta median {pf.beta.median():+.1f}"
            else:
                pp = run_M(lead, placebo=pm)
            pp.to_parquet(R / f"pred_{v}_placebo_L{L}{tag}.parquet", index=False)
        print(f"{v} L{L}{tag}: {time.time() - t0:.0f} s {msg}", flush=True)
    return lead


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", type=int, nargs="+", default=[24, 18, 12, 6])
    ap.add_argument("--variants", nargs="+", default=["U0", "U1", "U2", "M", "Mn"])
    ap.add_argument("--no-placebo", action="store_true")
    a = ap.parse_args()
    for L in a.leads:
        go(L, a.variants, placebo=not a.no_placebo)
