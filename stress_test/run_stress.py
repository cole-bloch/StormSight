"""Run the stress tests: give every row of scenarios.csv to the final outage model and check the answers.

    .venv/bin/python stress_test/run_stress.py [scenarios.csv]   -> stress_test/results.csv, stress_test/RESULTS.md
    .venv/bin/python stress_test/run_stress.py --pred my_preds.csv
        score ANOTHER model instead: my_preds.csv holds row_id and pred (share of customers out, 0 to 1) for every row
        of scenarios.csv; no training, same checks and tables (-> results_<name>.csv, RESULTS_<name>.md)

The model is the final StormSight outage model (homemade/run.py, version pictures_global_unet, 12 h before landfall):
the average of four XGBoost versions x 5 seeds, with NHC's inputs removed and our storm inputs, wind chances and county
U-Net land measures added. Exactly as in the leave-one-storm-out runs, it is trained on the other 45 storms (true
tracks) and never on the storm a scenario row was copied from (template_storm). The storm path is read from the
row's g_* columns, as the single-path forecast is.

Self-check: the same code, with the inputs of the saved "our path, single forecast" row, must reproduce that row's
saved predictions for Michael 2018 (followup/data/headline_pred.parquet).
XGBoost only; never import PyTorch here.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "best_model"))
import bench as lab  # noqa: E402
from finalists import FINAL  # noqa: E402

FOUR = FINAL["mean of four"]
SEEDS = range(5)
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
NOW, CHANCE = ["o_vmax_now", "o_mslp_now"], ["o_p34", "o_p50", "o_p64", "o_spread_km"]
LAND = [f"land_u_{c}" for c in ("tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall",
                                "trees_near_built", "water_frac", "crop_frac")]
G = lab.G
TOL = 0.01          # 1 point of customers out: smaller wiggles do not count as breaking a ladder


def spec_of(s, extra):
    s = dict(s)
    s["drop"] = [c for c in NHC if c in Z]
    s["extra"] = list(extra)
    return s


def job(d, X, hold, s, seed, extra):
    """Train one version on every storm except `hold`; predict the rows X (inputs + g_* path)."""
    raw, zz, target, eps = lab.fit(d[d.storm_id != hold], Z, spec_of(s, extra), seed)
    return np.clip(lab.INV[target](raw(X[zz + G]), eps), 0, 1)


def predict(d, X, extra, n_jobs=8):
    """Final model's share out for every row of X, each row's template storm held out of training."""
    out = np.full(len(X), np.nan)
    holds = sorted(X.template_storm.unique())
    tasks = [(h, s, seed) for h in holds for s in FOUR for seed in SEEDS]
    res = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(job)(d, X[X.template_storm == h], h, s, seed, extra) for h, s, seed in tasks)
    for h in holds:
        m = (X.template_storm == h).to_numpy()
        out[m] = np.mean([r for (hh, _, _), r in zip(tasks, res) if hh == h], axis=0)   # seeds, then versions: equal weights
    return out


def self_check(d):
    sid = "AL142018"
    x = d[d.storm_id == sid].copy()
    x["template_storm"] = sid
    x[G] = x[lab.G_FC].to_numpy()
    p = predict(d, x, NOW)
    saved = pd.read_parquet(ROOT / "followup/data/headline_pred.parquet")
    saved = x[["fips"]].merge(saved[saved.storm_id == sid], on="fips", how="left").single_path.to_numpy()
    return float(np.abs(p - saved).max())


# ---------------------------------------------------------------- checks (rules fixed before the first run)

def pct(x):
    return f"{100 * x:.1f}%"


def ladder(R, test, direction):
    """Share of counties whose prediction never moves the wrong way by more than TOL along the test's steps."""
    w = R[R.test == test].pivot_table(index=["template_storm", "fips"], columns="step", values="pred")
    dif = np.diff(w.to_numpy(), axis=1) * direction
    return float((dif >= -TOL).all(axis=1).mean())


def med(R, test, step):
    return float(R[(R.test == test) & (R.step == step)].pred.median())


def paired(R, test, a, b):
    """Median over counties of (step a - step b)."""
    w = R[R.test == test].pivot_table(index=["template_storm", "fips"], columns="step", values="pred")
    return float((w[a] - w[b]).median())


def checks(R):
    c = []
    t1 = R[R.test == "T1"]
    c.append(("T1", "calm day: every county under 2% and the median under 1%",
              t1.pred.max() < 0.02 and t1.pred.median() < 0.01,
              f"median {pct(t1.pred.median())}, highest {pct(t1.pred.max())}; counties' ordinary-day level: median "
              f"{pct(t1.county_ordinary_day.median())}"))
    c.append(("T2", "10,000 mph direct hit: median at least 90%", med(R, "T2", 4) >= 0.9,
              f"10,000 mph {pct(med(R, 'T2', 4))}; 160 mph {pct(med(R, 'T2', 1))}; 300 mph {pct(med(R, 'T2', 2))}"))
    c.append(("T3", "category ladder never falls (every county, 1-point tolerance)", ladder(R, "T3", +1) == 1,
              f"{pct(ladder(R, 'T3', +1))} of counties rise steadily"))
    c.append(("T3", "tropical storm median under 10% and Cat 4 median at least 50%", med(R, "T3", 2) < 0.1 and med(R, "T3", 6) >= 0.5,
              f"tropical storm {pct(med(R, 'T3', 2))}, Cat 4 {pct(med(R, 'T3', 6))}"))
    c.append(("T4", "distance ladder never rises (every county, 1-point tolerance)", ladder(R, "T4", -1) == 1,
              f"{pct(ladder(R, 'T4', -1))} of counties fall steadily"))
    c.append(("T4", "500 km and 1,000 km away: median at most 3%", max(med(R, "T4", 8), med(R, "T4", 9)) <= 0.03,
              f"500 km {pct(med(R, 'T4', 8))}, 1,000 km {pct(med(R, 'T4', 9))}"))
    c.append(("T5", "right side worse than left side (median county difference > 0)", paired(R, "T5", 1, 2) > 0,
              f"right minus left {100 * paired(R, 'T5', 1, 2):+.1f} points; side input alone {100 * paired(R, 'T5', 3, 4):+.1f} points"))
    c.append(("T6", "slowest storm at least as bad as the fastest (median)", med(R, "T6", 1) >= med(R, "T6", 5) - TOL,
              f"5 km/h {pct(med(R, 'T6', 1))}, 60 km/h {pct(med(R, 'T6', 5))}; {pct(ladder(R, 'T6', -1))} of counties fall steadily with speed"))
    for a, b, what in ((2, 3, "forested land worse than treeless land"), (4, 5, "outage-prone history worse than reliable history"),
                       (6, 7, "soaked ground at least as bad as dry ground")):
        v = paired(R, "T8", a, b)
        c.append(("T8", what + " (median county difference)", v > 0 if a < 6 else v >= 0, f"{100 * v:+.1f} points"))
    t9 = R[R.test == "T9"].groupby("step").apply(lambda g: (g.pred * g.customers).sum() / g.customers.sum(), include_groups=False)
    c.append(("T9", "Michael 2018: share of all customers out never falls as the wind is scaled up",
              bool((np.diff(t9.loc[[1, 2, 3, 5, 6, 7]].to_numpy()) >= -TOL).all()),
              " -> ".join(f"{pct(v)}" for v in t9.loc[[1, 2, 3, 5, 6, 7]])))
    t10 = R[R.test == "T10"]
    c.append(("T10", "broken inputs: no crash and every answer between 0 and 100%",
              bool(t10.pred.notna().all() and t10.pred.between(0, 1).all()), f"{len(t10)} rows answered"))
    return c


def table(R, test):
    g = R[R.test == test].groupby(["step", "variant"], sort=True)
    t = g.agg(median=("pred", "median"), low=("pred", "min"), high=("pred", "max"), real=("real_similar_median", "first"),
              n_real=("real_similar_n", "first")).reset_index()
    lines = ["| Variant | Median county | Lowest | Highest | Real storms like this (median, pairs) |", "|---|---|---|---|---|"]
    for _, r in t.iterrows():
        real = f"{pct(r.real)} ({int(r.n_real)})" if pd.notna(r.real) else "none in the data"
        lines.append(f"| {r.variant} | {pct(r['median'])} | {pct(r.low)} | {pct(r.high)} | {real} |")
    return "\n".join(lines)


def t9_table(R):
    lines = ["| Variant | Share of all customers out | Customers out | Density-weighted mean |", "|---|---|---|---|"]
    t = R[R.test == "T9"]
    for (step, v), g in t.groupby(["step", "variant"], sort=True):
        lines.append(f"| {v} | {pct((g.pred * g.customers).sum() / g.customers.sum())} | {(g.pred * g.customers).sum():,.0f} | "
                     f"{pct(np.average(g.pred, weights=g.density_per_km2))} |")
    a = t[t.step == 3]
    lines.append(f"| **what really happened** | {pct((a.actual_in_template_storm * a.customers).sum() / a.customers.sum())} | "
                 f"{(a.actual_in_template_storm * a.customers).sum():,.0f} | {pct(np.average(a.actual_in_template_storm, weights=a.density_per_km2))} |")
    return "\n".join(lines)


def t7_line(R):
    full, gust, path, calm = (med(R, "T7", s) for s in (1, 2, 3, 4))
    sh = lambda x: (x - calm) / (full - calm) if full > calm else np.nan
    return (f"Of the full Cat 4 hit ({pct(full)} median) above the calm level ({pct(calm)}), the gust forecast alone gives "
            f"{pct(sh(gust))} and our storm path alone gives {pct(sh(path))}.")


def report(R, C, check, secs, name=""):
    names = R.drop_duplicates("test").set_index("test").test_name
    head = (f"Predictions supplied in {name}; {len(R):,} rows." if name else
            f"Final StormSight outage model, trained without each row's template storm. {len(R):,} rows, {secs:.0f} s. "
            f"Self-check against the saved leave-one-storm-out predictions: largest difference {check:.1e} "
            f"({'passed' if check < 1e-4 else 'FAILED: the model here is not the saved one'}).")
    out = ["# Stress-test results", "", head, "",
           "## Pass / fail", "", "| Test | Check | Result | Numbers |", "|---|---|---|---|"]
    out += [f"| {t} | {w} | {'PASS' if ok else '**FAIL**'} | {n} |" for t, w, ok, n in C]
    out += ["", f"T7 (no pass/fail): {t7_line(R)}", ""]
    for t in names.index:
        out += [f"## {t}: {names[t]}", "", t9_table(R) if t == "T9" else table(R, t), ""]
    (HERE / (f"RESULTS_{Path(name).stem}.md" if name else "RESULTS.md")).write_text("\n".join(out))


Z = (ROOT / "followup/data/Z.txt").read_text().split()

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="?", default=str(HERE / "scenarios.csv"))
    ap.add_argument("--pred", help="CSV with row_id, pred from another model: score it instead of training ours")
    a = ap.parse_args()
    t0 = time.time()
    S = pd.read_csv(a.scenarios, dtype={"fips": str, "template_storm": str})
    if a.pred:
        P = pd.read_csv(a.pred)
        S = S.merge(P[["row_id", "pred"]], on="row_id", how="left", validate="one_to_one")
        assert S.pred.notna().all(), f"{int(S.pred.isna().sum())} rows of the scenario file have no prediction in {a.pred}"
        out, check, name = HERE / f"results_{Path(a.pred).stem}.csv", np.nan, Path(a.pred).name
    else:
        d = pd.read_parquet(ROOT / "followup/data/table.parquet")
        missing = [c for c in [c for c in Z if c not in NHC] + NOW + CHANCE + LAND + G if c not in S]
        assert not missing, f"scenario file lacks model inputs: {missing}"
        print(f"{len(S):,} rows from {Path(a.scenarios).name}; training {len(FOUR) * len(SEEDS)} models per template storm "
              f"({S.template_storm.nunique()} storms)", flush=True)
        check = self_check(d)
        print(f"self-check vs saved predictions: largest difference {check:.1e}", flush=True)
        S["pred"] = predict(d, S, NOW + CHANCE + LAND)
        out, name = HERE / "results.csv", ""
    S.to_csv(out, index=False, float_format="%.6g")
    C = checks(S)
    report(S, C, check, time.time() - t0, name)
    for t, w, ok, n in C:
        print(f"{t:4s} {'PASS' if ok else 'FAIL'}  {w}: {n}")
    print(t7_line(S))
    print(f"done in {time.time() - t0:.0f} s -> {out.name}")
