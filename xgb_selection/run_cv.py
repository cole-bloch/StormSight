"""Steps 1-4 of the XGBoost improvement study, all on 2016-2021 storms only (leave-one-storm-out CV).

    1. baseline: all 63 features, no constraints
    2. redundancy: one feature per near-duplicate cluster (|Spearman| >= 0.8) vs all features
    3. physics rules: monotone constraints, variants A (forecast wind, distance) and B (A + NHC wind probabilities + rain)
    4. forward selection and backward elimination over 11 feature groups

Decisions are made per lead with Cole's alpha = 2 loss averaged per held-out storm and a one-standard-error rule
(paired over storms; the simpler option wins unless the other is better by more than 1 SE). A change is never adopted
if it lowers out-of-fold severe AUC by more than 0.01. The 2022-2025 test storms are not used here.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/run_cv.py

Writes xgb_selection/results/: cv_cache_summary.csv, cv_per_storm.csv (every configuration), cv_trace.csv (which
configuration was tried at which step), redundancy_clusters.csv, decisions.json; and xgb_selection/run_cv.log.
"""
import json
import time

import numpy as np
import pandas as pd

from common import (GROUPS, HERE, LEADS, MONOTONE, RES, Runner, auc_ok, load_all, paired, redundancy_clusters,
                    within_1se)

LOG = HERE / "run_cv.log"
T0 = time.time()


def log(msg=""):
    line = f"[{(time.time() - T0) / 60:5.1f} min] {msg}" if msg else ""
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def describe(a, b):
    """'a vs b' in words: loss difference, SE, storms where a wins."""
    mean, se, wins, n = paired(a, b)
    return dict(diff=mean, se=se, wins=wins, n_storms=n, auc_a=a["auc_oof"], auc_b=b["auc_oof"]), \
        f"loss {a['loss_mean']:.5f} vs {b['loss_mean']:.5f} (diff {mean:+.5f}, SE {se:.5f}, better on {wins}/{n} storms), " \
        f"AUC {a['auc_oof']:.3f} vs {b['auc_oof']:.3f}"


def cols_of(groups, gcols):
    return [c for g in groups for c in gcols[g]]


def path_pick(path, ref):
    """Smallest configuration on a selection path within 1 SE of the path's best, passing the AUC guard vs ref."""
    best = min(path, key=lambda p: p["res"]["loss_mean"])
    ok = [p for p in path if within_1se(p["res"], best["res"]) and auc_ok(p["res"], ref)]
    return min(ok, key=lambda p: (len(p["cols"]), p["res"]["loss_mean"])) if ok else None


def main():
    LOG.write_text("")
    log("XGBoost improvement study, steps 1-4 (2016-2021 storms only, leave-one-storm-out)")
    D = load_all()
    R = Runner(D, log)
    for L in LEADS:
        log(f"  lead {L:2d} h: {len(R.folds[L])} CV storms, {R.pool_rows[L].sum()} county-storm pairs")
    trace, dec = [], {L: {} for L in LEADS}

    def tried(L, step, label, res):
        trace.append(dict(lead=L, step=step, label=label, key=res["key"]))

    # ---------------------------------------------------------------- step 1: baseline
    log("\nStep 1: baseline (all features, no constraints)")
    full = {L: list(D[L]["cols"]) for L in LEADS}
    base = dict(zip(LEADS, R.run([(L, full[L], "none") for L in LEADS])))
    for L in LEADS:
        tried(L, "1 baseline", "all 63 features", base[L])
        dec[L]["baseline"] = dict(loss=base[L]["loss_mean"], auc=base[L]["auc_oof"], spearman=base[L]["spearman_oof"])
        log(f"  {L:2d} h: loss {base[L]['loss_mean']:.5f}, AUC {base[L]['auc_oof']:.3f}, "
            f"Spearman {base[L]['spearman_oof']:.3f}")

    # ---------------------------------------------------------------- step 2: redundancy
    log("\nStep 2: drop near-duplicate features (keep one per |Spearman| >= 0.8 cluster)")
    reduced, tables = {}, []
    for L in LEADS:
        reduced[L], t = redundancy_clusters(D[L])
        tables.append(t.assign(lead=L))
    pd.concat(tables).to_csv(RES / "redundancy_clusters.csv", index=False)
    red = dict(zip(LEADS, R.run([(L, reduced[L], "none") for L in LEADS])))
    chosen, cur = {}, {}
    for L in LEADS:
        tried(L, "2 redundancy", f"{len(reduced[L])} features (one per cluster)", red[L])
        stats, txt = describe(red[L], base[L])
        adopt = within_1se(red[L], base[L]) and auc_ok(red[L], base[L])
        chosen[L], cur[L] = (reduced[L], red[L]) if adopt else (full[L], base[L])
        dropped = sorted(set(full[L]) - set(reduced[L]))
        dec[L]["redundancy"] = dict(adopted=adopt, n_features=len(reduced[L]), dropped=dropped, **stats)
        log(f"  {L:2d} h: reduced ({len(reduced[L])}) vs full: {txt} -> {'ADOPT' if adopt else 'keep all'}")

    # ---------------------------------------------------------------- step 3: physics rules
    log("\nStep 3: physics rules (monotone constraints)")
    res3 = R.run([(L, chosen[L], m) for L in LEADS for m in ("A", "B")])
    mono = {}
    for i, L in enumerate(LEADS):
        a, b = res3[2 * i], res3[2 * i + 1]
        tried(L, "3 physics rules", "variant A: forecast wind + distance", a)
        tried(L, "3 physics rules", "variant B: A + NHC wind probabilities + rain", b)
        better, name = (a, "A") if a["loss_mean"] <= b["loss_mean"] else (b, "B")
        stats, txt = describe(better, cur[L])
        adopt = within_1se(better, cur[L]) and auc_ok(better, cur[L])
        mono[L] = name if adopt else "none"
        if adopt:
            cur[L] = better
        dec[L]["physics_rules"] = dict(adopted=adopt, variant=name, loss_A=a["loss_mean"], loss_B=b["loss_mean"],
                                       **stats)
        log(f"  {L:2d} h: variant A loss {a['loss_mean']:.5f}, B {b['loss_mean']:.5f}; best ({name}) vs unconstrained: "
            f"{txt} -> {'ADOPT ' + name if adopt else 'no constraints'}")

    # ---------------------------------------------------------------- step 4: group selection
    log("\nStep 4: forward selection and backward elimination over feature groups")
    gcols = {L: {g: [c for c in cs if c in chosen[L]] for g, cs in GROUPS.items()} for L in LEADS}
    gcols = {L: {g: cs for g, cs in gc.items() if cs} for L, gc in gcols.items()}
    step3 = dict(cur)
    fwd = {L: [] for L in LEADS}
    cur_g = {L: [] for L in LEADS}
    n_steps = max(len(gcols[L]) for L in LEADS)
    for k in range(1, n_steps + 1):
        jobs, meta = [], []
        for L in LEADS:
            for g in gcols[L]:
                if g not in cur_g[L]:
                    gs = cur_g[L] + [g]
                    jobs.append((L, cols_of(gs, gcols[L]), mono[L]))
                    meta.append((L, gs))
        if not jobs:
            break
        log(f"  forward step {k}: {len(jobs)} configurations")
        out = R.run(jobs)
        for L in LEADS:
            cand = [(gs, r) for (l, gs), r in zip(meta, out) if l == L]
            if not cand:
                continue
            gs, r = min(cand, key=lambda x: x[1]["loss_mean"])
            for g2, r2 in cand:
                tried(L, f"4 forward {k}", " + ".join(g2), r2)
            cur_g[L] = gs
            fwd[L].append(dict(groups=gs, cols=cols_of(gs, gcols[L]), res=r))
            log(f"    {L:2d} h: + {gs[-1]:<22} loss {r['loss_mean']:.5f}  AUC {r['auc_oof']:.3f}")

    bwd = {L: [dict(groups=list(gcols[L]), cols=cols_of(gcols[L], gcols[L]), res=step3[L])] for L in LEADS}
    cur_g = {L: list(gcols[L]) for L in LEADS}
    for k in range(1, n_steps):
        jobs, meta = [], []
        for L in LEADS:
            if len(cur_g[L]) <= 1:
                continue
            for g in cur_g[L]:
                gs = [x for x in cur_g[L] if x != g]
                jobs.append((L, cols_of(gs, gcols[L]), mono[L]))
                meta.append((L, gs, g))
        if not jobs:
            break
        log(f"  backward step {k}: {len(jobs)} configurations")
        out = R.run(jobs)
        for L in LEADS:
            cand = [(gs, g, r) for (l, gs, g), r in zip(meta, out) if l == L]
            if not cand:
                continue
            gs, g, r = min(cand, key=lambda x: x[2]["loss_mean"])
            for g2, gd, r2 in cand:
                tried(L, f"4 backward {k}", "drop " + gd, r2)
            cur_g[L] = gs
            bwd[L].append(dict(groups=gs, cols=cols_of(gs, gcols[L]), res=r))
            log(f"    {L:2d} h: - {g:<22} loss {r['loss_mean']:.5f}  AUC {r['auc_oof']:.3f}")

    # ---------------------------------------------------------------- final choice per lead
    log("\nChoice per lead (simplest within 1 SE of the best; AUC guard vs the step-3 model)")
    final = {}
    for L in LEADS:
        all_groups = dict(groups=list(gcols[L]), cols=cols_of(gcols[L], gcols[L]), res=step3[L], name="all groups")
        fp, bp = path_pick(fwd[L], step3[L]), path_pick(bwd[L], step3[L])
        cands = [all_groups] + [dict(p, name=n) for p, n in ((fp, "forward pick"), (bp, "backward pick")) if p]
        best = min(cands, key=lambda p: p["res"]["loss_mean"])
        ok = [p for p in cands if within_1se(p["res"], best["res"]) and auc_ok(p["res"], step3[L])]
        pick = min(ok, key=lambda p: (len(p["cols"]), p["res"]["loss_mean"]))
        final[L] = pick
        stats, txt = describe(pick["res"], base[L])
        dec[L]["selection"] = dict(
            forward_path=[dict(groups=p["groups"], loss=p["res"]["loss_mean"], auc=p["res"]["auc_oof"]) for p in fwd[L]],
            backward_path=[dict(groups=p["groups"], loss=p["res"]["loss_mean"], auc=p["res"]["auc_oof"]) for p in bwd[L]],
            forward_pick=fp["groups"] if fp else None, backward_pick=bp["groups"] if bp else None,
            chosen=pick["name"])
        dec[L]["final"] = dict(cols=pick["cols"], groups=pick["groups"], mono=mono[L], n_features=len(pick["cols"]),
                               key=pick["res"]["key"], loss=pick["res"]["loss_mean"], auc=pick["res"]["auc_oof"],
                               spearman=pick["res"]["spearman_oof"], vs_baseline=stats)
        omitted = [g for g in gcols[L] if g not in pick["groups"]]
        log(f"  {L:2d} h: {pick['name']}, {len(pick['cols'])} features, rules {mono[L]}, "
            f"groups left out: {', '.join(omitted) or 'none'}")
        log(f"        vs baseline: {txt}")

    tr = pd.DataFrame(trace)
    summ = pd.read_csv(RES / "cv_cache_summary.csv")
    tr.merge(summ.drop(columns=["lead"]), on="key", how="left").to_csv(RES / "cv_trace.csv", index=False)
    (RES / "decisions.json").write_text(json.dumps({str(L): dec[L] for L in LEADS}, indent=1, default=float))
    R.close()
    log(f"\nDone. {len(summ)} configurations in the cache. Next: final_test.py")


if __name__ == "__main__":
    main()
