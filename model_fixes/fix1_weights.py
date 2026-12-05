"""Fix 1: train with population-density weights (PLAN.md section 6, fix 1).

sample_weight = pop_density_per_km2 ** p, normalised to mean 1; candidates fixed in advance p = 0 (today), 0.5, 1.
p is chosen per held-out storm h by LOSO over the other 45 storms (single forecast track for speed, criterion =
density-weighted mean absolute error of those inner predictions). The model that excludes {h, s} is the same for
outer h / inner s and outer s / inner h, so one fit per storm pair and p serves both.

Run at A 36 h, A 3 h, B 3 h (own selection each) and C 3 h (uses B 3 h's choice; its B inputs and nested surprise
predictions are recomputed with the same p).

    .venv/bin/python model_fixes/fix1_weights.py      -> results/fix1.csv, results/fix1_choice.csv, pred_fix1_*.parquet
"""
import itertools
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import (HERE, KEY, evaluate, features, load, loso_nested_from_short_lead, loso_splits, ref, run_C,
                    run_split, save_rows, show, xfold)

PS = [0.0, 0.5, 1.0]


def _pair(d, Z, tracks, a, b, storms):
    out = []
    for p in PS:
        r = xfold(d, Z, tracks, [a, b], [s for s in storms if s not in (a, b)], wpow=p, single=True)
        out.append(r.assign(p=p, excl=f"{a}|{b}"))
    return pd.concat(out, ignore_index=True)


def choose(d, Z, tracks):
    storms = sorted(d.storm_id.unique())
    t0 = time.time()
    res = Parallel(n_jobs=8, batch_size=4)(delayed(_pair)(d, Z, tracks, a, b, storms)
                                           for a, b in itertools.combinations(storms, 2))
    pp = pd.concat(res, ignore_index=True)
    w = d.set_index(KEY).pop_density_per_km2
    pp["w"] = w.reindex(pd.MultiIndex.from_frame(pp[KEY])).to_numpy()
    pp["ae"] = (pp.pred - pp.y).abs() * pp.w
    pa, pb = pp.excl.str.split("|", expand=True).T.values
    pp["other"] = np.where(pp.storm_id == pa, pb, pa)          # the outer (held-out) storm of this inner prediction
    agg = pp.groupby(["other", "p"]).agg(ae=("ae", "sum"), w=("w", "sum"))
    loss = (agg.ae / agg.w).unstack("p")
    choice = loss.idxmin(axis=1).rename("p")
    print(f"  inner selection: {len(pp.excl.unique())} storm pairs x {len(PS)} p, {time.time() - t0:.0f} s", flush=True)
    return choice, loss


def main():
    rows, choices, preds = [], [], {}
    for v, L, name in (("A", 36, "L36"), ("A", 3, "L3"), ("B", 3, "L3_pc")):
        d, tracks = load(name)
        Z = features(v == "B")
        splits = loso_splits(d.storm_id.unique())
        per_p = {0.0: ref(v, L)}
        for p in PS[1:]:
            per_p[p] = run_split(d, Z, tracks, splits, wpow=p)
            per_p[p].to_parquet(HERE / f"results/pred_fix1_{v}{L}_p{p}.parquet", index=False)
        choice, loss = choose(d, Z, tracks)
        choices.append(loss.assign(chosen=choice, point=f"{v}{L}").reset_index())
        sel = pd.concat([per_p[choice[h]][per_p[choice[h]].storm_id == h] for h in sorted(choice.index)],
                        ignore_index=True)
        sel.to_parquet(HERE / f"results/pred_fix1_{v}{L}_selected.parquet", index=False)
        preds[(v, L)] = (per_p, choice)
        for p in PS[1:]:
            rows.append(evaluate(per_p[p], ref(v, L), f"{v} {L} h, p={p} (information only)"))
            print(show(rows[-1]), flush=True)
        rows.append(evaluate(sel, ref(v, L), f"{v} {L} h, p chosen by nested LOSO ({choice.value_counts().to_dict()})"))
        print(show(rows[-1]), flush=True)
        save_rows(rows, "fix1")
        pd.concat(choices).to_csv(HERE / "results/fix1_choice.csv", index=False)

    # C 3 h: one full version-C run per p (B inputs and nested surprise with the same p), then each storm takes the
    # run of B 3 h's choice for it
    per_pB, choiceB = preds[("B", 3)]
    d, _ = load("L3_pc")
    splits = loso_splits(d.storm_id.unique())
    perC = {0.0: ref("C", 3)}
    for p in PS[1:]:
        perC[p], _ = run_C(3, splits, kw=dict(wpow=p), B_pred=per_pB[p], tag=f" p={p}")
        perC[p].to_parquet(HERE / f"results/pred_fix1_C3_p{p}.parquet", index=False)
        rows.append(evaluate(perC[p], ref("C", 3), f"C 3 h, p={p} (information only)"))
        print(show(rows[-1]), flush=True)
    sel = pd.concat([perC[choiceB[h]][perC[choiceB[h]].storm_id == h] for h in sorted(choiceB.index)], ignore_index=True)
    sel.to_parquet(HERE / "results/pred_fix1_C3_selected.parquet", index=False)
    rows.append(evaluate(sel, ref("C", 3), f"C 3 h, p chosen by nested LOSO (B 3 h choice)"))
    print(show(rows[-1]), flush=True)
    save_rows(rows, "fix1")


if __name__ == "__main__":
    main()
