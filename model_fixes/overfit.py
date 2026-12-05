"""Phase 0: is the model overfit? (PLAN.md section 5). Runs at A 36 h and C 3 h.

0a  train vs held-out gap: in-sample score on the training storms (true track) vs the held-out storm predicted with
    its true track (same inputs, never seen) vs the honest held-out score (200 simulated tracks).
0b  leave one season out: all storms of a year held out together (10 folds).
0c  train on <= 2021, test on 2022-2025 (the Milestone 2/3 split) vs LOSO on the same 2022-2025 storms.
0d  shuffle test for version C: obs_S, obs_own, obs_near shuffled among counties within each storm; C's gain over B
    must vanish.
0e  selection optimism: every variant tried in short_lead, pre-set or picked after seeing scores (from saved runs).

    .venv/bin/python model_fixes/overfit.py           -> results/overfit.csv, results/overfit_selection.csv
"""
import sys
import time

import numpy as np
import pandas as pd

from common import (HERE, KEY, SL, S, _nested_one, evaluate, save_rows, features, forward_split, load, loso_nested_from_short_lead,
                    loso_splits, ref, run_C, run_split, season_splits, show)

rows = []
ONLY = set(sys.argv[1:]) or {"0a", "0b", "0c", "0d", "0e"}


def add(check, version, lead, pred, reference, note="", mask=None):
    lab = f"{check} {version}{lead}" + (f" | {note}" if check.startswith("0d") else "")
    r = evaluate(pred, reference, lab, mask=mask)
    r.update(check=check, version=version, lead=lead, note=note)
    rows.append(r)
    print(show(r), flush=True)
    save_rows(rows, "overfit")


def plain(pred):
    d = S.attach(pred[KEY + ["y", "pred"]])
    return S.metrics(d)


t00 = time.time()
dA, trA = load("L36")
dB, trB = load("L3_pc")
ZA, ZB = features(False), features(True)
LA, LB = loso_splits(dA.storm_id.unique()), loso_splits(dB.storm_id.unique())

def sec_0a():
    nb = loso_nested_from_short_lead(3)
    te, tr = LB[0]
    mine = _nested_one(dB, ZB, trB, te, tr, {})
    theirs = nb[nb.split == 0].set_index(KEY).loc[mine.set_index(KEY).index]
    assert np.abs(mine.pred.to_numpy() - theirs.pred.to_numpy()).max() == 0
    print("nested fits identical to short_lead (split 0)", flush=True)
    gap = []
    for version, L in (("A", 36), ("C", 3)):
        if version == "A":
            p_tt, ex = run_split(dA, ZA, trA, LA, truetrack=True, train_err=True)
        else:
            p_tt, _, ex = run_C(3, LB, kw=dict(truetrack=True, train_err=True), B_pred=ref("B", 3),
                                nested=loso_nested_from_short_lead(3), tag=" true track + train error")
        tr_m = [plain(e["train"]) for e in ex]
        m_tr = {k: np.mean([m[k] for m in tr_m]) for k in ("hit_w", "removed_w", "hit_u", "rho", "auc")}
        m_tt, m_ho = plain(p_tt), plain(ref(version, L))
        for what, m in (("training storms, in-sample, true track", m_tr), ("held-out storm, true track", m_tt),
                        ("held-out storm, 200 forecast tracks (honest, = reference)", m_ho)):
            gap.append(dict(check="0a", version=version, lead=L, what=what, **{k: m[k] for k in m_tr}))
            print(f"0a {version}{L} {what}: hit_w {m['hit_w']:.1f} removed_w {m['removed_w']:.1f} rho {m['rho']:.3f}",
                  flush=True)
    pd.DataFrame(gap).to_csv(HERE / "results/overfit_gap.csv", index=False)


def sec_split(check, splitsA, splitsB, note):
    pA = run_split(dA, ZA, trA, splitsA)
    pA.to_parquet(HERE / f"results/pred_{check.split()[0]}_A36.parquet", index=False)
    add(check, "A", 36, pA, ref("A", 36), note)
    pC, _ = run_C(3, splitsB, tag=f" {check}")
    pC.to_parquet(HERE / f"results/pred_{check.split()[0]}_C3.parquet", index=False)
    add(check, "C", 3, pC, ref("C", 3), note)
    add(check, "B", 3, pC.assign(pred=pC.pred_B), ref("B", 3), note + " (version B under the same split)")


def sec_0d():
    pS, _ = run_C(3, LB, B_pred=ref("B", 3), nested=loso_nested_from_short_lead(3), shuffle=0, tag=" shuffled")
    pS.to_parquet(HERE / "results/pred_0d_C3_shuffled.parquet", index=False)
    EL = ref("C", 3).set_index(KEY).eligible
    elig = lambda p: EL.reindex(pd.MultiIndex.from_frame(p[KEY])).fillna(False).to_numpy(bool)
    for sub in ("all pairs", "eligible"):
        for nm, p in (("C with shuffled observed inputs", pS), ("C (real)", ref("C", 3))):
            add("0d shuffle", "C", 3, p, ref("B", 3), f"{nm} vs B, {sub}", mask=elig(p) if sub == "eligible" else None)


if "0a" in ONLY:
    sec_0a()
if "0b" in ONLY:
    sec_split("0b season-out", season_splits(dA), season_splits(dB), "all storms of a year held out together")
if "0c" in ONLY:
    sec_split("0c forward", forward_split(dA), forward_split(dB), "train <= 2021, test 2022-2025; vs LOSO on the same storms")
if "0d" in ONLY:
    sec_0d()
if "0e" not in ONLY:
    sys.exit(0)

# ---------------------------------------------------------------- 0e selection optimism (saved short_lead runs)
P = lambda n: pd.read_parquet(SL / f"results/pred_{n}.parquet")
sel = []
VAR = [  # (variant, reference, lead, how chosen)
    ("C2", "B", "C2 (outages as model inputs) = reported version C", "picked after scores: C1 gave nothing, C2 reported"),
    ("C", "B", "C1 (simple storm-wide update)", "pre-set (PLAN: do first); beta, k fitted inside LOSO"),
    ("C2_m6", "B", "C2 with 6 h passed margin", "sensitivity only; 12 h margin pre-set from the peak-lag check"),
]
for L in (24, 12, 6, 3):
    for v, r, nm, how in VAR:
        e = evaluate(P(f"{v}_L{L}"), P(f"{r}_L{L}"), f"{nm} {L} h vs B")
        sel.append(dict(variant=nm, lead=L, chosen=how, d_hit_w=e["d_hit_w"], d_removed_w=e["d_removed_w"],
                        lo=e["d_removed_w_lo"], hi=e["d_removed_w_hi"]))
for L in (18, 12, 9, 6, 3):
    for v, nm in (("hrhourly", "HRRR hourly runs"), ("hrsynoptic", "HRRR 6-hourly long runs"), ("gefs4", "GEFS four cycles")):
        f = SL / f"results/pred_A_L{L}_{v}.parquet"
        if f.exists():
            e = evaluate(P(f"A_L{L}_{v}"), P(f"A_L{L}"), f"{nm} {L} h vs A")
            sel.append(dict(variant=nm, lead=L, chosen="pre-set keep rule; dropped" if "HRRR" in nm else "pre-set; no effect",
                            d_hit_w=e["d_hit_w"], d_removed_w=e["d_removed_w"], lo=e["d_removed_w_lo"],
                            hi=e["d_removed_w_hi"]))
sel = pd.DataFrame(sel)
sel.to_csv(HERE / "results/overfit_selection.csv", index=False)
print(sel.round(2).to_string(index=False))
print(f"Phase 0 done in {(time.time() - t00) / 60:.1f} min", flush=True)
