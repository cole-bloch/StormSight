"""Add test and swap test: Anthony's U-Net storm outlines as inputs of the outage model (PLAN.md sections 6-8).

All variants: best XGBoost + gust fill, per-county 12 h lead ("B 12 h"), leave one storm out over 46 storms, scored
against the headline (FULL) with model_fixes/common.py evaluate().

    Add test    ADD = headline + 11 U-Net inputs; ADD-STATE = headline + 7 storm-state inputs; ADD-placebo
    Swap test   DROP = headline without NHC's 5 "storm right now" inputs; SWAP = DROP + U-Net; SWAP-placebo;
                NOAA-SWAP = DROP + NOAA's own rings (not honest, a yardstick)
    Recovery    (SWAP - DROP) / (FULL - DROP), reported only if FULL - DROP is clearly positive
    Information ADD and SWAP at B 6 h and A 12 h; ADD real-time (no later same-year storms) if ADD is kept
    Extra       ADD-MAP / SWAP-MAP: + the U-Net's ring probability at the county's own pixel (saved maps pred_v4/;
                not in the plan, added afterwards because the maps are on Anthony's machine - exploratory)

    .venv/bin/python unet_features/run.py     -> results/summary.csv, results/pred_<variant>.parquet, results/checks.txt
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import uf  # noqa: E402
from uf import KEY, MAPS, NHC_NOW, NOAA, ROOT, STATE, UNET, features, load  # noqa: E402
from common import S, evaluate, loso_splits, run_split, show  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
MF = ROOT / "model_fixes"
PRED_DIR = ROOT / "data/processed/boundary/pred_v4"
QUOTED = {"L12_pc": (66.51000406819557, 68.09013810723297), "L6_pc": (66.56811644243427, 69.02030395138758),
          "L12": (67.08306936871756, 66.56549900346779)}                  # model_fixes/results/best_short.csv
REF = {"L12_pc": "pred_best_B12", "L6_pc": "pred_best_B6", "L12": "pred_best_A12"}
LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def table(name):
    """Model table with every outline column attached, and the input lists."""
    d, tracks = load(name, table_dir=MF / "data")
    o, fresh = uf.build(d, PRED_DIR)
    new = [c for c in o if c not in d]
    d = pd.concat([d, o[new]], axis=1)
    return d, tracks, features("_pc" in name), o, fresh


def with_placebo(d):
    """The same table with the U-Net columns replaced by the placebo ones."""
    p = d.copy()
    p[UNET] = d[[c + "_pl" for c in UNET]].to_numpy()
    return p


def no_later_siblings():
    """model_fixes/overfit_12h.py no_later_siblings(), copied (that file runs its checks on import)."""
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "year", "landfall_time"])
    st = mt.groupby("storm_id").agg(year=("year", "first"), lf=("landfall_time", "first"))
    out = []
    for h, r in st.sort_index().iterrows():
        drop = set(st[(st.year == r.year) & (st.index != h) & (st.lf > r.lf)].index)
        out.append(([h], sorted(set(st.index) - drop - {h})))
    return out


def fit(d, Z, tracks, tag, splits=None):
    t0 = time.time()
    p = run_split(d, Z, tracks, splits or loso_splits(d.storm_id.unique()))
    p.to_parquet(RES / f"pred_{tag}.parquet", index=False)
    return p, time.time() - t0


def recovery(p_swap, p_drop, p_full, n_boot=1000, seed=0):
    """(SWAP - DROP) / (FULL - DROP) on error removed and hit rate, with a storm-bootstrap 95% range."""
    a = [S.attach(x[KEY + ["y", "pred"]]) for x in (p_swap, p_drop, p_full)]
    a = [a[0]] + [x.set_index(KEY).loc[pd.MultiIndex.from_frame(a[0][KEY])].reset_index() for x in a[1:]]
    y, w, naive = a[0].y.to_numpy(), a[0].pop_density_per_km2.to_numpy(float), S._naive(a[0])
    P = [x.pred.to_numpy() for x in a]
    storms = np.array(sorted(a[0].storm_id.unique()))
    idx = {s: np.flatnonzero(a[0].storm_id.to_numpy() == s) for s in storms}

    def rec(ii):
        k = int((y[ii] > 0.2).sum())
        m = [S._fast(y[ii], p[ii], naive[ii], w[ii], k) for p in P]              # (hit_w, hit_u, removed_w)
        den_h, den_r = m[2][0] - m[1][0], m[2][2] - m[1][2]
        return (100 * (m[0][0] - m[1][0]) / den_h if den_h else np.nan, 100 * (m[0][2] - m[1][2]) / den_r if den_r else np.nan)
    point = rec(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    dr = np.array([rec(np.concatenate([idx[s] for s in rng.choice(storms, len(storms))])) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(dr, [2.5, 97.5], axis=0)
    return dict(recovery_hit=point[0], recovery_hit_lo=lo[0], recovery_hit_hi=hi[0],
                recovery_removed=point[1], recovery_removed_lo=lo[1], recovery_removed_hi=hi[1])


def main():
    t_all = time.time()
    rows = []
    d, tracks, Z, o, fresh = table("L12_pc")
    for line in uf.checks(d, o, fresh):
        say(line)

    # ---- check 1: FULL reproduces the headline
    full, sec = fit(d, Z, tracks, "FULL")
    m = S.metrics(S.attach(full))
    ref_file = MF / "results/pred_best_B12.parquet"
    if ref_file.exists():
        r0 = pd.read_parquet(ref_file)
        diff = np.abs(full.merge(r0, on=KEY, suffixes=("", "_ref")).eval("pred - pred_ref")).max()
        say(f"check 1  FULL vs model_fixes/results/pred_best_B12.parquet: max absolute difference {diff:.2e}")
        assert diff < 1e-9, "FULL does not reproduce pred_best_B12"
    dq = max(abs(m["hit_w"] - QUOTED["L12_pc"][0]), abs(m["removed_w"] - QUOTED["L12_pc"][1]))
    say(f"check 1  FULL: hit {m['hit_w']:.4f}% (random {m['rand_w']:.1f}%), error removed {m['removed_w']:.4f}%; "
        f"quoted in best_short.csv {QUOTED['L12_pc'][0]:.4f}% / {QUOTED['L12_pc'][1]:.4f}%; largest gap {dq:.2e} ({sec:.0f} s per run)")
    if dq >= 0.05:
        say("check 1  NOTE: the tables on this machine were rebuilt from Cole's code (the caches are not in git); the "
            "rebuilt per-county tables differ slightly from his at leads of 24 h and shorter, so FULL is not his 66.5% / "
            "68.1% to the digit. Every comparison below is paired against this FULL.")

    dp = with_placebo(d)
    ZD = [c for c in Z if c not in NHC_NOW]
    assert len(Z) - len(ZD) == 5
    has_maps = all(c in d for c in MAPS) and d[MAPS[0]].notna().any()
    P = {"FULL": full}
    plan = [("ADD", d, Z + UNET), ("ADD-STATE", d, Z + STATE), ("ADD-placebo", dp, Z + UNET),
            ("DROP", d, ZD), ("SWAP", d, ZD + UNET), ("SWAP-placebo", dp, ZD + UNET), ("NOAA-SWAP", d, ZD + NOAA)]
    if has_maps:
        plan += [("ADD-MAP", d, Z + UNET + MAPS), ("SWAP-MAP", d, ZD + UNET + MAPS)]
    for tag, dd, zz in plan:
        P[tag], sec = fit(dd, zz, tracks, tag)

    # ---- check 6: same seed, same predictions
    again = run_split(d, Z + UNET, tracks, loso_splits(d.storm_id.unique()))
    same = float(np.abs(again.pred.to_numpy() - P["ADD"].pred.to_numpy()).max())
    say(f"check 6  ADD run twice: max absolute difference {same:.1e}")
    assert same == 0.0

    def ev(tag, label, test, inputs, ref=full, placebo=None, **more):
        r = evaluate(P[tag], ref, label, placebo=placebo)
        r.update(variant=tag, test=test, table="B 12 h", inputs=inputs, **more)
        rows.append(r)
        say(show(r))
        return r

    say("\n== Add test (B 12 h, vs the headline FULL)")
    rows.append(dict(evaluate(full, full, "FULL (headline)"), variant="FULL", test="reference", table="B 12 h", inputs=len(Z) + 5))
    add = ev("ADD", "ADD: headline + 11 U-Net inputs", "add", len(Z) + 5 + len(UNET), placebo=P["ADD-placebo"])
    ev("ADD-STATE", "ADD-STATE: headline + 7 storm-state inputs", "add", len(Z) + 5 + len(STATE))
    ev("ADD-placebo", "ADD-placebo: another storm's outlines", "add", len(Z) + 5 + len(UNET))
    keep = bool(add["d_removed_w_hi"] >= 0 and add["d_hit_w"] >= -1)
    helps = bool(add["passes"])
    say(f"decision  keep the U-Net inputs (do no harm: upper end of the error-removed range >= 0 and hit not down > 1 pt): "
        f"{'YES' if keep else 'NO'}; 'the U-Net helps' (standard rule with placebo): {'YES' if helps else 'NO'}")

    say("\n== Swap test (B 12 h, vs the headline FULL)")
    drop = ev("DROP", "DROP: headline without NHC's 5 right-now inputs", "swap", len(ZD) + 5)
    gap = evaluate(full, P["DROP"], "FULL vs DROP")                     # is NHC's right-now information needed at all?
    needed = bool(gap["d_removed_w_lo"] > 0)
    say(f"FULL - DROP: error removed {gap['d_removed_w']:+.2f} [{gap['d_removed_w_lo']:+.2f}, {gap['d_removed_w_hi']:+.2f}], "
        f"hit {gap['d_hit_w']:+.2f} [{gap['d_hit_w_lo']:+.2f}, {gap['d_hit_w_hi']:+.2f}] -> "
        f"{'clearly positive: recovery is reported' if needed else 'not clearly positive: NHC right-now inputs were not needed either; recovery is not reported'}")
    for tag, label, n in (("SWAP", "SWAP: DROP + 11 U-Net inputs", len(UNET)), ("SWAP-placebo", "SWAP-placebo", len(UNET)),
                          ("NOAA-SWAP", "NOAA-SWAP: DROP + NOAA's rings (not honest)", len(NOAA))):
        rec = recovery(P[tag], P["DROP"], full)
        r = ev(tag, label, "swap", len(ZD) + 5 + n, placebo=P["SWAP-placebo"] if tag == "SWAP" else None,
               fulldrop_removed=gap["d_removed_w"], fulldrop_lo=gap["d_removed_w_lo"], fulldrop_hi=gap["d_removed_w_hi"],
               recovery_reported=needed, **rec)
        say(f"   recovery of FULL - DROP: error removed {rec['recovery_removed']:.0f}% "
            f"[{rec['recovery_removed_lo']:.0f}, {rec['recovery_removed_hi']:.0f}], hit {rec['recovery_hit']:.0f}%"
            f"{'' if needed else '  (not meaningful: FULL - DROP is not clearly positive)'}")
    for a, b, lab in (("SWAP", "DROP", "SWAP vs DROP"), ("SWAP", "NOAA-SWAP", "SWAP vs NOAA-SWAP"), ("NOAA-SWAP", "DROP", "NOAA-SWAP vs DROP")):
        r = evaluate(P[a], P[b], lab)
        r.update(variant=lab, test="swap, pairwise", table="B 12 h")
        rows.append(r)
        say(show(r))

    if has_maps:
        say("\n== Extra, not in the plan: ring probability at the county's own pixel (saved maps)")
        ev("ADD-MAP", "ADD-MAP: ADD + 3 map inputs", "extra", len(Z) + 5 + len(UNET) + 3)
        ev("SWAP-MAP", "SWAP-MAP: SWAP + 3 map inputs", "extra", len(ZD) + 5 + len(UNET) + 3)

    if keep:
        say("\n== ADD in strict real time (no later same-year storms in training)")
        P["ADD-realtime"], _ = fit(d, Z + UNET, tracks, "ADD-realtime", no_later_siblings())
        P["FULL-realtime"], _ = fit(d, Z, tracks, "FULL-realtime", no_later_siblings())
        r = evaluate(P["ADD-realtime"], P["FULL-realtime"], "ADD real-time vs FULL real-time")
        r.update(variant="ADD-realtime", test="add, real-time", table="B 12 h", inputs=len(Z) + 5 + len(UNET))
        rows.append(r)
        say(show(r))

    say("\n== For information only: B 6 h and A 12 h")
    for name, lab in (("L6_pc", "B 6 h"), ("L12", "A 12 h")):
        try:
            di, ti, Zi, oi, fi = table(name)
        except FileNotFoundError as e:
            say(f"{lab}: skipped ({e})")
            continue
        fu, _ = fit(di, Zi, ti, f"FULL_{name}")
        mi = S.metrics(S.attach(fu))
        say(f"{lab}: FULL hit {mi['hit_w']:.2f}%, error removed {mi['removed_w']:.2f}% (quoted {QUOTED[name][0]:.2f} / {QUOTED[name][1]:.2f}); "
            f"frame at most 6 h old for {100 * fi.mean():.1f}% of pairs")
        ZDi = [c for c in Zi if c not in NHC_NOW]
        for tag, zz in (("ADD", Zi + UNET), ("DROP", ZDi), ("SWAP", ZDi + UNET)):
            p, _ = fit(di, zz, ti, f"{tag}_{name}")
            r = evaluate(p, fu, f"{tag} at {lab}")
            r.update(variant=tag, test="information", table=lab, inputs=len(zz) + 5)
            rows.append(r)
            say(show(r))

    out = pd.DataFrame(rows)
    out["keep_do_no_harm"] = np.where(out.variant.eq("ADD") & out.table.eq("B 12 h"), keep, np.nan)
    first = ["variant", "test", "table", "inputs", "label"]
    out[first + [c for c in out if c not in first]].to_csv(RES / "summary.csv", index=False)
    say(f"\nwrote results/summary.csv ({len(out)} rows) in {time.time() - t_all:.0f} s")
    (RES / "checks.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
