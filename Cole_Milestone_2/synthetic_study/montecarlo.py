"""Monte Carlo driver. One task = one seed of one experiment. Per seed:

  1. regenerate the true world (new county map, new storms, new forecast errors, new outages)
  2. resample its storms with replacement (bootstrap); a resampled storm keeps its ORIGINAL id as its group
  3. grouped 5-fold CV by original storm id (all copies of a storm sit in the same fold)
  4. per fold, build every synthetic set from that fold's training storms only, train every model on
     every condition, predict the held-out real storms
  5. score the pooled out-of-fold predictions per condition x model x lead; write one parquet per seed

Checkpointing: results/raw/<exp>_s<seed>_*.parquet. Finished seeds are skipped on restart.

    python montecarlo.py <experiment> <first_seed> <n_seeds> [--workers 8]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "results" / "raw"
sys.path.insert(0, str(HERE))

import augment as A          # noqa: E402
import evaluate as E         # noqa: E402
import generate as g         # noqa: E402

N_FOLDS = 5
FRAG = {"base": {}, "flat": {"slope_mult": 0.7}, "steep": {"slope_mult": 1.3}}

# Experiments. 'ratios' is the sweep for every synthetic method; 'gru' says whether the GRU runs on this seed.
EXPERIMENTS = {
    "main":     dict(n_storms=46, ratios=A.RATIOS, methods=A.METHODS, misspec_ratios=[1, 5], models=["ridge", "xgb"]),
    "main_gru": dict(n_storms=46, ratios=[1, 5], methods=A.METHODS, misspec_ratios=[], models=["gru"]),
    "scarce15": dict(n_storms=15, ratios=[1, 5], methods=A.METHODS, misspec_ratios=[], models=["ridge", "xgb"]),
    "scarce30": dict(n_storms=30, ratios=[1, 5], methods=A.METHODS, misspec_ratios=[], models=["ridge", "xgb"]),
}
SEED_OFFSET = {"main": 0, "main_gru": 0, "scarce15": 50_000, "scarce30": 60_000}


def conditions(cfg):
    out = [("baseline", "-", 0.0), ("baseline_long", "-", 0.0)]
    for m in cfg["methods"]:
        out += [(m, "base", r) for r in cfg["ratios"]]
    for v in ("flat", "steep"):
        out += [("physics", v, r) for r in cfg["misspec_ratios"]]
    return out


def bootstrap_table(world, rng):
    U, ns = world["units"], len(world["storms"])
    draw = rng.integers(ns, size=ns)
    idx, inst = [], []
    for j, s in enumerate(draw):
        ii = np.where(U["storm"] == s)[0]
        idx.append(ii); inst.append(np.full(len(ii), j))
    idx, inst = np.concatenate(idx), np.concatenate(inst)
    R = {k: U[k][idx] for k in ("X", "Z", "y", "ey", "storm", "county")}
    R["instance"] = inst
    return R, draw


def make_folds(groups, rng, k=N_FOLDS):
    uniq = rng.permutation(np.unique(groups))
    fold_of = {s: i % k for i, s in enumerate(uniq)}
    f = np.array([fold_of[s] for s in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


def synth(method, world, R, tr, fold, seed, pool, rec_labels, n):
    """Deterministic synthetic set for (seed, fold, method) of size n (prefix of the largest set)."""
    rng = np.random.default_rng([seed, fold, A.METHODS.index(method) if method in A.METHODS else 99])
    X, Z, y = R["X"][tr], R["Z"][tr], R["y"][tr]
    if method in ("perturb", "redraw"):
        # training storms with their bootstrap multiplicity: one entry per training instance
        inst = np.unique(R["instance"][tr])
        storms = [int(R["storm"][tr][R["instance"][tr] == i][0]) for i in inst]
        return A.reforecast(world, storms, n, rng, centre="forecast" if method == "perturb" else "truth")
    if method == "copula":
        return A.copula(X, Z, y, n, rng)
    if method == "smote":
        return A.smote(X, Z, y, n, rng, R["storm"][tr])
    if method == "physics":
        return {"X": pool["X"][:n], "Z": pool["Z"][:n], "y": pool["y_phys_" + rec_labels][:n], "src": pool["storm"][:n] + 2_000_000}
    if method == "recycled":
        return {"X": pool["X"][:n], "Z": pool["Z"][:n], "y": rec_labels[:n], "src": pool["storm"][:n] + 2_000_000}
    raise ValueError(method)


def fidelity(real, syn, rng, seed):
    """KS per feature, correlation-matrix distance, and real-vs-synthetic discriminator AUC.
    The discriminator is cross-fitted BY STORM GROUP (real storm id / synthetic source storm): storm-constant
    features such as forecast R34 are fingerprints, and a random split lets the classifier memorise them."""
    import xgboost as xgb
    from scipy.stats import ks_2samp
    from sklearn.metrics import roc_auc_score
    Dr, Ds = A.flat(real["X"], real["Z"], real["y"]), A.flat(syn["X"], syn["Z"], syn["y"])
    ks = np.array([ks_2samp(Dr[:, j], Ds[:, j]).statistic for j in range(Dr.shape[1])])
    Cr, Cs = np.corrcoef(Dr, rowvar=False), np.corrcoef(Ds, rowvar=False)
    Cr, Cs = np.nan_to_num(Cr), np.nan_to_num(Cs)
    cdist = np.linalg.norm(Cr - Cs) / np.linalg.norm(Cr)
    m = min(len(Dr), len(Ds), 3000)
    ia, ib = rng.choice(len(Dr), m, replace=False), rng.choice(len(Ds), m, replace=False)
    Xd, yd = np.vstack([Dr[ia], Ds[ib]]), np.r_[np.zeros(m), np.ones(m)]
    grp = np.r_[real["storm"][ia], syn["src"][ib]]
    ug = rng.permutation(np.unique(grp))
    side = np.isin(grp, ug[: len(ug) // 2])
    aucs = []
    for tri, tei in ((np.where(side)[0], np.where(~side)[0]), (np.where(~side)[0], np.where(side)[0])):
        if len(np.unique(yd[tri])) < 2 or len(np.unique(yd[tei])) < 2:
            continue
        c = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, tree_method="hist", n_jobs=1,
                              random_state=seed).fit(Xd[tri], yd[tri])
        aucs.append(roc_auc_score(yd[tei], c.predict_proba(Xd[tei])[:, 1]))
    # primary: propensity-score discriminator (logistic regression on quadratic features, random split).
    # It cannot memorise exact storm-constant values, so it measures distributional (not identity) differences.
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    Q = PolynomialFeatures(2, include_bias=False).fit_transform(StandardScaler().fit_transform(Xd))
    Q = np.clip(Q, -50, 50)
    pr = rng.permutation(len(yd)); h = len(yd) // 2
    lr_auc = []
    for tri, tei in ((pr[:h], pr[h:]), (pr[h:], pr[:h])):
        c = LogisticRegression(C=0.1, max_iter=300).fit(Q[tri], yd[tri])
        lr_auc.append(roc_auc_score(yd[tei], c.predict_proba(Q[tei])[:, 1]))
    return {"ks_mean": float(ks.mean()), "disc_auc_n_splits": len(aucs), "prop_auc": float(np.mean(lr_auc)), "ks_max": float(ks.max()), "ks_y": float(ks[-1]),
            "corr_dist": float(cdist), "disc_auc_grouped_xgb": float(np.mean(aucs)) if aucs else np.nan}


def run_seed(exp, seed, smoke=False):
    cfg = EXPERIMENTS[exp.replace("smoke_", "")]
    tag = f"{exp}_s{seed:04d}"
    if (RAW / f"{tag}_metrics.parquet").exists():
        return tag, "skip", 0.0
    t0 = time.time()
    wseed = seed + SEED_OFFSET[exp.replace("smoke_", "")]
    world = g.make_world(wseed, cfg["n_storms"])
    rng = np.random.default_rng(wseed + 777)
    R, draw = bootstrap_table(world, rng)
    n_real = len(R["y"])
    folds = make_folds(R["storm"], rng)
    E.check_folds(R["storm"], folds)
    conds = conditions(cfg)
    rmax = max(cfg["ratios"] + cfg["misspec_ratios"])
    pool = g.synthetic_storm_pool(world, int(rmax * n_real) + 10, np.random.default_rng(wseed + 999), FRAG)
    models = cfg["models"]
    preds = {(c, m): np.full((n_real, 3), np.nan) for c in conds for m in models}
    n_syn = {c: [] for c in conds}
    fid_rows, checks = [], []

    tab_models = [m for m in models if m != "gru"]
    # recycled labels need xgboost: compute them for every fold BEFORE torch can be imported
    rec_cache = {k: A.recycled_labels(pool, R["X"][tr], R["Z"][tr], R["y"][tr], np.random.default_rng([wseed, k, 7]), wseed)
                 for k, (tr, te) in enumerate(folds)}
    for phase in (["tab"] if tab_models else []) + (["gru"] if "gru" in models else []):
        for k, (tr, te) in enumerate(folds):
            E.check_test_is_real(te, n_real)
            trd = {"X": R["X"][tr], "Z": R["Z"][tr], "y": R["y"][tr], "storm": R["storm"][tr]}
            ted = {"X": R["X"][te], "Z": R["Z"][te]}
            n_tr = len(tr)
            full = {}
            for meth in cfg["methods"]:
                full[meth] = synth(meth, world, R, tr, k, wseed, pool,
                                   rec_cache[k] if meth == "recycled" else "base", int(rmax * n_tr))
            for v in ("flat", "steep"):
                if cfg["misspec_ratios"]:
                    full["physics_" + v] = synth("physics", world, R, tr, k, wseed, pool, v, int(rmax * n_tr))
            if phase == "tab" and k == 0:
                for meth, S in full.items():
                    sub = A._take(S, n_tr)
                    fid_rows.append({"method": meth, **fidelity(trd, sub, np.random.default_rng([wseed, 5]), wseed)})
            # leakage: synthetic units are separate arrays; the test set is only ever R[te]. Record sizes.
            checks.append({"fold": k, "n_train": n_tr, "n_test": len(te),
                           "train_storms": len(set(R["storm"][tr])), "test_storms": len(set(R["storm"][te])),
                           "overlap": len(set(R["storm"][tr]) & set(R["storm"][te]))})
            for c in conds:
                meth, var, ratio = c
                if meth == "baseline":
                    syn, mode = None, "none"
                elif meth == "baseline_long":          # real only, same compute as pretrain + fine-tune
                    syn, mode = None, "long"
                else:
                    key = meth if var == "base" else f"physics_{var}"
                    syn = A._take(full[key], int(round(ratio * n_tr)))
                    mode = "pretrain" if meth in A.PRETRAIN else "augment"
                if phase == "tab":
                    n_syn[c].append(0 if syn is None else len(syn["y"]))
                import models as M
                for m in (tab_models if phase == "tab" else ["gru"]):
                    preds[(c, m)][te] = M.FIT[m](trd, syn, mode, ted, wseed * 10 + k)
                if phase == "gru" and not tab_models:
                    n_syn[c].append(0 if syn is None else len(syn["y"]))

    # ------------------------------------------------------------------ scoring
    rows, srows, rrows = [], [], []
    for (c, m), P in preds.items():
        meth, var, ratio = c
        ns = float(np.mean(n_syn[c])) if n_syn[c] else 0.0
        for j, L in enumerate(g.EVAL_LEADS):
            met, per, rel = E.metrics(R["y"], P[:, j], R["instance"], R["ey"])
            key = dict(exp=exp, seed=seed, n_storms=cfg["n_storms"], method=meth, variant=var, ratio=ratio,
                       model=m, lead=L)
            rows.append({**key, **met, "n_real_units": n_real, "n_unique_storms": len(np.unique(draw)),
                         "n_syn_per_fold": ns, "syn_to_real": ns / (n_real * (N_FOLDS - 1) / N_FOLDS)})
            per["orig_storm"] = draw[per.storm.to_numpy()]
            srows.append(per.assign(**key))
            rrows.append(rel.assign(**key))
    pd.DataFrame(rows).to_parquet(RAW / f"{tag}_metrics.tmp.parquet", index=False)
    pd.concat(srows).to_parquet(RAW / f"{tag}_storms.parquet", index=False)
    pd.concat(rrows).to_parquet(RAW / f"{tag}_reliability.parquet", index=False)
    if fid_rows:
        pd.DataFrame(fid_rows).assign(exp=exp, seed=seed).to_parquet(RAW / f"{tag}_fidelity.parquet", index=False)
    pd.DataFrame(checks).assign(exp=exp, seed=seed).to_parquet(RAW / f"{tag}_checks.parquet", index=False)
    os.replace(RAW / f"{tag}_metrics.tmp.parquet", RAW / f"{tag}_metrics.parquet")   # atomic "done" marker
    return tag, "ok", time.time() - t0


def _task(args):
    exp, seed = args
    try:
        return run_seed(exp, seed)
    except Exception:
        return f"{exp}_s{seed:04d}", "ERROR\n" + traceback.format_exc(), 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("first", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    tasks = [(a.exp, s) for s in range(a.first, a.first + a.n)]
    log = open(HERE / "results" / "progress.log", "a")
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
        for i, (tag, status, dt) in enumerate(pool.imap_unordered(_task, tasks), 1):
            el = time.time() - t0
            eta = el / i * (len(tasks) - i)
            msg = f"{time.strftime('%H:%M:%S')} {tag} {status} {dt:.0f}s  [{i}/{len(tasks)}] elapsed {el/60:.1f}m eta {eta/60:.1f}m"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()


if __name__ == "__main__":
    main()
