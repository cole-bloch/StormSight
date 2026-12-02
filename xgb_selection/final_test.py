"""Step 5: score the configuration chosen in run_cv.py ONCE on the 2022-2025 test storms.

Each lead's chosen model is trained exactly like Cole's Milestone 2 XGBoost (train <= 2020, early stopping on 2021,
alpha = 2) and compared with that model's saved test predictions. Nothing here feeds back into any choice.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python xgb_selection/final_test.py

Writes xgb_selection/results/: test_results.csv (metrics per lead, old vs new, all storms and without Helene),
test_bootstrap.csv (paired storm bootstrap of new - old), test_per_storm.csv, monotone_check.csv,
test_predictions.parquet (same format as Cole_Milestone_2/test_predictions.parquet).
"""
import json

import numpy as np
import pandas as pd

from common import RES, ROOT, LEADS, SEVERE, asym_loss, fast_auc, fit, load_all, monotone_check, predict, rm

N_BOOT, SEED = 1000, 0
MODEL_NAME = "XGBoost (selected)"


def scores(y, p):
    return dict(**rm.metrics(y, p), loss=float(asym_loss(y, p).mean()))


def main():
    D = load_all()
    dec = json.loads((RES / "decisions.json").read_text())
    old = pd.read_parquet(ROOT / "Cole_Milestone_2/test_predictions.parquet")
    old = old[(old.model == "XGBoost") & (old.alpha == 2)]
    res, boot, per_storm, mono_rows, preds = [], [], [], [], []
    for L in LEADS:
        d, f = D[L], dec[str(L)]["final"]
        cols, mono = f["cols"], f["mono"]
        j = [d["cols"].index(c) for c in cols]
        tr, va, te = (d["split"] == s for s in ("train", "val", "test"))
        X = d["X"][:, j]
        model = fit(X[tr], d["y"][tr], X[va], d["y"][va], cols, mono, n_jobs=4)
        new = predict(model, X[te])
        p = d["pairs"][te][["storm_id", "fips", "name", "year", "y"]].reset_index(drop=True)
        p = p.merge(old[old.lead_h == L][["storm_id", "fips", "yhat"]].rename(columns={"yhat": "old"}),
                    on=["storm_id", "fips"], how="left", validate="one_to_one")
        assert p.old.notna().all() and len(p) == te.sum()
        p["new"] = new
        y = p.y.to_numpy()

        for subset, m in (("all test", np.ones(len(p), bool)), ("no Helene", (p.name != "Helene").to_numpy())):
            for which in ("old", "new"):
                res.append(dict(lead=L, subset=subset, model=which, n_storms=p.storm_id[m].nunique(),
                                n_pairs=int(m.sum()), n_features=len(d["cols"]) if which == "old" else len(cols),
                                mono="none" if which == "old" else mono, **scores(y[m], p[which].to_numpy()[m])))

        for (sid, name), g in p.groupby(["storm_id", "name"]):
            yy = g.y.to_numpy()
            per_storm.append(dict(lead=L, storm_id=sid, name=name, n=len(g),
                                  loss_old=asym_loss(yy, g.old.to_numpy()).mean(),
                                  loss_new=asym_loss(yy, g.new.to_numpy()).mean(),
                                  auc_old=fast_auc(yy >= SEVERE, g.old.to_numpy()),
                                  auc_new=fast_auc(yy >= SEVERE, g.new.to_numpy())))

        # paired storm bootstrap of new - old (pooled loss and severe AUC over the resampled storms' pairs)
        storms = p.storm_id.unique()
        rows_of = {s: np.flatnonzero(p.storm_id.to_numpy() == s) for s in storms}
        lo, ln = asym_loss(y, p.old.to_numpy()), asym_loss(y, p.new.to_numpy())
        rng = np.random.default_rng(SEED)
        dl, da = [], []
        for _ in range(N_BOOT):
            idx = np.concatenate([rows_of[s] for s in rng.choice(storms, len(storms))])
            sev = y[idx] >= SEVERE
            dl.append(ln[idx].mean() - lo[idx].mean())
            da.append(fast_auc(sev, p.new.to_numpy()[idx]) - fast_auc(sev, p.old.to_numpy()[idx]))
        for k, v, point in (("loss", dl, ln.mean() - lo.mean()),
                            ("auc", da, fast_auc(y >= SEVERE, p.new.to_numpy()) - fast_auc(y >= SEVERE, p.old.to_numpy()))):
            v = np.array(v, float)
            boot.append(dict(lead=L, metric=k, new_minus_old=point, ci_lo=np.nanquantile(v, .025),
                             ci_hi=np.nanquantile(v, .975), share_new_better=float(np.nanmean(v < 0 if k == "loss" else v > 0))))

        if mono != "none":
            mono_rows += [dict(lead=L, **r) for r in monotone_check(model, X[va], cols, mono)]
        preds.append(p[["storm_id", "fips", "name", "year", "y"]].assign(model=MODEL_NAME, alpha=2, seed=0, lead_h=L,
                                                                          yhat=p.new))

    res, boot = pd.DataFrame(res), pd.DataFrame(boot)
    res.to_csv(RES / "test_results.csv", index=False)
    boot.to_csv(RES / "test_bootstrap.csv", index=False)
    pd.DataFrame(per_storm).to_csv(RES / "test_per_storm.csv", index=False)
    pd.DataFrame(mono_rows).to_csv(RES / "monotone_check.csv", index=False)
    pd.concat(preds).to_parquet(RES / "test_predictions.parquet", index=False)

    show = res.pivot_table(index=["subset", "lead"], columns="model",
                           values=["loss", "auc", "spearman", "mae", "miss_rate"]).sort_index(ascending=[True, False])
    print("Test 2022-2025, Milestone 2 XGBoost (old) vs selected (new):\n", show.round(4).to_string())
    print("\nPaired storm bootstrap, new - old:\n", boot.round(4).to_string(index=False))
    if mono_rows:
        mc = pd.DataFrame(mono_rows)
        print(f"\nMonotone check: {mc.passed.sum()}/{len(mc)} constrained features pass")
        assert mc.passed.all(), "a monotone constraint is violated"


if __name__ == "__main__":
    main()
