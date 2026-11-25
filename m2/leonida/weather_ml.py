"""Machine-learned Leonida weather log.
1. Zero-shot CLIP labels vs the hand labels (a second, automatic rater).
2. A linear probe on CLIP embeddings trained on the 282 hand labels, tested across videos, vs a colour-only baseline.
3. The probe labels all 8,456 frames (one per 10 s): a dense weather log.
4. Generative null: is Leonida sunnier than Miami once weather persistence is respected? Windows resampled from the real
   Miami record, and a two-state Markov-chain weather generator fit to Miami.
Usage: python weather_ml.py <clip_frames.npz> <miami.json> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.linalg import fractional_matrix_power
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, balanced_accuracy_score, accuracy_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Z, OUT = np.load(sys.argv[1]), Path(sys.argv[3])
HERE = Path(__file__).parent
rng = np.random.default_rng(0)
E, vid, t = Z["emb"], Z["video"], Z["t"]
log = pd.read_csv(HERE / "leonida_weather_log.csv")
log["row"] = [int(np.flatnonzero(vid == v)[np.argmin(np.abs(t[vid == v] - ts))]) for v, ts in zip(log.video, log.t_s)]
res = {"n_hand": len(log), "n_frames": int(len(E))}

# ---- 1. zero-shot
C6 = list("INCORF")
score = np.column_stack([(E @ Z[f"text_{c}"].T).max(1) for c in C6])
zs = np.array(C6)[score.argmax(1)]
h6, z6 = log.code.to_numpy(), zs[log.row]
coarse = lambda a: np.where(np.isin(a, list("ORF")), "X", a)          # noqa: E731  X = overcast, storm or fog
res["zero_shot"] = {"accuracy_6": float(accuracy_score(h6, z6)), "kappa_6": float(cohen_kappa_score(h6, z6)),
                    "accuracy_4": float(accuracy_score(coarse(h6), coarse(z6))), "kappa_4": float(cohen_kappa_score(coarse(h6), coarse(z6))),
                    "confusion_4": pd.crosstab(coarse(h6), coarse(z6)).to_dict()}

# ---- 2. linear probe (4 classes), leave-one-video-out and grouped 5-fold; colour-only baseline
y, X, Xc = coarse(h6), E[log.row], Z["col"][log.row]
probe = lambda: LogisticRegression(C=10, max_iter=3000, class_weight="balanced")     # noqa: E731
base = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))   # noqa: E731
blocks = (log.video + "_" + (log.t_s // 1800).astype(str)).to_numpy()
ev = {}
for name, mk, F in (("clip_probe", probe, X), ("colour_baseline", base, Xc)):
    lovo = np.empty(len(y), object)
    for v in log.video.unique():
        te = (log.video == v).to_numpy()
        lovo[te] = mk().fit(F[~te], y[~te]).predict(F[te])
    cv = cross_val_predict(mk(), F, y, groups=blocks, cv=GroupKFold(5))
    ev[name] = {"lovo_accuracy": float(accuracy_score(y, lovo)), "lovo_balanced_accuracy": float(balanced_accuracy_score(y, lovo)),
                "lovo_kappa": float(cohen_kappa_score(y, lovo)), "cv5_accuracy": float(accuracy_score(y, cv)),
                "cv5_kappa": float(cohen_kappa_score(y, cv))}
    if name == "clip_probe":
        ev[name]["lovo_confusion"] = pd.crosstab(y, lovo).to_dict()
        day = np.isin(y, ["C", "X"])
        ev[name]["clear_share_hand"] = float((y[day] == "C").mean())
        ev[name]["clear_share_lovo_pred"] = float((lovo[np.isin(lovo, ["C", "X"])] == "C").mean())
res["probe"] = ev

# ---- 3. dense log
clf = probe().fit(X, y)
pr = clf.predict_proba(E); pred = clf.classes_[pr.argmax(1)]; conf = pr.max(1)
dense = pd.DataFrame({"video": vid, "t_s": t.round(1), "pred": pred, "conf": conf.round(3), "zero_shot": zs})
dense.to_csv(OUT / "leonida_weather_dense.csv", index=False)
dd = dense[dense.pred.isin(["C", "X"])]
res["dense"] = {"class_share": dense.pred.value_counts(normalize=True).round(4).to_dict(), "n_daylight": int(len(dd)),
                "clear_share": float((dd.pred == "C").mean()),
                "clear_share_confident": float((dd[dd.conf >= 0.8].pred == "C").mean()), "n_confident": int((dd.conf >= 0.8).sum()),
                "clear_share_by_video": dd.groupby("video").pred.apply(lambda s: float((s == "C").mean())).to_dict()}

def persistence(states, lag):
    """P(same state `lag` steps later) for clear and not-clear, over pairs where both ends are daylight outdoor frames."""
    a, b = states[:-lag], states[lag:]
    ok = np.isin(a, ["C", "X"]) & np.isin(b, ["C", "X"])
    return {"stay_clear": float((b[ok & (a == "C")] == "C").mean()), "stay_not_clear": float((b[ok & (a == "X")] == "X").mean()),
            "n_pairs": int(ok.sum())}
res["dense"]["persistence_5min"] = {v: persistence(g.pred.to_numpy(), 30) for v, g in dense.groupby("video")}
pp = [persistence(g.pred.to_numpy(), 30) for _, g in dense.groupby("video")]
w = np.array([p["n_pairs"] for p in pp])
g_stay = {k: float(np.average([p[k] for p in pp], weights=w)) for k in ("stay_clear", "stay_not_clear")}
res["dense"]["persistence_5min_pooled"] = g_stay

# ---- 4. generative null from Miami
m = pd.DataFrame(json.load(open(sys.argv[2]))["hourly"]).dropna()
clear_m = ((m.precipitation < 1.0) & ~m.weather_code.isin([45, 48]) & (m.cloud_cover < 80)).to_numpy()
day_m = (m.is_day == 1).to_numpy()
a, b = clear_m[:-1], clear_m[1:]
P1 = np.array([[(~b[~a]).mean(), b[~a].mean()], [(~b[a]).mean(), b[a].mean()]])       # rows: from not-clear, from clear
pi = clear_m.mean()
res["miami"] = {"clear_share_all_hours": float(pi), "clear_share_daylight": float(clear_m[day_m].mean()),
                "stay_clear_1h": float(P1[1, 1]), "stay_not_clear_1h": float(P1[0, 0])}
obs = {v: np.isin(g.code.to_numpy(), list("CORF")) for v, g in log.groupby("video")}        # observed positions (5-min grid)
hand_clear = float((log.code == "C").sum() / log.code.isin(list("CORF")).sum())
dense_obs = {v: np.isin(g.pred.to_numpy(), ["C", "X"]) for v, g in dense.groupby("video")}

def null(mask_by_video, step_h, n=20000, markov=False):
    """Clear share in Miami weather seen through the game's own observation mask; step_h in-game hours per grid step."""
    out = np.empty(n)
    Ps = np.real(fractional_matrix_power(P1, step_h)).clip(0, 1); Ps /= Ps.sum(1, keepdims=True)
    for i in range(n):
        num = den = 0
        for mask in mask_by_video.values():
            L = len(mask)
            if markov:
                s = np.empty(L, bool); s[0] = rng.random() < pi; u = rng.random(L)
                for k in range(1, L):
                    s[k] = u[k] < Ps[int(s[k - 1]), 1]
            else:
                hrs = (np.arange(L) * step_h).astype(int)
                s = clear_m[rng.integers(0, len(clear_m) - hrs[-1] - 1) + hrs]
            num += s[mask].sum(); den += mask.sum()
        out[i] = num / den
    return out

gen = {}
for label, minutes in (("144 min per in-game day", 144), ("48 min per in-game day", 48)):
    step5 = 5 * 24 / minutes                        # in-game hours per 5 real minutes
    r = {}
    for kind, mk in (("miami_resampled", False), ("markov_generator", True)):
        d = null(obs, step5, markov=mk)
        r[kind] = {"mean": float(d.mean()), "sd": float(d.std()), "q95": float(np.quantile(d, .95)),
                   "p_ge_hand": float((d >= hand_clear).mean())}
    step10 = step5 / 30
    d = null(dense_obs, step10, n=4000)
    r["miami_resampled_dense"] = {"mean": float(d.mean()), "sd": float(d.std()), "p_ge_dense": float((d >= res["dense"]["clear_share"]).mean())}
    r["miami_persistence_at_5min_equivalent"] = {"stay_clear": float(np.real(fractional_matrix_power(P1, step5))[1, 1]),
                                                 "stay_not_clear": float(np.real(fractional_matrix_power(P1, step5))[0, 0])}
    gen[label] = r
    if minutes == 144:
        np.savez(OUT / "weather_null_144.npz", resampled=null(obs, step5), markov=null(obs, step5, markov=True))
res["hand_clear_share"] = hand_clear
res["generative_null"] = gen
json.dump(res, open(OUT / "weather_ml.json", "w"), indent=1)
print(json.dumps(res, indent=1))
