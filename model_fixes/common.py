"""Shared harness for model_fixes/ (PLAN.md section 3).

- xfold(): a copy of outage/best_xgboost.py fold() with switches for every fix. With all switches off it is the same
  computation as the original (asserted in check_identity.py against the saved short_lead predictions).
- run_split(): fit once per split (train storms -> test storms). LOSO, leave-one-season-out and train-on-the-past are
  all just different split lists.
- run_C(): version C (short_lead/observed2.py) for any split list, with nested surprise predictions for the training
  storms, any fold switches, and an optional within-storm shuffle of the observed-outage inputs (placebo).
- evaluate(): the PLAN section 2 numbers vs a reference, and the section 4 adoption rule.

Nothing in short_lead/, outage/ or cnn/ is edited; their functions are imported. All outputs go to model_fixes/.
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SL = ROOT / "short_lead"
sys.path[:0] = [str(HERE), str(SL), str(ROOT), str(ROOT / "cnn"), str(ROOT / "outage")]
import best_xgboost as bx  # noqa: E402
import score as S  # noqa: E402
from run_model import features  # noqa: E402

(HERE / "results").mkdir(exist_ok=True)
(HERE / "data/cache").mkdir(parents=True, exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)

EPS, G, G_FC, G_BT = bx.EPS, bx.G, bx.G_FC, bx.G_BT
KEY = ["storm_id", "fips"]
OBS = ["obs_S", "obs_n", "obs_own", "obs_near"]
LEADS = [72, 48, 36, 24, 18, 12, 9, 6, 3]
N_JOBS = 8


# ------------------------------------------------------------------ data

_PAIRS = None


def pairs():
    global _PAIRS
    if _PAIRS is None:
        p = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet", columns=KEY + ["pop_density_per_km2"])
        mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["year"])
        _PAIRS = p.merge(mt, on=KEY, validate="one_to_one")
    return _PAIRS


def load(name, table_dir=None, suffix=""):
    """short_lead table + tracks by name (e.g. 'L36', 'L3_pc'); adds pop_density_per_km2 and year (not inputs).
    table_dir: read the table from there instead (patched tables, fix 3); tracks always from short_lead."""
    d = pd.read_parquet((table_dir or SL / "data") / f"table_{name}{suffix}.parquet")
    z = np.load(SL / f"data/tracks_{name}.npz")
    pr = pairs()
    d = d.merge(pr[[c for c in pr if c in KEY or c not in d]], on=KEY, how="left", validate="one_to_one")
    assert d.pop_density_per_km2.notna().all()
    return d, {k: z[k] for k in z.files}


def ref(version, L):
    """Saved short_lead predictions: A/B from pred_{A,B}_L{L}, C from pred_C2_L{L}."""
    v = "C2" if version == "C" else version
    return pd.read_parquet(SL / f"results/pred_{v}_L{L}.parquet")


def years(d):
    return d.groupby("storm_id").year.first()


# ------------------------------------------------------------------ the fold

def xfold(d, Z, tracks, test, train, wpow=0.0, single=False, per_track=False, truetrack=False, train_err=False,
          dtrain=None, weight_col="pop_density_per_km2", params=None):
    """Fit on storms `train`, predict every storm in `test`.

    d          table with the test storms' rows (and the training rows unless dtrain is given)
    dtrain     optional separate training table (fix 2: the stacked tables of all leads)
    wpow       sample_weight = weight_col ** wpow, normalised to mean 1 (fix 1); 0 = no weights (original)
    single     predict with the single forecast track (fc_* columns) instead of the 200 simulated tracks
    truetrack  predict with the true track (bt_* columns): not honest, used to measure pure model error (fix 6)
    per_track  also return the 200 per-track predictions (fix 6)
    train_err  also return the in-sample error on the training storms (Phase 0a)
    """
    src = d if dtrain is None else dtrain
    tr = src[src.storm_id.isin(set(train))]
    assert not set(test) & set(tr.storm_id), "a test storm is in the training rows"
    x = tr[Z].join(tr[G_BT].set_axis(G, axis=1))
    kw = {}
    if wpow:
        w = tr[weight_col].to_numpy(float) ** wpow
        kw["sample_weight"] = w / w.mean()
    m = xgb.XGBRegressor(**{**bx.XGB_PARAMS, **(params or {})}, random_state=0).fit(x, np.log10(tr.y + EPS), **kw)
    raw = lambda x: m.predict(x[Z + G])
    predict = lambda x: np.clip(10 ** raw(x) - EPS, 0, 1)
    out, extra = [], {}
    for held in test:
        te = d[d.storm_id == held]
        allp = None
        if truetrack:
            p = predict(te[Z].join(te[G_BT].set_axis(G, axis=1)))
        elif held in tracks and not single:
            n = len(tracks[held])
            big = pd.concat([te[Z]] * n, ignore_index=True)
            big[G] = tracks[held].reshape(-1, 5)
            allp = predict(big).reshape(n, -1)
            p = allp.mean(0)
        else:
            p = predict(te[Z].join(te[G_FC].set_axis(G, axis=1)))
        out.append(pd.DataFrame({"storm_id": held, "fips": te.fips.values, "y": te.y.values, "pred": p}))
        if per_track:
            extra[held] = allp if allp is not None else p[None, :]
    res = pd.concat(out, ignore_index=True)
    if train_err:
        pt = np.clip(10 ** m.predict(x[Z + G]) - EPS, 0, 1)
        extra["train"] = pd.DataFrame({"storm_id": tr.storm_id.values, "fips": tr.fips.values, "y": tr.y.values,
                                       "pred": pt})
    return (res, extra) if (per_track or train_err) else res


def loso_splits(storms):
    storms = sorted(storms)
    return [([h], [s for s in storms if s != h]) for h in storms]


def season_splits(d):
    yr = years(d)
    return [(sorted(yr[yr == y].index), sorted(yr[yr != y].index)) for y in sorted(yr.unique())]


def forward_split(d, last_train=2021):
    yr = years(d)
    return [(sorted(yr[yr > last_train].index), sorted(yr[yr <= last_train].index))]


def run_split(d, Z, tracks, splits, n_jobs=N_JOBS, **kw):
    res = Parallel(n_jobs=n_jobs)(delayed(xfold)(d, Z, tracks, te, tr, **kw) for te, tr in splits)
    if kw.get("per_track") or kw.get("train_err"):
        return pd.concat([r[0] for r in res], ignore_index=True), [r[1] for r in res]
    return pd.concat(res, ignore_index=True)


# ------------------------------------------------------------------ version C for any split

def _signals(L):
    f = HERE / f"data/cache/signals_L{L}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    from observed import signals
    s, rep = signals(L)
    f.write_bytes(pickle.dumps((s, rep)))
    return s, rep


def _nested_one(d, Z, tracks, te, tr, kw):
    out = []
    for s in tr:
        r = xfold(d, Z, tracks, [s], [t for t in tr if t != s], **kw)
        out.append(r[["storm_id", "fips", "pred"]])
    return pd.concat(out, ignore_index=True)


def obs_table(L, d=None):
    """Version B table at lead L with the observed-outage inputs (obs_n, obs_own, obs_near) and the replay."""
    s, rep = _signals(L)
    if d is None:
        d, _ = load(f"L{L}_pc")
    d = d.merge(s[KEY + ["n_passed", "own_obs", "near_obs", "eligible", "adv_k"]].rename(columns={"adv_k": "adv_k_s"}),
                on=KEY, how="left", validate="one_to_one")
    d["obs_n"] = d.n_passed.fillna(0)
    d["obs_own"] = np.log10(d.own_obs.fillna(0) + EPS)
    d["obs_near"] = np.log10(d.near_obs + EPS)
    s = s.set_index(KEY).loc[pd.MultiIndex.from_frame(d[KEY])].reset_index()
    return d, s, rep


def run_C(L, splits, kw=None, B_pred=None, nested=None, shuffle=None, n_jobs=N_JOBS, tag="", table=None, extra=(),
          extra_in_B=False):
    """Version C (observed2.py) for any split list.

    B_pred   version-B predictions of the test storms under the same splits and switches (held-out storm's surprise).
             None = compute them here.
    nested   DataFrame (split, storm_id, fips, pred): each training storm predicted by a model that saw neither the
             split's test storms nor that storm. None = compute (or reuse short_lead's file for plain LOSO).
    shuffle  None, or seed: shuffle obs_S, obs_own, obs_near among counties within each storm (placebo, Phase 0d).
    """
    from observed import surprise
    kw = dict(kw or {})
    t0 = time.time()
    d, tracks = load(f"L{L}_pc") if table is None else table
    d, s, rep = obs_table(L, d)
    Zb = features(True) + (list(extra) if extra_in_B else [])
    if B_pred is None:
        kb = {k: v for k, v in kw.items() if k not in ("per_track", "train_err", "truetrack")}
        B_pred = run_split(d, Zb, tracks, splits, n_jobs=n_jobs, **kb)
    outer_pred = {sid: g.set_index("fips").pred for sid, g in B_pred.groupby("storm_id")}
    tm = d.storm_id.isin(set(outer_pred)).to_numpy()
    d["obs_S"] = np.nan
    d.loc[tm, "obs_S"] = surprise(s[tm], rep, outer_pred)           # each test storm: from its own outer prediction
    if nested is None:
        kn = {k: v for k, v in kw.items() if k not in ("per_track", "train_err", "truetrack")}
        res = Parallel(n_jobs=n_jobs)(delayed(_nested_one)(d, Zb, tracks, te, tr, kn) for te, tr in splits)
        nested = pd.concat([r.assign(split=i) for i, r in enumerate(res)], ignore_index=True)
    Z = Zb + OBS + ([] if extra_in_B else list(extra))
    jobs = []
    for i, (te, tr) in enumerate(splits):
        ng = nested[nested.split == i]
        inner = {sid: g.set_index("fips").pred for sid, g in ng.groupby("storm_id")}
        m = d.storm_id.isin(tr).to_numpy()
        dd = d.copy()
        dd.loc[m, "obs_S"] = surprise(s[m], rep, inner)
        if shuffle is not None:
            rng = np.random.default_rng(shuffle)
            for c in ("obs_S", "obs_own", "obs_near"):
                dd[c] = dd.groupby("storm_id")[c].transform(lambda v: v.to_numpy()[rng.permutation(len(v))])
        jobs.append((dd, te, tr))
    res = Parallel(n_jobs=n_jobs)(delayed(xfold)(dd, Z, tracks, te, tr, **kw) for dd, te, tr in jobs)
    extras = None
    if isinstance(res[0], tuple):
        extras, res = [r[1] for r in res], [r[0] for r in res]
    p = pd.concat(res, ignore_index=True)
    p = p.merge(B_pred[KEY + ["pred"]].rename(columns={"pred": "pred_B"}), on=KEY).merge(
        d[KEY + ["issued", "eligible", "n_passed", "obs_S", "own_obs"]], on=KEY)
    print(f"C L{L}{tag}: {len(splits)} splits, {time.time() - t0:.0f} s", flush=True)
    return (p, nested, extras) if extras is not None else (p, nested)


def loso_nested_from_short_lead(L):
    """short_lead's nested LOSO predictions in run_C's format (split index = position in loso_splits order)."""
    nb = pd.read_parquet(SL / f"results/nested_B_L{L}.parquet")
    order = {h: i for i, h in enumerate(sorted(nb.outer.unique()))}
    return nb.assign(split=nb.outer.map(order))[["split", "storm_id", "fips", "pred"]]


# ------------------------------------------------------------------ scoring and the adoption rule

def evaluate(pred, reference, label, mask=None, n_boot=1000, placebo=None):
    """One row: PLAN section 2 numbers for `pred`, the reference, the bootstrap difference, the year-half signs and
    (optionally) the placebo difference. mask selects pairs (e.g. eligible)."""
    d, r = S.attach(pred[KEY + ["y", "pred"]]), S.attach(reference[KEY + ["y", "pred"]])
    r = r.set_index(KEY).loc[pd.MultiIndex.from_frame(d[KEY])].reset_index()
    mk = np.ones(len(d), bool) if mask is None else np.asarray(mask)
    c, md, mr = S.compare(d, r, mk, n_boot=n_boot)
    row = dict(label=label, hit_w=md["hit_w"], rand_w=md["rand_w"], removed_w=md["removed_w"], hit_u=md["hit_u"],
               rho=md["rho"], auc=md["auc"], ref_hit_w=mr["hit_w"], ref_removed_w=mr["removed_w"],
               ref_hit_u=mr["hit_u"], ref_rho=mr["rho"], ref_auc=mr["auc"], **c)
    for half, hm in (("1619", d.year.to_numpy() <= 2019), ("2025", d.year.to_numpy() >= 2020)):
        if not (mk & hm).any():
            row[f"d_removed_w_{half}"] = row[f"d_hit_w_{half}"] = np.nan
            continue
        ch, _, _ = S.compare(d, r, mk & hm, n_boot=20)
        row[f"d_removed_w_{half}"], row[f"d_hit_w_{half}"] = ch["d_removed_w"], ch["d_hit_w"]
    if placebo is not None:
        dp = S.attach(placebo[KEY + ["y", "pred"]])
        dp = dp.set_index(KEY).loc[pd.MultiIndex.from_frame(d[KEY])].reset_index()
        cp, _, _ = S.compare(dp, r, mk, n_boot=n_boot)
        row["placebo_d_removed_w"], row["placebo_d_hit_w"] = cp["d_removed_w"], cp["d_hit_w"]
        row["placebo_lo"], row["placebo_hi"] = cp["d_removed_w_lo"], cp["d_removed_w_hi"]
    row["passes"] = passes(row)
    return row


def passes(row):
    ok = (row["d_removed_w_lo"] > 0 and row["d_hit_w"] >= -1
          and np.sign(row["d_removed_w_1619"]) == np.sign(row["d_removed_w_2025"]) == 1)
    if "placebo_d_removed_w" in row and row.get("placebo_d_removed_w") is not None:
        ok = ok and row["placebo_d_removed_w"] < 0.5 * row["d_removed_w"]
    return bool(ok)


def show(row):
    pc = lambda k: f"{row[k]:+.1f} [{row[k + '_lo']:+.1f}, {row[k + '_hi']:+.1f}]"
    return (f"{row['label']}: hit {row['ref_hit_w']:.1f} -> {row['hit_w']:.1f}% (random {row['rand_w']:.1f}%), "
            f"error removed {row['ref_removed_w']:.1f} -> {row['removed_w']:.1f} | d_hit {pc('d_hit_w')}, "
            f"d_removed {pc('d_removed_w')}, halves {row['d_removed_w_1619']:+.1f}/{row['d_removed_w_2025']:+.1f}, "
            f"storms better {row['storms_better_maew']}/{row['storms']}, rho {row['ref_rho']:.3f}->{row['rho']:.3f}"
            f"{' PASS' if row['passes'] else ''}")


def save_rows(rows, name):
    f = HERE / f"results/{name}.csv"
    new = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        new = pd.concat([old[~old.label.isin(new.label)], new], ignore_index=True)
    new.to_csv(f, index=False)
    return new
