"""Shared harness for storm_surprise/ (PLAN.md sections 3-5). Named harness.py, not common.py, so it does not shadow
model_fixes/common.py, which is imported here as `mf`.

Everything in short_lead/, model_fixes/, outage/ is read-only: only functions that read files are called.

Pieces
    Lead(L)            one lead time: table + tracks, replay signals, outer B, nested B, the fair set E_L, the
                       surprise tables (outer and nested), all aligned to the outer-B row order
    unit_surprise()    S0, S1, n1, S2, n per (storm, issue time) from any set of predictions
    run_U(lead, which) simple update with S0 / S1 / S2, beta and k fitted inside leave-one-storm-out on E_L
    run_M(lead, near)  XGBoost with features(True) + [S1, S2, n_passed] (+ near_obs for Mn)
    placebo_map()      fixed permutation of (S, n) values among units of OTHER storms (seed 0)
    score()            model_fixes evaluate() on E_L (and E_L with n_passed > 0) + the section 5 rule
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]          # repo root (this folder now lives in side_projects/)
SL, MF = ROOT / "short_lead", ROOT / "model_fixes"
sys.path[:0] = [str(MF), str(SL), str(ROOT), str(ROOT / "cnn"), str(ROOT / "outage")]
import common as mf  # noqa: E402  (model_fixes/common.py)
import observed  # noqa: E402
from run_model import features  # noqa: E402

for sub in ("data", "results", "figures"):
    (HERE / sub).mkdir(exist_ok=True)

EPS = observed.EPS
KEY = ["storm_id", "fips"]
LEADS = [24, 18, 12, 6]
BETAS = np.round(np.arange(-0.5, 1.51, 0.1), 2)
KS = observed.KS
BIG = 0.05
UNIT = ["storm_id", "adv_k"]
SCOLS = ["S0", "S1", "n1", "S2", "n"]
N_JOBS = 8


# ------------------------------------------------------------------ loaders

def signals(L):
    f = MF / f"data/cache/signals_L{L}.pkl"
    if not f.exists():
        f = HERE / f"data/signals_L{L}.pkl"
    return pickle.loads(f.read_bytes())


def nested_B(L):
    f = SL / f"results/nested_B_L{L}.parquet"
    if not f.exists():
        f = HERE / f"data/nested_B_L{L}.parquet"
    return pd.read_parquet(f)


def customers():
    return pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["customers"])


# ------------------------------------------------------------------ surprises

class Units:
    """Static part of every (storm, issue time) unit that has passed counties: positions of the passed counties in
    the storm's county order, their observed outage, density weight and customers."""

    def __init__(self, rep):
        cu = customers().set_index(KEY).customers
        self.fips, self.u = {}, []
        for (sid, k), R in sorted(rep.items()):
            f = R["fips"]
            if sid not in self.fips:
                self.fips[sid] = f
            assert (self.fips[sid] == f).all()
            m = np.flatnonzero(R["passed"])
            if not len(m):
                continue
            c = cu.reindex(pd.MultiIndex.from_arrays([[sid] * len(m), f[m]])).to_numpy(float)
            assert np.isfinite(c).all()
            self.u.append((sid, int(k), m, R["obs"][m], R["w"][m], c))

    def aligned(self, pred):
        """pred frame (storm_id, fips, pred) -> {storm: array in the storm's county order} (storms present only)."""
        out = {}
        for sid, g in pred.groupby("storm_id"):
            if sid in self.fips:
                p = g.set_index("fips").pred.reindex(self.fips[sid]).to_numpy(float)
                out[sid] = p
        return out

    def table(self, pred, storms=None):
        """S0, S1, n1, S2, n per unit with passed counties, for the storms in `pred` (or `storms`)."""
        P = self.aligned(pred)
        rows = []
        for sid, k, m, obs, w, c in self.u:
            if sid not in P or (storms is not None and sid not in storms):
                continue
            p = P[sid][m]
            assert np.isfinite(p).all(), (sid, k)
            lr = np.log10(obs + EPS) - np.log10(p + EPS)
            big = np.maximum(obs, p) >= BIG
            n1 = int(big.sum())
            s1 = float(np.average(lr[big], weights=c[big])) if n1 and c[big].sum() > 0 else 0.0
            rows.append((sid, k, float(np.average(lr, weights=w)), s1, n1,
                         float(np.log10((np.sum(obs * c) + 1) / (np.sum(p * c) + 1))), len(m)))
        return pd.DataFrame(rows, columns=UNIT + SCOLS)


def to_pairs(pairs, ut):
    """Unit table -> per-pair columns S0..n aligned to `pairs` (storm_id, adv_k); 0 where nothing has passed."""
    x = pairs[UNIT].merge(ut, on=UNIT, how="left")
    assert len(x) == len(pairs)
    return x[SCOLS].fillna(0).to_numpy()


# ------------------------------------------------------------------ one lead

class Lead:
    def __init__(self, L, table_dir=None, pb=None, nb=None, tag=""):
        self.L, self.tag = L, tag
        self.d, self.tracks = mf.load(f"L{L}_pc", table_dir=table_dir)
        s, self.rep = signals(L)
        self.pb = (pd.read_parquet(SL / f"results/pred_B_L{L}.parquet") if pb is None else pb)[KEY + ["y", "pred"]]
        self.pb = self.pb.reset_index(drop=True)
        self.nb = nested_B(L) if nb is None else nb
        # signals aligned to the outer-B order
        self.s = self.pb[KEY].merge(s, on=KEY, how="left", validate="one_to_one")
        assert len(self.s) == len(self.pb) and self.s.storm_id.notna().all()
        self.s["adv_k"] = self.s.adv_k.fillna(-1).astype(int)
        self.s["n_passed"] = self.s.n_passed.fillna(0).astype(int)
        self.E = (self.s.eligible.fillna(False).astype(bool) & (self.s.own_obs < 0.01)).to_numpy()
        self.En = self.E & (self.s.n_passed > 0).to_numpy()
        self.storms = sorted(self.pb.storm_id.unique())
        self.units = Units(self.rep)
        self.w = self.pb[KEY].merge(mf.pairs(), on=KEY, how="left").pop_density_per_km2.to_numpy(float)
        self._sur = None

    # outer surprises (each storm from its own held-out B prediction) and nested ones (per outer fold h)
    def surprises(self):
        if self._sur is None:
            f = HERE / f"data/surprise_L{self.L}{self.tag}.parquet"
            if f.exists() and not self.tag.startswith("_nocache"):
                self._sur = pd.read_parquet(f)
            else:
                t0 = time.time()
                parts = [self.units.table(self.pb).assign(outer="")]
                for h, g in self.nb.groupby("outer"):
                    parts.append(self.units.table(g).assign(outer=h))
                self._sur = pd.concat(parts, ignore_index=True)
                self._sur.to_parquet(f, index=False)
                print(f"surprises L{self.L}{self.tag}: {len(parts)} prediction sets, {time.time() - t0:.0f} s",
                      flush=True)
        return self._sur

    def pair_sur(self, outer=""):
        """Per-pair S0..n (array, rows = outer-B order). outer='' -> each storm from its outer B prediction;
        outer=h -> the training storms from the nested predictions of fold h (storm h's rows are 0)."""
        sur = self.surprises()
        return to_pairs(self.s, sur[sur.outer == outer])

    def nested_pred(self, h):
        """Per-pair nested prediction for fold h (NaN for storm h)."""
        g = self.nb[self.nb.outer == h][KEY + ["pred"]]
        return self.pb[KEY].merge(g, on=KEY, how="left").pred.to_numpy(float)


# ------------------------------------------------------------------ simple update (U0, U1, U2)

WHICH = {"U0": ("S0", "n"), "U1": ("S1", "n1"), "U2": ("S2", "n")}


def _fit(p, S, n, y, w):
    """Grid search beta x k, minimising density-weighted MAE; same order and tie rule as observed.run."""
    best = (np.inf, 0.0, 0)
    lp = np.log10(p + EPS)
    for k in KS:
        shrink = n / (n + k) if k > 0 else (n > 0).astype(float)
        pr = np.clip(10 ** (lp[None, :] + BETAS[:, None] * (S * shrink)[None, :]) - EPS, 0, 1)
        loss = (np.abs(pr - y[None, :]) * w[None, :]).sum(1) / w.sum()
        for b, l in zip(BETAS, loss):
            if l < best[0] - 1e-12:
                best = (l, float(b), k)
    return best


def run_U(lead, which, placebo=None):
    """Simple update. placebo: None, or a pair-level array (rows = outer-B order) of permuted [S, n] used for every
    storm in every fold (values from other storms' outer surprises)."""
    sc, nc = WHICH[which]
    j, jn = SCOLS.index(sc), SCOLS.index(nc)
    y, pB, sid = lead.pb.y.to_numpy(), lead.pb.pred.to_numpy(), lead.pb.storm_id.to_numpy()
    out_S = lead.pair_sur("")
    pred, fits = pB.copy(), []
    S_h, n_h = (out_S[:, j], out_S[:, jn]) if placebo is None else (placebo[:, 0], placebo[:, 1])
    for h in lead.storms:
        tm = (sid != h) & lead.En
        if placebo is None:
            ns = lead.pair_sur(h)
            S_tr, n_tr = ns[tm, j], ns[tm, jn]
        else:
            S_tr, n_tr = placebo[tm, 0], placebo[tm, 1]
        p_in = lead.nested_pred(h)[tm]
        assert np.isfinite(p_in).all()
        loss, b, k = _fit(p_in, S_tr, n_tr, y[tm], lead.w[tm])
        fits.append(dict(outer=h, beta=b, k=k, train_loss=loss, n_train=int(tm.sum())))
        hm = sid == h
        pred[hm] = observed.update(pB[hm], S_h[hm], n_h[hm], b, k)
    p = lead.pb[KEY + ["y"]].assign(pred=pred, pred_B=pB)
    return p, pd.DataFrame(fits)


# ------------------------------------------------------------------ model input (M, Mn)

MCOLS = ["S1", "S2", "n_passed"]


def _m_fold(d, Z, tracks, h, train, F):
    dd = d.copy()
    for c in MCOLS:
        dd[c] = F[c]
    return mf.xfold(dd, Z, tracks, [h], train)


def run_M(lead, near=False, placebo=None):
    """XGBoost with the surprise as inputs, trained on ALL training pairs. Training storms' S1/S2 from the nested
    predictions of the fold, the held-out storm's from its outer B prediction. placebo: pair array of permuted
    [S1, S2, n] used everywhere."""
    t0 = time.time()
    d = lead.pb[KEY].merge(lead.d, on=KEY, how="left", validate="one_to_one")
    assert len(d) == len(lead.pb)
    Z = features(True) + MCOLS + (["near"] if near else [])
    if near:
        d["near"] = np.log10(lead.s.near_obs.to_numpy(float) + EPS)
    sid = d.storm_id.to_numpy()
    out_S = lead.pair_sur("")
    i1, i2, i_n = SCOLS.index("S1"), SCOLS.index("S2"), SCOLS.index("n")
    jobs = []
    for h in lead.storms:
        if placebo is None:
            ns = lead.pair_sur(h)
            hm = sid == h
            F = np.where(hm[:, None], out_S, ns)
            F = {"S1": F[:, i1], "S2": F[:, i2], "n_passed": F[:, i_n]}
        else:
            F = {"S1": placebo[:, 0], "S2": placebo[:, 1], "n_passed": placebo[:, 2]}
        jobs.append((h, [s for s in lead.storms if s != h], F))
    res = Parallel(n_jobs=N_JOBS)(delayed(_m_fold)(d, Z, lead.tracks, h, tr, F) for h, tr, F in jobs)
    p = pd.concat(res, ignore_index=True)
    p = lead.pb[KEY + ["y"]].merge(p[KEY + ["pred"]], on=KEY, how="left", validate="one_to_one")
    assert p.pred.notna().all()
    p["pred_B"] = lead.pb.pred.to_numpy()
    print(f"M{'n' if near else ''} L{lead.L}{lead.tag}{' placebo' if placebo is not None else ''}: "
          f"{time.time() - t0:.0f} s", flush=True)
    return p


# ------------------------------------------------------------------ placebo

def placebo_map(lead, cols, seed=0):
    """Pair-level array of `cols` taken from a random unit of ANOTHER storm. Only units with passed counties are
    permuted (among themselves), so the same pairs are touched as in the real run; values = outer surprises."""
    ut = lead.surprises()
    ut = ut[ut.outer == ""].reset_index(drop=True)
    st = ut.storm_id.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ut))
    for _ in range(1000):
        bad = np.flatnonzero(st[idx] == st)
        if not len(bad):
            break
        for i in bad:
            j = rng.integers(len(ut))
            if st[idx[j]] != st[i] and st[idx[i]] != st[j]:
                idx[i], idx[j] = idx[j], idx[i]
    assert (st[idx] != st).all()
    perm = ut[UNIT].copy()
    for c in cols:
        perm[c] = ut[c].to_numpy()[idx]
    x = lead.s[UNIT].merge(perm, on=UNIT, how="left")
    return x[cols].fillna(0).to_numpy(float)


# ------------------------------------------------------------------ scoring and the section 5 rule

def score(pred, lead, label, mask="E", placebo=None, n_boot=1000):
    m = lead.E if mask == "E" else lead.En
    ref = lead.pb[KEY + ["y", "pred"]]
    row = mf.evaluate(pred[KEY + ["y", "pred"]], ref, label, mask=m, n_boot=n_boot, placebo=placebo)
    row.update(L=lead.L, set=mask, pairs_E=int(lead.E.sum()), pairs_En=int(lead.En.sum()))
    row["rules123"] = bool(row["d_removed_w_lo"] > 0 and row["d_hit_w"] >= -1
                           and np.sign(row["d_removed_w_1619"]) == np.sign(row["d_removed_w_2025"]) == 1)
    if placebo is not None:
        row["rule4"] = bool(row["placebo_lo"] <= 0 <= row["placebo_hi"]
                            and row["placebo_d_removed_w"] < 0.5 * row["d_removed_w"])
        row["passes_ss"] = row["rules123"] and row["rule4"]
    else:
        row["rule4"], row["passes_ss"] = np.nan, False
    return row


def show(row):
    return (f"{row['label']:>10} L{row['L']:>2} {row['set']:>2}: hit {row['ref_hit_w']:.1f} -> {row['hit_w']:.1f}% "
            f"(random {row['rand_w']:.1f}%), err removed {row['ref_removed_w']:.1f} -> {row['removed_w']:.1f} "
            f"(d {row['d_removed_w']:+.2f} [{row['d_removed_w_lo']:+.2f}, {row['d_removed_w_hi']:+.2f}]), "
            f"d_hit {row['d_hit_w']:+.1f}, halves {row['d_removed_w_1619']:+.2f}/{row['d_removed_w_2025']:+.2f}, "
            f"storms better {row['storms_better_maew']}/{row['storms']}"
            + (f", placebo {row['placebo_d_removed_w']:+.2f} [{row['placebo_lo']:+.2f}, {row['placebo_hi']:+.2f}]"
               if "placebo_d_removed_w" in row else "")
            + (" RULES1-3" if row["rules123"] else "") + (" PASS" if row["passes_ss"] else ""))
