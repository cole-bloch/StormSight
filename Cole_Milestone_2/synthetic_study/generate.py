"""The simulated "true world" and the synthetic-storm generator.

A world is a fixed map of counties (exposure resampled from the 1,677 real counties in inputs_pairs) and
N storms that make landfall on a straight coastline (y = 0, land is y > 0). Everything is expressed in
storm coordinates: for a county c and a track with landfall point P0 and unit heading h,
    a = (c - P0) . h      along-track distance from landfall (km)
    d = (c - P0) . n      signed cross-track distance, n = right-hand normal (km, > 0 = right side)

True hazard (what actually happens, never shown to the models):
    V_near = Vb + (V0 - Vb) exp(-k t),  t = max(a, 0) / speed          (Kaplan-DeMaria inland decay)
    W      = profile(|d|; V_near, R34, RMW) + asymmetry(d, speed)      (modified Rankine, W(R34) = 34 kt)

True outage (the hidden data-generating process):
    h   = ((W - 20)_+ / 45)^2.5
    M   = exp(0.45 z_pop + 0.55 z_tree - 0.45 z_hard + 0.30 z_tree * 1[W > 64])
    lam = u_s * M * (1.2 h + 0.03)
    y   = 0 w.p. p0 = 0.12 exp(-20 (1 - e^{-lam})),  else y = 1 - exp(-lam * eps),  eps ~ Gamma(0.9, 1/0.9)
u_s ~ LogNormal(0, 1.02) is an unobserved storm effect (rain, surge, soil) shared by all of a storm's counties:
it is what makes the storm, not the county, the independent unit. Constants were tuned so the simulated
label marginals match the real EAGLE-I peak_frac_clipped (mean 0.117 vs 0.118, P(y > 0.2) 0.170 vs 0.165,
P(y >= 0.5) 0.067 vs 0.072, q95 0.61 vs 0.66).

Forecasts: 5 advisories at leads 72, 60, 48, 36, 24 h. Each advisory's track is the true track with
an along-track shift e_a, a cross-track shift e_c, a heading error, an intensity error e_v and an R34 error.
Errors are AR(1) across advisories (r = 0.7), so successive advisories are coherent. The track sigma is
set so the mean radial error is 40 / 60 / 80 / 100 / 120 nmi at 24 / 36 / 48 / 60 / 72 h.

Features per advisory (F = 6): d_fc/100, |d_fc|/100, a_fc/100, V_near_fc/50, W_fc/50, R34_fc/100.
Static (3): z_pop, z_tree, z_hard.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ADV_LEADS = np.array([72, 60, 48, 36, 24])          # advisory leads, in time order
EVAL_LEADS = (72, 48, 24)
EVAL_IDX = {72: 0, 48: 2, 24: 4}                     # position of each evaluated lead in the sequence
KM_PER_NM = 1.852
TRACK_ERR_NM = np.array([120, 100, 80, 60, 40])      # mean radial track error per advisory lead
SIG_TRACK_KM = TRACK_ERR_NM * KM_PER_NM / np.sqrt(np.pi / 2)   # isotropic Gaussian -> Rayleigh mean
SIG_INT_KT = np.array([14.0, 13.5, 13.0, 12.0, 10.5])           # from Mark's fit to NHC (m2 error_model_track)
SIG_HEAD_RAD = np.deg2rad([7.0, 6.0, 5.0, 4.0, 3.0])
SIG_LOGR34 = np.array([0.25, 0.22, 0.20, 0.16, 0.12])
AR_R = 0.7
VB, DECAY = 26.7, 0.095                              # Kaplan & DeMaria (1995)
FEATS = ["d_fc", "absd_fc", "a_fc", "vnear_fc", "w_fc", "r34_fc"]
STATIC = ["z_pop", "z_tree", "z_hard"]
F, S, T = len(FEATS), len(STATIC), len(ADV_LEADS)

# ----------------------------------------------------------------------------- exposure pool
_pool = pd.read_parquet(HERE / "data" / "exposure_pool.parquet")
_lp = np.log1p(_pool.pop_density_per_km2.to_numpy())
_tr = _pool.tree_canopy_pct.to_numpy()
_hd = -np.log(_pool.saidi_noMED.to_numpy())          # low SAIDI (reliable, hardened) = high hardening
POOL_Z = np.c_[(_lp - _lp.mean()) / _lp.std(), (_tr - _tr.mean()) / _tr.std(), (_hd - _hd.mean()) / _hd.std()]
CLIM_V0 = pd.read_parquet(HERE / "data" / "storm_climatology.parquet").landfall_vmax_kt.to_numpy(float)


def make_map(rng, nx=75, ny=38, spacing=40.0):
    """County centroids on a jittered 40-km grid (about 1,600 km^2 per county) with resampled real exposure."""
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
    n = gx.size
    x = (gx.ravel() + 0.5 + rng.uniform(-0.3, 0.3, n)) * spacing
    y = (gy.ravel() + 0.5 + rng.uniform(-0.3, 0.3, n)) * spacing
    Z = POOL_Z[rng.integers(len(POOL_Z), size=n)]
    return {"x": x, "y": y, "Z": Z, "n": n}


# ----------------------------------------------------------------------------- storms
def draw_storms(rng, n, kind="world"):
    """Storm parameters. kind='world' is the true climatology (resamples the 46 real landfall intensities);
    kind='synthetic' is the cruder parametric climatology a synthetic-track generator would use
    (lognormal intensity, wider headings, no storm effect)."""
    if kind == "world":
        v0 = np.clip(rng.choice(CLIM_V0, n) + rng.normal(0, 5, n), 35, 160)
        head = np.clip(rng.normal(0, 30, n), -70, 70)
        speed = rng.uniform(12, 35, n)
        r34 = np.clip(np.exp(rng.normal(np.log(180), 0.35, n)), 60, 450)
        u = np.exp(rng.normal(0, 1.02, n))
    else:
        lv = np.log(CLIM_V0)
        v0 = np.clip(np.exp(rng.normal(lv.mean(), lv.std(), n)), 35, 160)
        head = np.clip(rng.normal(0, 35, n), -75, 75)
        speed = rng.uniform(10, 40, n)
        r34 = np.clip(np.exp(rng.normal(np.log(200), 0.40, n)), 60, 450)
        u = np.ones(n)
    return pd.DataFrame({
        "x0": rng.uniform(600, 2400, n), "head_deg": head, "v0": v0, "speed": speed, "r34": r34,
        "rmw": np.clip(r34 * rng.uniform(0.12, 0.30, n), 10, 100), "u": u,
        "n_cty": rng.integers(50, 301, n)})


def storm_coords(m, x0, head_rad):
    hx, hy = np.sin(head_rad), np.cos(head_rad)
    dx, dy = m["x"] - x0, m["y"]
    return dx * hx + dy * hy, dx * hy - dy * hx       # a (along), d (right of motion > 0)


def wind_at(absd, vnear, r34, rmw, d, speed):
    """Peak sustained wind (kt) at a county: modified Rankine vortex with W(R34) = 34 kt + forward-motion asymmetry."""
    r = np.maximum(absd, 1.0)
    x = np.maximum(np.log(np.maximum(vnear, 34.5) / 34.0) / np.log(np.maximum(r34 / rmw, 1.5)), 0.3)
    w = np.where(r < rmw, vnear * r / rmw, vnear * (rmw / r) ** x)
    asym = 0.4 * (speed / KM_PER_NM) * np.clip(d / np.maximum(absd, rmw), -1, 1)
    return np.maximum(w + asym, 0.0)


def hazard(a, d, v0, speed, r34, rmw):
    vnear = VB + (v0 - VB) * np.exp(-DECAY * np.maximum(a, 0) / speed)
    return vnear, wind_at(np.abs(d), vnear, r34, rmw, d, speed)


def true_outage(W, Z, u, rng):
    """Hidden outage process. Returns (observed y, E[y] given the true hazard + storm effect)."""
    h = (np.maximum(W - 20, 0) / 45) ** 2.5
    M = np.exp(0.45 * Z[:, 0] + 0.55 * Z[:, 1] - 0.45 * Z[:, 2] + 0.30 * Z[:, 1] * (W > 64))
    lam = u * M * (1.2 * h + 0.03)
    k = 0.9
    y = 1 - np.exp(-lam * rng.gamma(k, 1 / k, len(W)))
    p0 = 0.12 * np.exp(-20 * (1 - np.exp(-lam)))
    y = np.where(rng.uniform(size=len(W)) < p0, 0.0, y)
    ey = (1 - p0) * (1 - (1 + lam / k) ** (-k))       # E[y | true hazard, exposure, storm effect]
    return np.clip(y, 0, 1), ey


# ----------------------------------------------------------------------------- forecast errors
def draw_errors(rng, n_storms, scale=1.0):
    """AR(1) forecast errors per storm and advisory: array (n_storms, T, 5) = e_a, e_c (km), dtheta (rad), e_v (kt), e_logr34."""
    sig = np.stack([SIG_TRACK_KM, SIG_TRACK_KM, SIG_HEAD_RAD, SIG_INT_KT, SIG_LOGR34], 1) * scale   # (T, 5)
    z = rng.standard_normal((n_storms, T, 5))
    e = np.empty_like(z)
    e[:, 0] = z[:, 0]
    for k in range(1, T):
        e[:, k] = AR_R * e[:, k - 1] + np.sqrt(1 - AR_R ** 2) * z[:, k]
    return e * sig[None]


def forecast_features(m, storm, cidx, err):
    """Advisory feature sequence (n_cty, T, F) for one storm's counties under forecast errors err (T, 5)."""
    th = np.deg2rad(storm.head_deg)
    out = np.empty((len(cidx), T, F))
    sub = {"x": m["x"][cidx], "y": m["y"][cidx]}
    for k in range(T):
        ea, ec, dth, ev, er = err[k]
        thf = th + dth
        hx, hy = np.sin(th), np.cos(th)
        # forecast landfall point: true point shifted along/cross the true heading (and kept on the coast line)
        px = storm.x0 + ea * hx + ec * hy
        py = ea * hy - ec * hx
        a, d = storm_coords({"x": sub["x"] - (px - storm.x0), "y": sub["y"] - py}, storm.x0, thf)
        v0 = np.clip(storm.v0 + ev, 25, 185)
        r34 = np.clip(storm.r34 * np.exp(er), 40, 600)
        rmw = storm.rmw * r34 / storm.r34
        vn, w = hazard(a, d, v0, storm.speed, r34, rmw)
        out[:, k] = np.c_[d / 100, np.abs(d) / 100, a / 100, vn / 50, w / 50, np.full_like(d, r34 / 100)]
    return out


def affected(m, storm):
    a, d = storm_coords(m, storm.x0, np.deg2rad(storm.head_deg))
    cand = np.where((np.abs(d) <= 300) & (a >= -150))[0]
    return cand[np.argsort(a[cand], kind="stable")][: int(storm.n_cty)], a, d


# ----------------------------------------------------------------------------- worlds
def build_units(m, storms, err, rng, label="truth", fragility=None):
    """Stack all storms' county units. label='truth' draws observed outages from the hidden process;
    label='physics' uses the HAZUS-style fragility curve (synthetic storms); label=None leaves y empty."""
    X, Zs, sid, cid, y, ey, Wt = [], [], [], [], [], [], []
    for i, st in enumerate(storms.itertuples()):
        cidx, a, d = affected(m, st)
        vn, W = hazard(a[cidx], d[cidx], st.v0, st.speed, st.r34, st.rmw)
        X.append(forecast_features(m, st, cidx, err[i]))
        Z = m["Z"][cidx]
        Zs.append(Z); sid.append(np.full(len(cidx), i)); cid.append(cidx); Wt.append(W)
        if label == "truth":
            yy, ee = true_outage(W, Z, st.u, rng)
        elif label == "physics":
            yy = physics_label(W, Z, **(fragility or {})); ee = yy
        else:
            yy = ee = np.full(len(cidx), np.nan)
        y.append(yy); ey.append(ee)
    return {"X": np.concatenate(X).astype(np.float32), "Z": np.concatenate(Zs).astype(np.float32),
            "storm": np.concatenate(sid), "county": np.concatenate(cid), "y": np.concatenate(y),
            "ey": np.concatenate(ey), "W_true": np.concatenate(Wt)}


def make_world(seed, n_storms=46):
    rng = np.random.default_rng(seed)
    m = make_map(rng)
    storms = draw_storms(rng, n_storms, "world")
    err = draw_errors(rng, n_storms)
    U = build_units(m, storms, err, rng, "truth")
    return {"map": m, "storms": storms, "err": err, "units": U, "seed": seed}


# ----------------------------------------------------------------------------- physics labeler (method 3)
FRAG_THETA, FRAG_BETA = 65.0, 0.45    # "engineering prior": median capacity 65 kt; deliberately not fit to y


def physics_label(W, Z, theta=FRAG_THETA, beta=FRAG_BETA, slope_mult=1.0):
    """HAZUS-style lognormal fragility: P(damage | W) = Phi((ln W - ln theta_c) / beta), with the median
    capacity theta_c lowered by exposure. 'slope' = 1/beta, so slope_mult = 1.3 means a 30% steeper curve."""
    from scipy.stats import norm
    th = theta * np.exp(-(0.12 * Z[:, 0] + 0.15 * Z[:, 1] - 0.12 * Z[:, 2]))
    b = beta / slope_mult
    p = norm.cdf((np.log(np.maximum(W, 1.0)) - np.log(th)) / b)
    return np.clip(0.95 * p + 0.01, 0, 1)


def synthetic_storm_pool(world, n_units_target, rng, fragilities=None):
    """Synthetic storms on the world's (known) county map from the parametric climatology, with forecast
    features under freshly drawn errors. Returns units with physics labels for each fragility variant."""
    m = world["map"]
    out, total, chunks = [], 0, 0
    while total < n_units_target:
        st = draw_storms(rng, 20, "synthetic")
        er = draw_errors(rng, 20)
        U = build_units(m, st, er, rng, label=None)
        U["storm"] = U["storm"] + 20 * chunks
        out.append(U); total += len(U["y"]); chunks += 1
    U = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    U = {k: v[:n_units_target] for k, v in U.items()}
    for name, kw in (fragilities or {"base": {}}).items():
        U["y_phys_" + name] = physics_label(U["W_true"], U["Z"], **kw).astype(np.float32)
    return U


if __name__ == "__main__":
    import time
    t = time.time()
    ys, eys, ns = [], [], []
    for s in range(10):
        w = make_world(s)
        ys.append(w["units"]["y"]); eys.append(w["units"]["ey"]); ns.append(len(w["units"]["y"]))
    y = np.concatenate(ys)
    real = pd.read_parquet(HERE.parents[1] / "data/processed/inputs/inputs_pairs.parquet").peak_frac_clipped
    q = [.25, .5, .75, .9, .95]
    print(f"{time.time() - t:.1f}s for 10 worlds; units/world {np.mean(ns):.0f}")
    for nm, v in (("sim", y), ("real", real.to_numpy())):
        print(f"{nm:5s} mean {v.mean():.3f} zero {np.mean(v <= 1e-9):.3f} <.01 {np.mean(v < .01):.3f} "
              f">.2 {np.mean(v > .2):.3f} >=.5 {np.mean(v >= .5):.3f} q {np.round(np.quantile(v, q), 3)}")
    w = make_world(0)
    X = w["units"]["X"]
    print("track err check (km, mean radial):", np.round(np.hypot(w["err"][:, :, 0], w["err"][:, :, 1]).mean(0) / KM_PER_NM, 1))
