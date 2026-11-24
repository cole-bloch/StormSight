"""Two-stage Monte Carlo: simulated track -> emulated weather -> outage.

TRUTH-MC (cnn/mc_tracks.py) learns outage from the best track's geometry. The model that uses the weather that
really happened is much better than that (rho 0.65 against 0.59), but real weather does not exist before the storm.
Here we try to get part of it back, honestly:

    stage 1  an "emulator" learns, on the training storms, what the real HRRR weather at a county was (strongest
             gust, mean gust, hours of gusts over 20 m/s, strongest 10 m wind, mean rain) given the best track's
             geometry and the county's position (coast distance, elevation, latitude, longitude);
    stage 2  the outage model is trained on the training storms with the REAL weather plus everything else;
    predict  for the held-out storm, each simulated forecast track goes through the emulator (with a random
             emulator error added, drawn from its out-of-fold errors), then through the outage model; the
             predictions are averaged.

Only the held-out storm's forecast is used for it; real weather and best tracks are used for past storms only.

    .venv/bin/python cnn/gust_emulator.py [--n 100]
Outputs (cnn/lab.py): pred_EMU-MC.parquet, pred_EMU-MC-nonoise.parquet, pred_EMU-oracle.parquet (not honest)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from pyproj import Transformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mc_tracks as M
from evaluate import XGB_PARAMS, fit_xgb, predict
from lab import base, op, save, score

W = ["gust_max", "gust_mean", "hours_gust20", "wind10_max", "rain_mean"]
G, G_BT = M.G, ["dist_km", "signed_dist_km", "speed_kmh", "vmax_kt_near", "track_vmax_kt"]
PLACE = ["coast_km", "elev_mean_m", "lat", "lon"]


def emu_fit(tr, PLACE=PLACE):
    X = tr[G_BT].set_axis(G, axis=1).join(tr[PLACE])
    return {w: xgb.XGBRegressor(**XGB_PARAMS, random_state=0).fit(X, np.log1p(tr[w])) for w in W}


def emu_pred(models, Gdf, place, PLACE=PLACE):
    X = Gdf.join(place)
    return pd.DataFrame({w: models[w].predict(X[G + PLACE]) for w in W}, index=Gdf.index)        # log1p scale


def fold(d, S, held, n, PLACE=PLACE, ZX=()):
    """PLACE: the emulator's inputs besides the track; ZX: extra inputs of the outage model (see --gefs)."""
    ef = lambda tr: emu_fit(tr, PLACE)
    ep = lambda m, g, pl: emu_pred(m, g, pl, PLACE)
    MZ = M.Z + list(ZX)
    tr, te = d[d.storm_id != held], d[d.storm_id == held]
    rng = np.random.default_rng(abs(hash(held)) % 2 ** 32)
    # emulator errors, out of fold inside the training storms (5 groups of storms)
    storms = np.array(sorted(tr.storm_id.unique()))
    grp = np.array_split(np.random.default_rng(0).permutation(storms), 5)
    res = []
    for g in grp:
        a, b = tr[~tr.storm_id.isin(g)], tr[tr.storm_id.isin(g)]
        p = ep(ef(a), b[G_BT].set_axis(G, axis=1), b[PLACE])
        res.append(np.log1p(b[W]).to_numpy() - p.to_numpy())
    res = np.concatenate(res)
    emu = ef(tr)
    feats = MZ + G + W
    m = fit_xgb(tr[MZ + W].join(tr[G_BT].set_axis(G, axis=1)).assign(y=tr.y), feats, "log", False)
    out = {"EMU-oracle": predict(m, te[MZ + W].join(te[G_BT].set_axis(G, axis=1))[feats], "log")}
    s = S[held]
    if s["mc"] is None:
        base_ = te[MZ].join(pd.DataFrame(s["fc"], columns=G, index=te.index)).join(pd.DataFrame(np.nan, columns=W, index=te.index))
        out["EMU-MC"] = out["EMU-MC-nonoise"] = predict(m, base_[feats], "log")
    else:
        nc = len(te)
        big = pd.concat([te[list(dict.fromkeys(MZ + PLACE))]] * n, ignore_index=True)
        big = big.join(pd.DataFrame(s["mc"][:n].reshape(-1, 5), columns=G))
        e = ep(emu, big[G], big[PLACE]).to_numpy()
        wx = lambda v: big.join(pd.DataFrame(np.expm1(v).clip(0), columns=W))[feats]
        out["EMU-MC-nonoise"] = predict(m, wx(e), "log").reshape(n, nc).mean(0)
        noisy = e + res[rng.integers(0, len(res), len(big))]                # one whole error vector per draw
        out["EMU-MC"] = predict(m, wx(noisy), "log").reshape(n, nc).mean(0)
    return pd.DataFrame({"storm_id": held, "fips": te.fips.values, "y": te.y.values, **out}), \
        np.sqrt((res ** 2).mean(0))


def main(n, gefs=False):
    d, _ = base()
    lon, lat = Transformer.from_crs(op.CRS_M, 4326, always_xy=True).transform(d.cx.values, d.cy.values)
    d["lat"], d["lon"] = lat, lon
    place, zx, tag = PLACE, [], ""
    if gefs:        # the emulator also sees the GEFS gust forecast and NHC wind chances: it converts a forecast of the
        from gefs_features import GE          # weather into the weather that happened, instead of guessing from the track
        from history2_features import H2
        from lab import CNN, KEY
        d = d.merge(pd.read_parquet(CNN / "gefs_storm_county.parquet")[KEY + GE], on=KEY, how="left")
        d = d.merge(pd.read_parquet(CNN / "history2_storm_county.parquet"), on=KEY, how="left")
        place, zx, tag = PLACE + GE + ["fc_p34", "fc_p50", "fc_p64"], GE + H2, "+GE"
    S = M.build(d, 1.0, n, 1)
    r = Parallel(n_jobs=6)(delayed(fold)(d, S, h, n, place, zx) for h in sorted(d.storm_id.unique()))
    print("emulator out-of-fold error (RMS, log1p scale):", dict(zip(W, np.mean([x[1] for x in r], 0).round(3))))
    res = pd.concat([x[0] for x in r], ignore_index=True)
    for c, note in (("EMU-oracle", "NOT HONEST: real weather + real track at prediction time"),
                    ("EMU-MC-nonoise", "track -> emulated weather -> outage, averaged over simulated tracks"),
                    ("EMU-MC", "the same with emulator error also simulated")):
        save(res.rename(columns={c: "pred"}), c + tag)
        score(c + tag, c + tag, "REF", note=note + (" (emulator and outage model also given GEFS gusts; sharper history)" if gefs else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--gefs", action="store_true", help="give the emulator the GEFS gust forecast (outputs get +GE)")
    a = ap.parse_args()
    main(a.n, a.gefs)
