"""The simple model the network has to beat: gradient-boosted trees on hand-made summaries of the same pictures.

For every sample the picture is summarised without any network, in the spirit of the classic satellite techniques:
cloud-top temperature in rings around the centre (mean, coldest, spread), how warm the centre is compared with the
ring around it (an eye), how much very cold cloud there is, how lopsided the cloud is, the same for water
vapour, and latitude. The simple model is given the picture cut exactly on the true storm centre, which the
network is not: it has to find the centre itself.

Trained on the 2000-2017 storms, applied to the 2018-2025 storms.

    .venv/bin/python satellite/baseline.py   -> data/satellite/baseline_predictions.parquet
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb

from common import CROP, DATA, RADII, STEP, crop_path, samples

TEST_FROM = 2018
RINGS = [(0, 30), (30, 60), (60, 100), (100, 150), (150, 250), (250, 400), (400, 600), (600, 900)]
yy, xx = np.mgrid[:CROP, :CROP] - CROP / 2 + 0.5
DIST = np.hypot(yy, xx) * STEP * 111.19
QUAD = (np.degrees(np.arctan2(xx, -yy)) % 360 // 90).astype(int)          # 0 NE, 1 SE, 2 SW, 3 NW
XGB = dict(n_estimators=600, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.6, min_child_weight=5, n_jobs=8)


def kelvin(code):
    return np.where(code == 0, np.nan, 180.0 + 0.5 * code)


def features(args):
    sid, t, lat = args
    f = {"lat": lat}
    with np.errstate(all="ignore"):
        z = np.load(crop_path(sid, t))
        ir, wv = kelvin(z["ir"]), kelvin(z["wv"])
        for a, b in RINGS:
            m = (DIST >= a) & (DIST < b)
            f.update({f"ir_mean_{b}": np.nanmean(ir[m]), f"ir_min_{b}": np.nanmin(ir[m]), f"ir_sd_{b}": np.nanstd(ir[m]),
                      f"wv_mean_{b}": np.nanmean(wv[m])})
        f["eye"] = np.nanmax(ir[DIST < 30]) - f["ir_mean_100"]
        for thr in (198, 208, 223, 243):
            f[f"cold{thr}_250"] = np.nanmean(ir[DIST < 250] < thr)
            f[f"cold{thr}_600"] = np.nanmean(ir[DIST < 600] < thr)
        for q in range(4):
            for r in (250, 600):
                f[f"q{q}_cold_{r}"] = np.nanmean(ir[(DIST < r) & (QUAD == q)] < 223)
        f["lopsided"] = np.nanstd([f[f"q{q}_cold_250"] for q in range(4)])
    return f


def main():
    s = samples()
    s = s[[crop_path(a, b).exists() for a, b in zip(s.storm_id, s.time)]].reset_index(drop=True)
    with ProcessPoolExecutor(8) as ex:
        X = pd.DataFrame(list(ex.map(features, zip(s.storm_id, s.time, s.lat), chunksize=200)))
    test = (s.time.dt.year >= TEST_FROM).to_numpy()
    out = s.loc[test, ["storm_id", "time"]].copy()
    for c in ["vmax_kt", "mslp_mb", *RADII]:
        ok = s[c].notna().to_numpy() & ~test
        y = np.sqrt(s.loc[ok, c]) if c in RADII else s.loc[ok, c]
        p = xgb.XGBRegressor(**XGB, random_state=0).fit(X[ok], y).predict(X[test])
        out[c] = np.clip(p, 0, None) ** 2 if c in RADII else p
    out.to_parquet(DATA / "baseline_predictions.parquet", index=False)
    print(f"{len(X.columns)} features, trained on {(~test).sum()} samples, applied to {test.sum()}")
    print(f"simple model, peak wind error on test: {np.abs(out.vmax_kt.to_numpy() - s.vmax_kt[test].to_numpy()).mean():.2f} kt")


if __name__ == "__main__":
    main()
