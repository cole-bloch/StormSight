"""Stage 1: extend the home-made storm forecast from one point 12 h ahead to a whole path, 6 to 72 h ahead.

Reuses the main repository's satellite/forecast.py unchanged (same inputs, same trees, same 10 folds by storm), run
once per lead time. Never reads NOAA's official forecast or analysis as an input. One change to the case list: a
forecast is made at every time we have a satellite reading, also when NOAA's record has no entry 6-72 h later (the
storm has died or is no longer tropical); those rows have no answer to train on but still get a forecast.
Answers (HURDAT2, all storm stages) are used to fit the trees on OTHER storms and to measure the errors.

    .venv/bin/python homemade/paths.py     -> homemade/data/paths_v2.parquet, cases_v2.parquet (storm, time, lead, variant -> forecast, truth)
Only XGBoost here; nothing loads PyTorch.
"""
import functools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent
sys.path.insert(0, str(MAIN / "satellite"))
import forecast as F  # noqa: E402
from common import DATA, RADII, hurdat  # noqa: E402

LEADS = (6, 12, 18, 24, 36, 48, 60, 72)
ALL_GLOBAL = F.GLOBAL
# name -> (input groups, which global weather models). "H" = NOAA's hurricane-only models (HWRF, HMON, COAMPS-TC, HAFS).
# "C" = NOAA's real-time analysis of the storm's present state (position, wind, radii) as extra inputs: allowed by the
# project's rule (anything observed now is fair; only hurricane-specific forecasts of the future are not).
VARIANTS = {"final": ("SGUC", ALL_GLOBAL),                       # pictures + everyday global models + U-Net + NOAA's present state
            "pictures_global_unet": ("SGU", ALL_GLOBAL),         # the same without NOAA's present state
            "pictures_global": ("SG", ALL_GLOBAL),               # ... and without the U-Net
            "pictures_gfs_unet": ("SGU", ("AVNO", "AEMN")),      # NOAA's own everyday models only (GFS, GEFS mean)
            "with_hurricane_models": ("SGHU", ALL_GLOBAL),       # NOT allowed by the rule: reference only
            "pictures": ("S", ALL_GLOBAL)}                       # no weather model at all
# Strict clock (HM_LAG=12): every weather-model run is used only 12 h after its start time (the main runs use 6 h, which is
# right for GFS but can be 0-3 h early for ECMWF / UK / Canadian / Navy tracks). Separate files; one variant.
LAG = int(os.environ.get("HM_LAG", "6"))
SFX = "" if LAG == 6 else f"_lag{LAG}"
if LAG != 6:
    F.LAG_H = LAG
    F.MAX_AGE_H = F.MAX_AGE_H + LAG - 6
    VARIANTS = {"strict2": ("SGU", ALL_GLOBAL)}


def readings():
    """Our satellite readings: the main network for 2018-2025, its 2000-2015 copy (sat_early.py) for 2016-2017."""
    ours = pd.read_parquet(DATA / "test_predictions.parquet")
    f = HERE / "data/readings_2016_2017.parquet"
    return pd.concat([pd.read_parquet(f), ours], ignore_index=True) if f.exists() else ours


def truth_table(tr, times):
    """HURDAT2 of one storm read at `times` (any storm stage); NaN outside the record."""
    tr = tr.sort_values("time").drop_duplicates("time")
    h0 = tr.time.iloc[0]
    hrs = (tr.time - h0).dt.total_seconds().to_numpy() / 3600
    h = np.array([(t - h0).total_seconds() / 3600 for t in times])
    inside = (h >= hrs[0]) & (h <= hrs[-1])
    out = pd.DataFrame({"time": times})
    for c in ["lat", "lon", "vmax_kt", "mslp_mb", *RADII]:
        v = tr[c].to_numpy(float)
        ok = ~np.isnan(v)
        out[c] = np.where(inside, np.interp(h, hrs[ok], v[ok]), np.nan) if ok.sum() >= 2 else np.nan
    return out


def storm(sid, tr, ours):
    if LAG != 6:                                  # worker processes import forecast.py afresh: set the lag here too
        F.LAG_H, F.MAX_AGE_H = LAG, 18 + LAG - 6
    F.technique = functools.lru_cache(maxsize=None)(F.technique.__wrapped__ if hasattr(F.technique, "__wrapped__") else F.technique)
    times = pd.date_range(ours.time.min(), ours.time.max() + pd.Timedelta(hours=max(LEADS)), freq="6h")
    truth = truth_table(tr, times)
    carq = F.technique(sid, "CARQ")
    carq = carq[carq.tau == 0].drop_duplicates("cycle").set_index("cycle") if len(carq) else carq
    rows = []
    for L in LEADS:
        F.LEAD = L
        for r in F.storm_cases(sid, truth, ours):
            r["lead"] = L
            if len(carq) and r["time"] in carq.index:      # NOAA's own real-time analysis of the storm at time t
                k = carq.loc[r["time"]]
                r.update(c_lat=k.lat, c_lon=k.lon, c_vmax=k.vmax,
                         **{f"c_r{kt}_{q}": k[f"r{kt}"][i] for kt in (34, 50, 64) for i, q in enumerate(("ne", "se", "sw", "nw"))})
            rows.append(r)
    return rows


def main():
    ours = readings()
    hd = hurdat()
    f = HERE / f"data/cases_v2{SFX}.parquet"
    if f.exists():
        d = pd.read_parquet(f)
    else:
        rows = Parallel(n_jobs=10)(delayed(storm)(sid, hd[hd.storm_id == sid], g) for sid, g in ours.groupby("storm_id"))
        d = pd.DataFrame([r for part in rows for r in part])
        d.to_parquet(f, index=False)
    u = DATA / "unet_features.parquet"
    if u.exists():
        d = d.merge(pd.read_parquet(u), on=["storm_id", "time"], how="left")
    storms = np.sort(d.storm_id.unique())
    fold_of = pd.Series(np.random.default_rng(0).permutation(len(storms)) % F.FOLDS, storms)
    OUT = HERE / f"data/paths_v2{SFX}.parquet"
    done = pd.read_parquet(OUT) if OUT.exists() else None
    have = set() if done is None else set(done.variant.unique())
    out = [] if done is None else [done]
    for L in LEADS:
        F.LEAD = L
        g = d[d.lead == L].reset_index(drop=True)
        g = g.dropna(axis=1, how="all")
        cc = [c for c in g if c.startswith("c_")]
        fold = fold_of[g.storm_id].to_numpy()
        base = g[["storm_id", "time", "lead", "s_lat", "s_lon", "s_vmax", "s_mslp", "y_lat", "y_lon", "y_vmax"]]
        for name, (S, glob) in VARIANTS.items():
            if name in have or ("U" in S and "u_a34" not in g):
                continue
            F.GLOBAL = glob
            gg = g.rename(columns={c: "s_" + c for c in cc}) if "C" in S else g.drop(columns=cc)
            feats = F.features(gg, S)[2]
            # audit: no answer, no NOAA forecast, and (unless the variant says so) no hurricane-model column among the inputs
            bad = [c for c in feats if c.startswith(("y_", "now_", "noaa_", "t_")) or ("H" not in S and c.split("_")[0] in F.HURR)]
            assert not bad, (name, bad)
            assert fold_of.index.is_unique                       # one fold per storm: no storm is forecast by trees that saw it
            if name == "final" and L == LEADS[0]:
                print("inputs of the final forecast:", sorted(feats), flush=True)
            p = F.forecast(gg, S, fold)
            e = F.km(g, p.lat, p.lon)
            print(f"lead {L:2d} h  {name:22s} cases {len(g):5d} (with answer {int(g.y_lat.notna().sum())})  position error "
                  f"mean {e.mean():6.1f} km  median {e.median():6.1f} km   wind {np.abs(p.vmax - g.y_vmax).mean():.1f} kt", flush=True)
            out.append(pd.concat([base, p], axis=1).assign(variant=name))
        pd.concat(out, ignore_index=True).to_parquet(HERE / f"data/paths_partial_v2{SFX}.parquet", index=False)
    pd.concat(out, ignore_index=True).to_parquet(OUT, index=False)


if __name__ == "__main__":
    main()
