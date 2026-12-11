"""Overfitting checks for the poster's final outage model (12 h, home-made forecast) and the NOAA-fed model.
    in-sample        each model fitted on all 46 storms and scored on those same storms
    leave-one-year-out   every hurricane season predicted by models trained on the other seasons
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python poster/overfit.py   -> poster/data/overfit.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "homemade"))
import run as R  # noqa: E402

lab, uf, HM = R.lab, R.uf, ROOT / "homemade"


def prep(variant="pictures_global_unet"):
    d, tracks_noaa, Z = lab.load("L12")
    own = pd.read_parquet(HM / f"data/own_{variant}.parquet")
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    z = np.load(HM / f"data/tracks_{variant}.npz")
    tracks_own = {k: z[k] for k in z.files}
    assert d.own_dist_km.notna().all()
    d = d.merge(R.county_land(), on="fips", how="left", validate="many_to_one")
    d_noaa = d.copy()
    d[lab.G_FC] = d[R.GEO].to_numpy()
    return d, d_noaa, Z, tracks_own, {k: v for k, v in tracks_noaa.items() if k in set(d.storm_id)}


def specs(Z, mode, extra):
    out = []
    for s in R.FOUR:
        s = dict(s)
        if mode != "noaa":
            s["drop"] = [c for c in R.NHC if c in Z]
        if mode == "weather":
            s["no_track"] = True
        if extra:
            s["extra"] = list(extra)
        out.append(s)
    return out


def insample(d, Z, tracks, ss):
    ps = []
    for s in ss:
        for seed in range(5):
            m = lab.fit(d, Z, s, seed, tracks)
            p = pd.Series(np.nan, index=d.index)
            for h, te in d.groupby("storm_id", sort=False):
                p[te.index] = lab.predict_storm(m, te, tracks, h, s)
            ps.append(p.to_numpy())
    return np.mean(ps, axis=0)


def cv(d, Z, tracks, ss, splits, table, tag):
    return np.mean([lab.bag(lab.loso(d, Z, tracks, s, range(5), table, splits, tag)).pred.to_numpy() for s in ss], axis=0)


def main():
    d, d_noaa, Z, t_own, t_noaa = prep()
    sc = lab.Scorer(d)
    yr = pd.Series(sc.year, index=d.storm_id.to_numpy()).groupby(level=0).first()
    splits = [(sorted(yr.index[yr == y]), sorted(yr.index[yr != y])) for y in sorted(yr.unique())]
    ours = R.NOW + R.CHANCE + R.LAND
    cfg = {"StormSight": (d, t_own, specs(Z, "own", ours)), "NOAA-fed": (d_noaa, t_noaa, specs(Z, "noaa", ())),
           "weather only": (d, {}, specs(Z, "weather", ()))}
    rows, P = [], {}
    for name, (dd, tk, ss) in cfg.items():
        P[name, "in-sample"] = insample(dd, Z, tk, ss)
        P[name, "leave-one-year-out"] = cv(dd, Z, tk, ss, splits, f"poster_{name}", "_yearout")
        for kind in ("in-sample", "leave-one-year-out"):
            hw, rw, _, _ = sc.point(P[name, kind])
            rows.append(dict(model=name, test=kind, removed=rw, hit=hw, mae=100 * np.average(np.abs(P[name, kind] - sc.y), weights=sc.w)))
            print(rows[-1], flush=True)
    v = sc.versus(P["StormSight", "leave-one-year-out"], P["NOAA-fed", "leave-one-year-out"])
    print({k: round(float(x), 2) for k, x in v.items() if "removed_w" in k or "hit_w" in k or k == "storms_better"})
    rows.append(dict(model="StormSight minus NOAA-fed", test="leave-one-year-out", removed=v["d_removed_w"], hit=v["d_hit_w"],
                     removed_lo=v["d_removed_w_lo"], removed_hi=v["d_removed_w_hi"], hit_lo=v["d_hit_w_lo"], hit_hi=v["d_hit_w_hi"]))
    pd.DataFrame(rows).to_csv(ROOT / "poster/data/overfit.csv", index=False)
    pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **{f"{a} | {b}": p for (a, b), p in P.items()}}).to_parquet(ROOT / "poster/data/overfit_pred.parquet", index=False)


if __name__ == "__main__":
    main()
