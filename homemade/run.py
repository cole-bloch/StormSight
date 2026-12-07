"""Stage 4: the outage model on our own forecast path, with Monte Carlo, our own wind chances, U-Net outlines and the
satellite network's hidden layer. Nothing from NHC in any "ours" row.

Same recipe as the recommended model (best_model/: average of four XGBoost versions, 5 seeds each). As in the NOAA
version, the trees are trained on the TRUE track of the other storms (known after the fact) and the held-out storm is
forecast from our own path: once (single path) or averaged over 200 simulated paths (Monte Carlo).
    .venv/bin/python homemade/run.py [variant]   -> homemade/results/outage2_<variant>.csv, pred2_<variant>.parquet
Every results file also holds the weather-only row and the NOAA-fed row (the same outage model given NOAA's hurricane
forecast), and pred2_<variant>.parquet holds every row's prediction for each storm-county pair.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "best_model"))
import bench as lab  # noqa: E402
from finalists import FINAL  # noqa: E402

sys.path.insert(0, str(ROOT / "unet_features"))
import uf  # noqa: E402

PRED_DIR = ROOT / "data/processed/boundary/pred_v4"
FOUR = FINAL["mean of four"]
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
GEO = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax"]
NOW, CHANCE = ["o_vmax_now", "o_mslp_now"], ["o_p34", "o_p50", "o_p64", "o_spread_km"]
# county U-Net (cnn/train_pretext.py): land cover and tree height mapped from Sentinel-2 tiles photographed before each
# county's first storm, summarised per county by cnn/land_features.py --stage tiles
LAND = [f"land_u_{c}" for c in ("tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall",
                                "trees_near_built", "water_frac", "crop_frac")]
OURS, OURS_LAND = "+ our own wind chances", "+ county U-Net land measures (final)"
NOAA_ROW, NOAA_LAND = "NOAA's hurricane forecast (recommended model)", "NOAA's hurricane forecast + county U-Net land measures"


def county_land():
    t = pd.read_parquet(ROOT / "data/processed/cnn/land_tiles.parquet")
    u = [c.replace("land_", "") for c in LAND]
    return t[t.u_valid > 0.5].groupby("fips")[u].mean().add_prefix("land_").reset_index()


def run(d, Z, tracks, table, extra=(), mode="own"):
    """mode: "weather" (no storm inputs), "own" (NHC inputs dropped, track inputs from `tracks` / the G_FC columns), "noaa"."""
    ps = []
    for s in FOUR:
        s = dict(s)
        if mode != "noaa":
            s["drop"] = [c for c in NHC if c in Z]
        if mode == "weather":
            s["no_track"] = True
        if extra:
            s["extra"] = list(extra)
        ps.append(lab.bag(lab.loso(d, Z, tracks, s, range(5), table)).pred.to_numpy())
    return np.mean(ps, axis=0)


def latents(d):
    """The satellite network's hidden layer at t0: the 24 hidden units that vary, and 8 principal components of the
    pooled picture features (fitted on all readings, no outage data)."""
    from sklearn.decomposition import PCA
    L = pd.read_parquet(HERE / "data/latents.parquet")
    zc, pc = [c for c in L if c.startswith("z")], [c for c in L if c.startswith("p")]
    X = L[pc].to_numpy(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    pca = PCA(8, random_state=0).fit(X)
    L = pd.concat([L[["storm_id", "time"] + zc], pd.DataFrame(pca.transform(X), columns=[f"lp{i}" for i in range(8)])], axis=1)
    m = d[["storm_id", "own_t0"]].merge(L, left_on=["storm_id", "own_t0"], right_on=["storm_id", "time"], how="left")
    return m[zc].set_axis([f"l{c}" for c in zc], axis=1).set_index(d.index), m[[f"lp{i}" for i in range(8)]].set_index(d.index)


def main(variant="final", lead=12):
    pc = str(lead).endswith("pc")
    lead = int(str(lead).replace("pc", ""))
    sfx = f"_L{lead}_pc" if pc else "" if lead == 12 else f"_L{lead}"
    d, tracks_noaa, Z = lab.load(f"L{lead}_pc" if pc else f"L{lead}")
    own = pd.read_parquet(HERE / f"data/own_{variant}{sfx}.parquet")
    assert (own.storm_id.values == d.storm_id.values).all() and (own.fips.values == d.fips.values).all()
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    z = np.load(HERE / f"data/tracks_{variant}{sfx}.npz")
    tracks_own = {k: z[k] for k in z.files}
    keep = d.own_dist_km.notna()
    if not keep.all():                                    # pairs without our path leave every row; the tracks follow
        print(f"pairs without our path (dropped from all rows): {int((~keep).sum())} of {len(d)}", flush=True)
        for sid, g in d.groupby("storm_id", sort=False):
            k = keep[g.index].to_numpy()
            for tk in (tracks_own, tracks_noaa):
                if sid in tk:
                    tk[sid] = tk[sid][:, k]
    d = d[keep].reset_index(drop=True)
    d = d.merge(county_land(), on="fips", how="left", validate="many_to_one")
    assert len(d) == int(keep.sum()) and d[LAND[0]].notna().all()
    print(f"{variant}: {d.storm_id.nunique()} storms, {len(d)} pairs; our forecast made {d.groupby('storm_id').own_h_before_landfall.first().median():.0f} h "
          f"before landfall (median); weather inputs' time vs ours: {((pd.to_datetime(d.syn) - d.own_t0).dt.total_seconds() / 3600).groupby(d.storm_id).first().describe()[['min', '50%', 'max']].round(1).to_dict()}", flush=True)
    du = d.assign(issued=d.own_t0 + pd.Timedelta(hours=uf.GAP_H), rc_dist_km=d.own_dist_km)
    u, _ = uf.build(du, PRED_DIR if PRED_DIR.exists() else None)
    maps = [c for c in uf.MAPS if c in u and u[c].notna().any()]
    U = uf.UNET + maps
    lz, lp = latents(d)
    d_noaa = d.copy()
    d = pd.concat([d.drop(columns=[c for c in U if c in d]), u[U], lz, lp], axis=1)
    d[lab.G_FC] = d[GEO].to_numpy()                       # the single-path geometry stands where NHC's track geometry stood
    LZ, LP = list(lz.columns), list(lp.columns)
    tn = {k: v for k, v in tracks_noaa.items() if k in set(d.storm_id)}
    sc = lab.Scorer(d)
    T = f"hm2_{variant}{sfx}"
    full = variant in ("final", "with_hurricane_models") and lead == 12 and not pc          # the other variants: only the rows needed to compare forecasts
    P = {"weather only (no storm information)": run(d, Z, {}, f"hm2_all{d.storm_id.nunique()}{sfx}", mode="weather"),
         "our path, single forecast": run(d, Z, {}, T + "_single", NOW)}
    if full:
        P["our path, Monte Carlo (200 paths)"] = run(d, Z, tracks_own, T + "_mc", NOW)
    # the pipeline's final form (fixed on 2026-12-07 before the 46-storm runs): Monte Carlo + our own wind chances
    P[OURS] = run(d, Z, tracks_own, T + "_mc", NOW + CHANCE)
    # added on 2026-12-07 after the first results: the county U-Net's land measures on top of the form above
    P[OURS_LAND] = run(d, Z, tracks_own, T + "_mc", NOW + CHANCE + LAND)
    if full:
        P["+ U-Net outlines"] = run(d, Z, tracks_own, T + "_mc", NOW + CHANCE + U)
        P["+ satellite hidden layer (24 units)"] = run(d, Z, tracks_own, T + "_mc", NOW + CHANCE + LZ)
        P["+ satellite hidden layer (8 components)"] = run(d, Z, tracks_own, T + "_mc", NOW + CHANCE + LP)
        P["single path + wind chances + U-Net outlines"] = run(d, Z, {}, T + "_single", NOW + CHANCE + U)
    P[NOAA_ROW] = run(d_noaa, Z, tn, f"hm2_all{d.storm_id.nunique()}{sfx}_noaa", mode="noaa")
    P[NOAA_LAND] = run(d_noaa, Z, tn, f"hm2_all{d.storm_id.nunique()}{sfx}_noaa", LAND, mode="noaa")
    base, top, top_land = P["weather only (no storm information)"], P[NOAA_ROW], P[NOAA_LAND]
    rows = []
    print(f"simple guess MAE {100 * np.average(np.abs(sc.naive - sc.y), weights=sc.w):.2f} (equal {100 * np.abs(sc.naive - sc.y).mean():.2f})")
    for k, p in P.items():
        vb, vt, vl = sc.versus(p, base), sc.versus(p, top), sc.versus(p, top_land)
        r = dict(variant=variant, lead=lead, model=k, storms=d.storm_id.nunique(), mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w),
                 mae_u=100 * np.abs(p - sc.y).mean(), **sc.full(p),
                 **{f"vs_weather_{a}": b for a, b in vb.items()}, **{f"vs_noaa_{a}": b for a, b in vt.items()},
                 **{f"vs_noaa_land_{a}": b for a, b in vl.items()})
        rows.append(r)
        print(f"{k:46s} MAE {r['mae_w']:.2f} (equal {r['mae_u']:.2f})  hit {r['hit_w']:.1f}  removed {r['removed_w']:.2f}  "
              f"vs weather {vb['d_removed_w']:+.2f} [{vb['d_removed_w_lo']:+.2f}, {vb['d_removed_w_hi']:+.2f}] hit {vb['d_hit_w']:+.1f} "
              f"better {vb['storms_better']}  vs NOAA {vt['d_removed_w']:+.2f} [{vt['d_removed_w_lo']:+.2f}, {vt['d_removed_w_hi']:+.2f}] "
              f"hit {vt['d_hit_w']:+.1f} better {vt['storms_better']}", flush=True)
        (HERE / "results").mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(HERE / f"results/outage2_{variant}{sfx}.csv", index=False)
    pd.DataFrame({**{k: d[k] for k in lab.KEY + ["y"]}, **P}).to_parquet(HERE / f"results/pred2_{variant}{sfx}.parquet", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
