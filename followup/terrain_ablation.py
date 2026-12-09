"""Ablation of the county U-Net's output, one terrain type at a time (XGBoost only).

The final model uses nine land measures built from the county U-Net's maps. Here the whole model is retrained
leave-one-storm-out (as the headline) with:
    add one    the final model WITHOUT any land measure, plus the county share of ONE terrain type (or tree height)
    all types  ... plus the shares of every terrain type and tree height (instead of the nine measures)
    both       the final model plus every terrain share
    drop one   the final model without one of its nine land measures
Paired differences against the model without land measures and against the final model (storm bootstrap).

    .venv/bin/python followup/terrain_ablation.py -> followup/results/ablation_terrain.csv
"""
import time

import numpy as np
import pandas as pd

import fu as C

NICE = {"tree": "Trees", "shrub": "Shrubland", "grass": "Grassland", "crop": "Cropland", "built_up": "Built-up", "bare": "Bare ground",
        "water": "Open water", "wetland": "Wetland (herbaceous)", "height_all": "Mean tree height"}
d, tracks, Z = C.final()
ct = pd.read_parquet(C.HERE / "results/county_terrain.parquet")
T = [c for c in NICE if ct[f"u_{c}"].std() > 0]
d = d.merge(ct[["fips"] + [f"u_{c}" for c in T]].rename(columns={f"u_{c}": f"terr_{c}" for c in T}), on="fips", how="left", validate="many_to_one")
assert d[[f"terr_{c}" for c in T]].notna().all().all()
sc = C.lab.Scorer(d)
H = C.headline(d, Z, tracks)
BASE, TB = C.NOW + C.CHANCE, C.T + "_mc"
cfg = {("add one", NICE[c]): dict(extra=BASE + [f"terr_{c}"]) for c in T}
cfg[("all types", "All terrain shares and tree height (instead of the nine measures)")] = dict(extra=BASE + [f"terr_{c}" for c in T])
cfg[("both", "Nine measures plus all terrain shares")] = dict(extra=BASE + C.LAND + [f"terr_{c}" for c in T])
for c in C.LAND:
    cfg[("drop one", c.replace("land_u_", ""))] = dict(extra=BASE + [x for x in C.LAND if x != c])
import sys
if "--dry" in sys.argv:
    print(list(cfg)); print(d[[c for c in d if c.startswith('terr_')]].describe().T.round(3)); sys.exit()
f = C.HERE / "results/ablation_terrain.csv"
rows = pd.read_csv(f).to_dict("records") if f.exists() else []
done = {(r["kind"], r["what"]) for r in rows}
for (kind, what), kw in cfg.items():
    if (kind, what) in done:
        continue
    t0 = time.time()
    p = C.run(d, Z, tracks, TB, **kw)
    r = C.score_row(sc, p, H["no_land"], kind=kind, what=what)
    r = {"vs_no_land_" + k[2:] if k.startswith("d_") else k: v for k, v in r.items()}
    v = sc.versus(p, H["final"])
    r.update({f"vs_final_{k[2:]}": v[k] for k in ("d_removed_w", "d_removed_w_lo", "d_removed_w_hi", "d_hit_w", "d_hit_w_lo", "d_hit_w_hi")})
    rows.append(r)
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"{kind:9s} {what:62s} removed {r['removed_w']:.2f} hit {r['hit_w']:.1f}  vs no land {r['vs_no_land_removed_w']:+.2f} [{r['vs_no_land_removed_w_lo']:+.2f}, "
          f"{r['vs_no_land_removed_w_hi']:+.2f}]  vs final {r['vs_final_removed_w']:+.2f}  ({time.time() - t0:.0f} s)", flush=True)
