"""Ablation of the final outage model, by group of inputs (XGBoost only).

Every row retrains the whole model leave-one-storm-out (four XGBoost versions x 5 seeds, 200 simulated paths), exactly
as the headline, with one change:
    drop   the final model without one group of inputs               -> what the group adds on top of everything else
    alone  a model given ONLY that group                              -> what the group can explain by itself
    build  groups added one after another, from nothing to the final model
Differences are paired with the final model on the same storms (storm bootstrap, 1000 draws).

    .venv/bin/python followup/ablation.py [drop|alone|build ...] -> followup/results/ablation_groups.csv
"""
import sys
import time

import numpy as np
import pandas as pd

import fu as C

d, tracks, Z = C.final()
Zo = [c for c in Z if c not in C.NHC]
sc = C.lab.Scorer(d)
H = C.headline(d, Z, tracks)
STORM = C.NOW + C.CHANCE
ALL_EXTRA = C.NOW + C.CHANCE + C.LAND
TB = C.T + "_mc"
ZG = {g: c for g, c in C.GROUPS.items() if c[0] in Zo}
assert sorted(sum(ZG.values(), [])) == sorted(Zo), set(Zo) ^ set(sum(ZG.values(), []))


def cfg_drop():
    out = {}
    for g, cols in ZG.items():
        out[g] = dict(extra=ALL_EXTRA, drop=cols)
    out["Storm path (5 track measures)"] = dict(extra=ALL_EXTRA, mode="weather")
    out["Storm strength now"] = dict(extra=C.CHANCE + C.LAND)
    out["Chance of strong wind"] = dict(extra=C.NOW + C.LAND)
    out["County U-Net land measures"] = dict(extra=C.NOW + C.CHANCE)
    out["All storm inputs (path, strength, wind chances)"] = dict(extra=C.LAND, mode="weather")
    out["All county inputs (everything that does not change with the storm)"] = dict(
        extra=C.NOW + C.CHANCE, drop=[c for g in ("County size", "Utilities", "Social vulnerability", "Power lines", "Coast and elevation", "Outage history") for c in ZG[g]])
    out["Gust forecast and soil moisture (all weather-model inputs)"] = dict(extra=ALL_EXTRA, drop=ZG["Gust forecast (weather model)"] + ZG["Soil moisture"])
    return out


def cfg_alone():
    out = {}
    for g, cols in ZG.items():
        out[g] = dict(drop=[c for c in Zo if c not in cols], mode="weather")
    out["Storm path (5 track measures)"] = dict(drop=Zo)
    out["Storm strength now"] = dict(drop=Zo, extra=C.NOW, mode="weather")
    out["Chance of strong wind"] = dict(drop=Zo, extra=C.CHANCE, mode="weather")
    out["County U-Net land measures"] = dict(drop=Zo, extra=C.LAND, mode="weather")
    out["All storm inputs (path, strength, wind chances)"] = dict(drop=Zo, extra=STORM)
    return out


def cfg_build():
    order = ["Outage history", "County size", "Utilities", "Social vulnerability", "Power lines", "Coast and elevation", "Soil moisture",
             "Gust forecast (weather model)"]
    out, have = {}, []
    for g in order:
        have = have + ZG[g]
        out[f"+ {g}"] = dict(drop=[c for c in Zo if c not in have], mode="weather")
    out["+ Storm path (5 track measures)"] = dict()
    out["+ Storm strength now"] = dict(extra=C.NOW)
    out["+ Chance of strong wind"] = dict(extra=C.NOW + C.CHANCE)
    out["+ County U-Net land measures"] = dict(extra=ALL_EXTRA)
    return out


def main(kinds):
    f = C.HERE / "results/ablation_groups.csv"
    rows = pd.read_csv(f).to_dict("records") if f.exists() else []
    done = {(r["kind"], r["group"]) for r in rows}
    preds = {}
    for kind in kinds:
        for g, kw in {"drop": cfg_drop, "alone": cfg_alone, "build": cfg_build}[kind]().items():
            t0 = time.time()
            p = C.run(d, Z, tracks, TB, **kw)
            preds[f"{kind}|{g}"] = p
            if (kind, g) in done:
                continue
            r = C.score_row(sc, p, H["final"], kind=kind, group=g, n_inputs=len([c for c in Zo if c not in kw.get("drop", [])]) + len(kw.get("extra", [])) + (0 if kw.get("mode") == "weather" else 5))
            vw = sc.versus(p, H["weather"])
            r.update(vs_weather=vw["d_removed_w"], vs_weather_lo=vw["d_removed_w_lo"], vs_weather_hi=vw["d_removed_w_hi"])
            rows.append(r)
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"{kind:5s} {g:70s} removed {r['removed_w']:.2f} hit {r['hit_w']:.1f}  vs final {r['d_removed_w']:+.2f} [{r['d_removed_w_lo']:+.2f}, {r['d_removed_w_hi']:+.2f}] "
                  f"hit {r['d_hit_w']:+.1f} [{r['d_hit_w_lo']:+.1f}, {r['d_hit_w_hi']:+.1f}]  ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame({"storm_id": d.storm_id, "fips": d.fips, **preds}).to_parquet(C.HERE / f"results/ablation_pred_{'_'.join(kinds)}.parquet", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["drop", "alone", "build"])
