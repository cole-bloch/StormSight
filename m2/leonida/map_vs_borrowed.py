"""Compare place features read from the map with those borrowed from counterpart counties, and rerun the model.
Run from the repo root after map_features.py and synthetic_seasons.py: python m2/leonida/map_vs_borrowed.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from m2.data import pairs, split, HAZARD, STATIC      # noqa: E402
from m2.run import train_ensemble, draw              # noqa: E402

HERE = Path(__file__).parent
COLS = ["tree_canopy_pct", "nlcd_forest_pct", "nlcd_developed_pct", "nlcd_wetland_pct", "coastal"]
rows = pd.read_parquet(HERE / "synthetic_seasons_rows.parquet")
lib = pd.read_csv(HERE / "synthetic_seasons_library.csv"); lib["event"] = np.arange(len(lib))
mp = pd.read_csv(HERE / "map_features.csv").set_index("region")
names = list(rows.region.unique()[:6])
b = rows.drop_duplicates("region").set_index("region").loc[names, COLS]
cmp = pd.concat({"borrowed": b, "map": mp.loc[names, COLS]}, axis=1).swaplevel(axis=1).sort_index(axis=1).round(0)
print(cmp.to_string(), "\n")
train, _ = split(); P = pairs(); nets, sc = train_ensemble(P, train)
rec = []
for name, off in (("Ian", 0), ("Ian", 100), ("Michael", 0), ("Irma", 0)):
    f = rows[rows.event == lib[(lib.name == name) & (lib.offset_km == off)].event.iloc[0]].reset_index(drop=True)
    g = f.copy(); g[COLS] = mp.loc[f.region, COLS].to_numpy()
    for lab, x in (("borrowed", f), ("map", g)):
        S, _, _ = draw(nets, sc, [x[HAZARD + STATIC]] * 400, np.array(["x"] * 6), np.random.default_rng(0))
        rec.append({"case": f"{name} {off:+d} km", "features": lab, "state": np.median(S.mean(1)), **dict(zip(names, np.median(S, 0)))})
out = pd.DataFrame(rec).round(2); out.to_csv(HERE / "map_vs_borrowed.csv", index=False)
pd.set_option("display.width", 250); print(out.to_string(index=False))
