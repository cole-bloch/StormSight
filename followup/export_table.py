"""Write the headline model's table and predictions to plain parquet, for the scripts that may not load XGBoost.
    .venv/bin/python followup/export_table.py -> followup/data/table.parquet, headline_pred.parquet"""
import time

import numpy as np
import pandas as pd

import fu as C

t0 = time.time()
d, tracks, Z = C.final()
P = C.headline(d, Z, tracks)
print(f"loaded + headline rows in {time.time() - t0:.0f} s")
sc = C.lab.Scorer(d)
for k, p in P.items():
    print(k, {a: round(b, 2) for a, b in sc.full(p).items() if a in ("hit_w", "removed_w")})
noaa = pd.read_parquet(C.ROOT / f"homemade/results/pred2_{C.V}.parquet")
assert (noaa.storm_id.values == d.storm_id.values).all() and (noaa.fips.values == d.fips.values).all()
print("check vs saved final:", float(np.abs(noaa["+ county U-Net land measures (final)"].to_numpy() - P["final"]).max()))
d = d.assign(naive=sc.naive, w=sc.w)
d.to_parquet(C.HERE / "data/table.parquet", index=False)
pd.DataFrame({"storm_id": d.storm_id, "fips": d.fips, "y": d.y, "w": sc.w, "naive": sc.naive, "weather": P["weather"], "stormsight": P["final"],
              "stormsight_no_land": P["no_land"], "noaa_fed": noaa["NOAA's hurricane forecast (recommended model)"].to_numpy(),
              "single_path": noaa["our path, single forecast"].to_numpy()}).to_parquet(C.HERE / "data/headline_pred.parquet", index=False)
(C.HERE / "data/Z.txt").write_text("\n".join(Z))
print(d.shape, [c for c in d.columns if d[c].dtype == object][:20])
