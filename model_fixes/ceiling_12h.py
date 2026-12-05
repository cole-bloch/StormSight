"""12 h numbers in one place: version A (12 h before landfall) and B (12 h before the storm reaches each county),
honest vs NOT HONEST real-track ceiling, with and without the fix-3 gust fill. No observed outages.
    .venv/bin/python model_fixes/ceiling_12h.py      -> model_fixes/results/ceiling_12h.csv
"""
import pandas as pd

from common import HERE, S, features, load, loso_splits, run_split

rows = []
for name, v in (("L12", "A 12 h"), ("L12_pc", "B 12 h")):
    for data, tdir in (("as before", None), ("gusts filled", HERE / "data")):
        d, tracks = load(name, table_dir=tdir)
        splits = loso_splits(d.storm_id.unique())
        for kind, kw in (("honest", {}), ("ceiling (real track)", {"truetrack": True})):
            p = run_split(d, features("_pc" in name), tracks, splits, **kw)
            p.to_parquet(HERE / f"results/pred_12h_{name}_{data.replace(' ', '_')}_{kind.split()[0]}.parquet", index=False)
            m = S.metrics(S.attach(p[["storm_id", "fips", "y", "pred"]]))
            rows.append(dict(version=v, data=data, kind=kind, **m))
            print(f"{v}, {data}, {kind}: {S.fmt(m)}", flush=True)
pd.DataFrame(rows).to_csv(HERE / "results/ceiling_12h.csv", index=False)
