"""Wind-zone effect recovered (CATE, see cate/REPORT.md) for the finalists.   -> results/cate_final.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cate"))
import score as cs  # noqa: E402

KEY = ["storm_id", "fips"]


def main(tables=("L12_pc", "L6_pc", "L12")):
    d, X, ctx = cs.frame()
    d["_sidx"] = d.storm_id.astype("category").cat.codes
    boot = cs.boot_counts(d._sidx.max() + 1)
    d["_mu0_y"] = cs.expected_control(d, X, "y", ~d.noaa_k34.to_numpy())
    rows = []
    for t in tables:
        p = pd.read_parquet(HERE / f"results/pred_final_{t}.parquet")
        m = d[KEY].merge(p, on=KEY, how="left", validate="one_to_one")
        for c in [c for c in p if c not in KEY + ["y"]]:
            assert m[c].notna().all()
            r = pd.DataFrame(cs.score_model(d, X, ctx, c, m[c].to_numpy(), boot)).assign(table=t)
            rows.append(r)
            k = r[(r.context == "all counties") & (r.weights == "density-weighted") & (r.estimate == "pooled")]
            print(f"{t:7s} {c:36s} " + "  ".join(f"{x.kt} kt {x.recovered:.0f}% (score {x.score:+.1f} [{x.score_lo:+.1f}, {x.score_hi:+.1f}])"
                                                 for x in k.itertuples()), flush=True)
    pd.concat(rows).to_csv(HERE / "results/cate_final.csv", index=False)


if __name__ == "__main__":
    main()
