"""Wind-zone step (CATE, cate/REPORT.md) for the home-made pipeline, on the storms it covers.
    .venv/bin/python homemade/cate_hm.py [variant]   -> homemade/results/cate_<variant>.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cate"))
import score as cs  # noqa: E402

KEY = ["storm_id", "fips"]


def main(variant="pictures_global_unet"):
    p = pd.read_parquet(HERE / f"results/pred2_{variant}.parquet")
    d, X, ctx = cs.frame()
    keep = d.storm_id.isin(set(p.storm_id)).to_numpy()
    d, ctx = d[keep].reset_index(drop=True), {k: v[keep] for k, v in ctx.items()}
    d["_sidx"] = d.storm_id.astype("category").cat.codes
    boot = cs.boot_counts(d._sidx.max() + 1)
    d["_mu0_y"] = cs.expected_control(d, X, "y", ~d.noaa_k34.to_numpy())
    m = d[KEY].merge(p, on=KEY, how="left", validate="one_to_one")
    rows = []
    for c in [c for c in p if c not in KEY + ["y"]]:
        r = pd.DataFrame(cs.score_model(d, X, ctx, c, m[c].to_numpy(), boot))
        rows.append(r)
        k = r[(r.context == "all counties") & (r.weights == "density-weighted") & (r.estimate == "pooled")]
        print(f"{c:48s} " + "  ".join(f"{x.kt} kt {x.recovered:.0f}% ({x.score:+.1f} [{x.score_lo:+.1f}, {x.score_hi:+.1f}])" for x in k.itertuples()), flush=True)
    pd.concat(rows).to_csv(HERE / f"results/cate_{variant}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
