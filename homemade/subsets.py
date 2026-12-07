"""Ours against the NOAA-fed model on subsets of storms raised by the audit (homemade/REPORT.md, leak checks).

    without storms read at their first picture   the tracker has just been handed the storm's position there
    storms with the same observation time        our picture time equals the data time behind NOAA's advisory
    .venv/bin/python homemade/subsets.py [variant]   -> homemade/results/subsets_<variant>.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

lab = R.lab


def main(variant="pictures_global_unet"):
    d, _, _ = lab.load("L12")
    own = pd.read_parquet(HERE / f"data/own_{variant}.parquet")
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    p = pd.read_parquet(HERE / f"results/pred2_{variant}.parquet")
    assert (p.storm_id.values == d.storm_id.values).all() and (p.fips.values == d.fips.values).all()
    rd = pd.read_parquet(R.ROOT / "data/satellite/test_predictions.parquet", columns=["storm_id", "time"])
    early = HERE / "data/readings_2016_2017.parquet"
    if early.exists():
        rd = pd.concat([pd.read_parquet(early, columns=["storm_id", "time"]), rd])
    first = d.storm_id.map(rd.groupby("storm_id").time.min())
    S = {"all storms": pd.Series(True, index=d.index),
         "without storms read at their first picture": d.own_t0 > first,
         "storms with the same observation time as NOAA": d.own_t0 == pd.to_datetime(d.syn)}
    rows = []
    for name, m in S.items():
        g, q = d[m].reset_index(drop=True), p[m.to_numpy()].reset_index(drop=True)
        sc = lab.Scorer(g)
        for ours, noaa in ((R.OURS, R.NOAA_ROW), (R.OURS_LAND, R.NOAA_ROW), (R.OURS_LAND, R.NOAA_LAND)):
            a, b = q[ours].to_numpy(), q[noaa].to_numpy()
            v = sc.versus(a, b)
            rows.append(dict(subset=name, storms=g.storm_id.nunique(), ours=ours, noaa=noaa, ours_removed=sc.full(a)["removed_w"], ours_hit=sc.full(a)["hit_w"],
                             noaa_removed=sc.full(b)["removed_w"], noaa_hit=sc.full(b)["hit_w"], diff=v["d_removed_w"], lo=v["d_removed_w_lo"], hi=v["d_removed_w_hi"]))
            print(f"{name:46s} {rows[-1]['storms']:3d} storms  {ours[:30]:30s} {rows[-1]['ours_removed']:.1f} / {rows[-1]['ours_hit']:.1f}   vs {noaa[-30:]:30s} "
                  f"{rows[-1]['noaa_removed']:.1f} / {rows[-1]['noaa_hit']:.1f}   {v['d_removed_w']:+.1f} ({v['d_removed_w_lo']:+.1f} to {v['d_removed_w_hi']:+.1f})", flush=True)
    pd.DataFrame(rows).to_csv(HERE / f"results/subsets_{variant}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
