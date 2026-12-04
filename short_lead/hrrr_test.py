"""Phase 3: do honest HRRR forecast gusts help at short leads? (version A, storm lead; leads <= 18 h)

    .venv/bin/python short_lead/hrrr_test.py [--leads 18,12,9,6,3] [--kinds hourly,synoptic] [--per-county]

For each lead and HRRR run choice (hourly_features.run_for): add hr_* county features (hrrr_features.py) to the
version's table -> data/table_L{H}[_pc]_hr{kind}.parquet, run the best XGBoost with those extra inputs, and a placebo
with hr_* shuffled between counties within each storm (seed 0). Training storms get the same honest HRRR run at the
same lead (as Anthony did for GEFS).

Keep rule, fixed before any result (PLAN.md Phase 3): keep HRRR at a lead only if ALL hold, against the same lead
without HRRR:
  1. paired bootstrap over storms: 95% interval of the gain in density-weighted error removed is above 0, and the
     density-weighted hit rate does not fall
  2. the error-removed gain is positive in both the 2016-2019 storms and the 2020-2025 storms
  3. placebo: the shuffled version keeps less than half of the gain
Writes results/hrrr_test.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
from hrrr_features import HR, county_features, run_for  # noqa: E402
from run_model import run  # noqa: E402

OUT = HERE / "results/hrrr_test.csv"


def add_hrrr(L, kind, pc=False):
    base = f"L{L}" + ("_pc" if pc else "")
    f = HERE / f"data/table_{base}_hr{kind}.parquet"
    if f.exists():
        return f"{base}_hr{kind}"
    d = pd.read_parquet(HERE / f"data/table_{base}.parquet")
    d[HR] = np.nan
    t0 = time.time()
    for (sid, iss), g in d[d.issued.notna()].groupby(["storm_id", "issued"]):
        init, hz = run_for(iss, kind)
        assert init <= pd.Timestamp(iss) - pd.Timedelta(hours=2)
        d.loc[g.index, HR] = county_features(sid, init, hz, g.fips.to_numpy())
        print(f"  L{L} {kind} {sid} run {init:%Y-%m-%d %H}Z +{hz} h ({time.time() - t0:.0f} s)", flush=True)
    d.to_parquet(f, index=False)
    return f"{base}_hr{kind}"


def placebo(name, seed=0):
    d = pd.read_parquet(HERE / f"data/table_{name}.parquet")
    rng = np.random.default_rng(seed)
    for _, idx in d.groupby("storm_id").groups.items():
        idx = np.asarray(idx)
        d.loc[idx, HR] = d.loc[rng.permutation(idx), HR].to_numpy()
    d.to_parquet(HERE / f"data/table_{name}_placebo.parquet", index=False)
    return f"{name}_placebo"


def main(leads, kinds, pc=False):
    v = "B" if pc else "A"
    rows = []
    for L in leads:
        base = f"L{L}" + ("_pc" if pc else "")
        ref = S.attach(pd.read_parquet(HERE / f"results/pred_{v}_L{L}.parquet"))
        old = ref.year <= 2019
        for kind in kinds:
            nm = add_hrrr(L, kind, pc)
            cover = pd.read_parquet(HERE / f"data/table_{nm}.parquet").hr_gust_max.notna().mean()
            real = S.attach(run(nm, tracks=base, out=f"{v}_L{L}_hr{kind}", extra=HR))
            plc = S.attach(run(placebo(nm), tracks=base, out=f"{v}_L{L}_hr{kind}_placebo", extra=HR))
            c, m, _ = S.compare(real, ref)
            cp, _, _ = S.compare(plc, ref)
            c_old, _, _ = S.compare(real, ref, mask=old.to_numpy())
            c_new, _, _ = S.compare(real, ref, mask=~old.to_numpy())
            keep = (c["d_removed_w_lo"] > 0 and c["d_hit_w"] >= 0 and c_old["d_removed_w"] > 0
                    and c_new["d_removed_w"] > 0 and cp["d_removed_w"] < 0.5 * c["d_removed_w"])
            rows.append(dict(version=v, lead=L, kind=kind, coverage=cover, hit_w=m["hit_w"], removed_w=m["removed_w"],
                             hit_u=m["hit_u"], rho=m["rho"], auc=m["auc"], **c,
                             d_removed_w_2016_19=c_old["d_removed_w"], d_removed_w_2020_25=c_new["d_removed_w"],
                             d_hit_w_2016_19=c_old["d_hit_w"], d_hit_w_2020_25=c_new["d_hit_w"],
                             placebo_d_removed_w=cp["d_removed_w"], placebo_d_hit_w=cp["d_hit_w"], keep=keep))
            r = rows[-1]
            print(f"{v} L{L} {kind}: coverage {cover:.0%}; d_hit_w {r['d_hit_w']:+.1f} [{r['d_hit_w_lo']:+.1f},{r['d_hit_w_hi']:+.1f}] "
                  f"d_removed_w {r['d_removed_w']:+.2f} [{r['d_removed_w_lo']:+.2f},{r['d_removed_w_hi']:+.2f}] "
                  f"old/new {r['d_removed_w_2016_19']:+.2f}/{r['d_removed_w_2020_25']:+.2f} placebo {r['placebo_d_removed_w']:+.2f} "
                  f"-> {'KEEP' if keep else 'drop'}", flush=True)
    new = pd.DataFrame(rows)
    if OUT.exists():
        o = pd.read_csv(OUT)
        new = pd.concat([o[~((o.version == v) & o.lead.isin(leads) & o.kind.isin(kinds))], new], ignore_index=True)
    new.to_csv(OUT, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", default="18,12,9,6,3")
    ap.add_argument("--kinds", default="hourly,synoptic")
    ap.add_argument("--per-county", action="store_true")
    a = ap.parse_args()
    main([int(x) for x in a.leads.split(",")], a.kinds.split(","), a.per_county)
