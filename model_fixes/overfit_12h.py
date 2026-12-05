"""Overfitting checks on the headline models (best XGBoost + gust fill, no outages) at 12 h, A and B.
Same checks as overfit.py / sibling_test.py (Phase 0), which were run at 36 h and 3 h only:
    forward     train on 2016-2021 storms only, predict 2022-2025 (vs LOSO on the same 2022-2025 storms)
    real-time   each storm predicted without the same-year storms that came AFTER it (a forecaster's real position)
    .venv/bin/python model_fixes/overfit_12h.py      -> model_fixes/results/overfit_12h.csv
"""
import pandas as pd

from common import HERE, ROOT, evaluate, features, forward_split, load, run_split

mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "year", "landfall_time"])
st = mt.groupby("storm_id").agg(year=("year", "first"), lf=("landfall_time", "first"))


def no_later_siblings():
    """As sibling_test.splits("future"): drop the same-year storms that made landfall after the held-out one."""
    out = []
    for h, r in st.sort_index().iterrows():
        drop = set(st[(st.year == r.year) & (st.index != h) & (st.lf > r.lf)].index)
        out.append(([h], sorted(set(st.index) - drop - {h})))
    return out

rows = []
for v, name in (("B", "L12_pc"), ("A", "L12")):
    ref = pd.read_parquet(HERE / f"results/pred_best_{v}12.parquet")
    d, tracks = load(name, table_dir=HERE / "data")
    Z = features(v == "B")
    for check, sp in (("forward: train 2016-21, test 2022-25", forward_split(d)),
                      ("real-time: no later same-year storms", no_later_siblings())):
        p = run_split(d, Z, tracks, sp)
        r = evaluate(p, ref, f"{v} 12 h {check}")
        rows.append(dict(version=v, check=check, storms=p.storm_id.nunique(), hit_w=r["hit_w"], removed_w=r["removed_w"], loso_hit_w=r["ref_hit_w"],
                         loso_removed_w=r["ref_removed_w"],
                         d_hit_w=r.get("d_hit_w"), d_removed_w=r["d_removed_w"], lo=r["d_removed_w_lo"],
                         hi=r["d_removed_w_hi"]))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(HERE / "results/overfit_12h.csv", index=False)
