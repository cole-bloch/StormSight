"""Phase 0b follow-up 2: is the season-out loss at 3 h from FUTURE same-season storms (leakage) or from EARLIER ones
(legitimate: they were over before the forecast)? Splits per storm h:
    no-future-siblings   train = all storms except h and the same-year storms that made landfall AFTER h
    no-past-siblings     train = all storms except h and the same-year storms that made landfall BEFORE h
Run at A 36 h, B 3 h and C 3 h (C with its own nested surprise fits).
    .venv/bin/python model_fixes/sibling_test.py      -> results/sibling_test.csv
"""
import pandas as pd

from common import HERE, ROOT, evaluate, features, load, ref, run_C, run_split, save_rows, show

mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "year", "landfall_time"])
st = mt.groupby("storm_id").agg(year=("year", "first"), lf=("landfall_time", "first"))


def splits(kind):
    out = []
    for h, r in st.sort_index().iterrows():
        sib = st[(st.year == r.year) & (st.index != h)]
        drop = set(sib[sib.lf > r.lf].index if kind == "future" else sib[sib.lf < r.lf].index)
        out.append(([h], sorted(set(st.index) - drop - {h})))
    return out


rows = []
for kind in ("future", "past"):
    for v, L, nm in (("A", 36, "L36"), ("B", 3, "L3_pc")):
        d, tr = load(nm)
        p = run_split(d, features(v == "B"), tr, splits(kind))
        rows.append(evaluate(p, ref(v, L), f"no-{kind}-siblings {v}{L}"))
        print(show(rows[-1]), flush=True)
        save_rows(rows, "sibling_test")
    p, _ = run_C(3, splits(kind), tag=f" no-{kind}-siblings")
    p.to_parquet(HERE / f"results/pred_sibling_{kind}_C3.parquet", index=False)
    rows.append(evaluate(p, ref("C", 3), f"no-{kind}-siblings C3"))
    print(show(rows[-1]), flush=True)
    save_rows(rows, "sibling_test")
