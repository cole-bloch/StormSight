"""Context numbers for REPORT.md: version B on ALL pairs vs on the fair set E_L, A at 36 h, C2 on all pairs, and the
size of E_L per lead (share of pairs and of severe counties excluded).

    .venv/bin/python storm_surprise/context.py > storm_surprise/results/context.txt
"""
import numpy as np
import pandas as pd

from harness import HERE, SL, Lead, KEY
import score as S

rows = []
a = S.metrics(S.attach(pd.read_parquet(SL / "results/pred_A_L36.parquet")[KEY + ["y", "pred"]]))
rows.append(dict(what="A storm lead 36 h, all pairs", L=36, hit_w=a["hit_w"], rand_w=a["rand_w"], removed_w=a["removed_w"],
                 pairs=a["pairs"], severe=a["severe"]))
for L in (24, 18, 12, 6):
    ld = Lead(L)
    d = S.attach(ld.pb)
    sev = d.y.to_numpy() > 0.2
    for name, m in (("B, all pairs", None), ("B, fair set E_L", ld.E), ("B, E_L with passed counties", ld.En)):
        r = S.metrics(d, m)
        rows.append(dict(what=name, L=L, hit_w=r["hit_w"], rand_w=r["rand_w"], removed_w=r["removed_w"],
                         pairs=r["pairs"], severe=r["severe"]))
    f = SL / f"results/pred_C2_L{L}.parquet"
    if f.exists():
        c = d[KEY].merge(pd.read_parquet(f)[KEY + ["y", "pred"]], on=KEY)
        r = S.metrics(S.attach(c))
        rows.append(dict(what="C (outages as inputs), all pairs", L=L, hit_w=r["hit_w"], rand_w=r["rand_w"],
                         removed_w=r["removed_w"], pairs=r["pairs"], severe=r["severe"]))
    out = (ld.s.own_obs.fillna(0) >= 0.01).to_numpy()
    rows.append(dict(what="share excluded from E_L", L=L, pairs=round(100 * (1 - ld.E.mean()), 1),
                     severe=round(100 * (1 - ld.E[sev].mean()), 1),
                     hit_w=round(100 * out[sev].mean(), 1), rand_w=np.nan, removed_w=np.nan))
df = pd.DataFrame(rows)
df.to_csv(HERE / "results/context.csv", index=False)
print("hit_w/rand_w/removed_w in %, density-weighted. 'share excluded' row: pairs = % of all pairs not in E_L, "
      "severe = % of severe pairs not in E_L, hit_w = % of severe pairs already >= 1% out")
print(df.round(1).to_string(index=False))
