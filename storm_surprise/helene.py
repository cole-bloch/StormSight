"""Helene check (PLAN.md section 4): North Carolina's fair-set pairs (E_L: storm not there yet, < 1% out) at 24 and
12 h, version B vs every variant. Mean absolute error (plain and density-weighted), mean forecast vs mean truth.

    .venv/bin/python storm_surprise/helene.py > storm_surprise/results/helene.txt
"""
import numpy as np
import pandas as pd

from harness import HERE, KEY, Lead

SID, STATE = "AL092024", "37"
rows = []
for L in (24, 12):
    lead = Lead(L)
    m = lead.E & (lead.pb.storm_id == SID).to_numpy() & lead.pb.fips.str.startswith(STATE).to_numpy()
    sur = lead.pair_sur("")[m]
    y, w = lead.pb.y.to_numpy()[m], lead.w[m]
    preds = {"B": lead.pb.pred.to_numpy()[m]}
    for v in ("U0", "U1", "U2", "M", "Mn"):
        p = lead.pb[KEY].merge(pd.read_parquet(HERE / f"results/pred_{v}_L{L}.parquet")[KEY + ["pred"]], on=KEY,
                               how="left")
        preds[v] = p.pred.to_numpy()[m]
    for v, p in preds.items():
        rows.append(dict(L=L, variant=v, pairs=int(m.sum()), with_passed=int((lead.s.n_passed.to_numpy()[m] > 0).sum()),
                         S1=float(np.median(sur[:, 1])), S2=float(np.median(sur[:, 3])),
                         mae=float(np.abs(p - y).mean()), mae_w=float(np.average(np.abs(p - y), weights=w)),
                         mean_pred=float(p.mean()), mean_y=float(y.mean()), severe=int((y > 0.2).sum())))
df = pd.DataFrame(rows)
df.to_csv(HERE / "results/helene_nc.csv", index=False)
print(f"Helene ({SID}), North Carolina, fair set E_L (no outage yet at forecast time)")
print("S1/S2 = median storm surprise over these pairs (log10 observed/predicted in passed counties; 0 = as predicted)")
print(df.round(3).to_string(index=False))
