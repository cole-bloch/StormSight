"""A sharper ordinary-day outage history: how a county fares when the weather is bad around it.

cnn/history_features.py summarises each county's outages on ordinary days of the two years before a storm, which
was the most useful honest input after the county data. Those summaries mix two things: weather-driven outages
(thunderstorms, wind) and everything else (equipment, accidents). A hurricane is a weather event, so here we
separate them, still using only days before the storm and never days inside any of the 46 hurricane windows:

    event days   the 5% of ordinary days in the window on which the county's STATE as a whole had the most
                 customers out (customer-weighted share over the state's counties in our table)
    h2_evt_mean  the county's mean share out on event days       h2_evt_max   its worst event day
    h2_evt_rel   log ratio of the county's event-day mean to its state's (fragile vs sturdy within the state)
    h2_quiet_mean  mean share out on the other days (non-weather background)
    h2_corr      correlation of the county's daily share out with its state's (how weather-driven its outages are)
    h2_persist   of days with more than 1% out, the share followed by another such day (slow restoration)
    h2_mean_1y, h2_recent90   mean share out in the last 365 / 90 days       h2_mean_all   over all earlier days
    h2_ndays     days with any EAGLE-I record in the window (a coverage measure)

    .venv/bin/python cnn/history2_features.py      -> data/processed/cnn/history2_storm_county.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import outage_pipeline as op

CNN = op.PROC / "cnn"
H2 = ["h2_evt_mean", "h2_evt_max", "h2_evt_rel", "h2_quiet_mean", "h2_corr", "h2_persist", "h2_mean_1y", "h2_recent90",
      "h2_mean_all", "h2_ndays"]


def main():
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    cust = d.drop_duplicates("fips").set_index("fips").customers
    daily = pd.read_parquet(CNN / "eaglei_daily.parquet").dropna(subset=["out"])
    daily = daily[daily.fips.isin(cust.index)]
    M = daily.pivot(index="day", columns="fips", values="out").reindex(columns=cust.index)
    M = M.reindex(pd.date_range(M.index.min(), M.index.max()))
    seen = M.notna().to_numpy()
    F = np.nan_to_num((M / cust).clip(0, 1).to_numpy(), nan=0.0)             # no record = no outage reported
    days, fips = M.index, np.array(M.columns)
    wins = d.drop_duplicates("storm_id")[["storm_id", "win_start", "win_end"]]
    ordinary = np.ones(len(days), bool)
    for _, w in wins.iterrows():
        ordinary &= ~((days >= w.win_start.floor("D")) & (days <= w.win_end))
    state = np.array([f[:2] for f in fips])
    cw = cust.to_numpy()
    col = {f: i for i, f in enumerate(fips)}
    rows = []
    for _, w in wins.iterrows():
        end = w.win_start.floor("D")
        win = ordinary & (days >= end - pd.Timedelta(days=730)) & (days < end)
        allp = ordinary & (days < end)
        g = d[d.storm_id == w.storm_id]
        if win.sum() < 30:
            rows += [{"storm_id": w.storm_id, "fips": f} for f in g.fips]
            continue
        Fw, dw = F[win], days[win]
        sig = {s: (Fw[:, state == s] * cw[state == s]).sum(1) / cw[state == s].sum() for s in np.unique(state)}
        last365, last90 = dw >= end - pd.Timedelta(days=365), dw >= end - pd.Timedelta(days=90)
        for f in g.fips:
            j = col[f]
            v, s = Fw[:, j], sig[f[:2]]
            ev = s >= np.quantile(s, 0.95)
            big = v > 0.01
            rows.append({"storm_id": w.storm_id, "fips": f, "h2_evt_mean": v[ev].mean(), "h2_evt_max": v[ev].max(),
                         "h2_evt_rel": np.log((v[ev].mean() + 1e-4) / (s[ev].mean() + 1e-4)), "h2_quiet_mean": v[~ev].mean(),
                         "h2_corr": np.corrcoef(v, s)[0, 1] if v.std() > 0 and s.std() > 0 else 0.0,
                         "h2_persist": (big[:-1] & big[1:]).sum() / max(big[:-1].sum(), 1),
                         "h2_mean_1y": v[last365].mean() if last365.any() else np.nan,
                         "h2_recent90": v[last90].mean() if last90.any() else np.nan,
                         "h2_mean_all": F[allp, j].mean(), "h2_ndays": seen[win, j].sum()})
    h = pd.DataFrame(rows)
    h.to_parquet(CNN / "history2_storm_county.parquet", index=False)
    print(h[H2].describe().T.round(4).to_string())


if __name__ == "__main__":
    main()
