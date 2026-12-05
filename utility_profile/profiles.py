"""Step 5: utility and county weather profiles per storm (PLAN.md section 4; definitions fixed before scoring).

County-day table (ordinary days only):
    frac   daily max customers out / customers (0 if EAGLE-I has no record that day), clip 0-1
    dur    hours with >= 1% out (15-min records x 0.25 h)
    gust   max daily gust (kt) of the county's stations on day d and d-1; rain = their mean precip on d and d-1 (in)
    kept   day >= the county's first EAGLE-I record (coverage grew 2014-2016), not one of the 9 EAGLE-I gap days
           (< 20% of the 61-day median record count), not inside any of the 46 storm windows, gust measured
For storm s only days before s's window are used. Profile of a unit (utility u or county c), customer-weighted
over its counties' days:
    calm    mean frac, gust < 20 kt              g30   mean frac, 30 <= gust < 40      g40   mean frac, gust >= 40
    slope   weighted OLS slope of log10(frac + 1e-4) on gust, gust >= 20
    rain    mean frac, rain >= 2 in and gust < 30, minus calm
    restore weighted median dur on days with frac >= 1%           n40   number of (county-)days with gust >= 40
Shrinkage (n = county-days in the set): utility value -> (n * u + 20 * state) / (n + 20) (the utility's state = its
customer-weighted main state); county value -> (n * c + 20 * utility) / (n + 20). n40 is not shrunk.
County -> utility: mode of inputs_pairs utility_id over the county's rows.

    .venv/bin/python utility_profile/profiles.py   -> data/profiles.parquet (storm_id, fips, u_*, c_*),
                                                      results/utility_profile_full.csv (all days, for the report)
"""
import time

import numpy as np
import pandas as pd

from harness import HERE, KEY, ROOT

K = 20
F = ["calm", "g30", "g40", "slope", "rain", "restore", "n40"]


def base():
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet",
                         columns=KEY + ["customers", "win_start", "win_end"])
    ip = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet",
                         columns=KEY + ["utility_id", "dominant_utility", "state"])
    cust = mt.drop_duplicates("fips").set_index("fips").customers
    util = ip.groupby("fips").utility_id.agg(lambda s: s.mode().iloc[0])
    state = ip.groupby("fips").state.first()
    names = ip.groupby("utility_id").dominant_utility.agg(lambda s: s.mode().iloc[0] if s.notna().any() else "")
    e = pd.read_parquet(HERE / "data/eaglei_daily.parquet")
    first = e.groupby("fips").day.min()
    r = pd.read_parquet(HERE / "data/eaglei_records_per_day.parquet").set_index("day").records
    r = r.reindex(pd.date_range("2014-11-01", "2025-12-31"), fill_value=0)
    gap = set(r.index[r < 0.2 * r.rolling(61, center=True, min_periods=10).median()])
    w = pd.read_parquet(HERE / "data/county_weather.parquet", columns=["fips", "day", "gust", "rain"])
    w = w[w.gust.notna() & (w.day >= "2014-11-01")]
    d = w.merge(e[["fips", "day", "out", "n15_ge1pct"]], on=["fips", "day"], how="left")
    d = d[d.fips.isin(cust.index) & (d.day >= d.fips.map(first)) & ~d.day.isin(gap)]
    wins = mt.drop_duplicates("storm_id")[["storm_id", "win_start", "win_end"]]
    storm_day = np.zeros(len(d), bool)
    for _, x in wins.iterrows():
        storm_day |= ((d.day >= x.win_start.floor("D")) & (d.day <= x.win_end)).to_numpy()
    d = d[~storm_day].reset_index(drop=True)
    c = d.fips.map(cust).to_numpy(float)
    d["frac"] = (d.out.fillna(0).to_numpy() / c).clip(0, 1).astype(np.float32)
    d["dur"] = (d.n15_ge1pct.fillna(0) * 0.25).astype(np.float32)
    d["cust"] = c
    d["util"] = d.fips.map(util)
    d["state"] = d.fips.map(state)
    return d[["fips", "day", "frac", "dur", "gust", "rain", "cust", "util", "state"]], wins, names


def _wmed(df, unit):
    """Customer-weighted median of dur per unit."""
    df = df.sort_values([unit, "dur"])
    cw = df.groupby(unit).cust.cumsum()
    tot = df[unit].map(df.groupby(unit).cust.sum())
    return df[cw >= 0.5 * tot].groupby(unit).dur.first()


def stats(d, unit):
    """Raw (unshrunk) value and n per feature for each unit; county-level uses weight 1 within a county anyway."""
    out = {}
    g = d.gust.to_numpy()
    sets = {"calm": g < 20, "g30": (g >= 30) & (g < 40), "g40": g >= 40,
            "rainset": (d.rain.to_numpy() >= 2) & (g < 30)}
    for k, m in sets.items():
        x = d[m]
        s = (x.frac * x.cust).groupby(x[unit]).sum() / x.cust.groupby(x[unit]).sum()
        out[k] = (s, x.groupby(unit).size())
    x = d[g >= 20].assign(ly=lambda t: np.log10(t.frac + 1e-4))
    a = x.assign(wx=x.cust * x.gust, wy=x.cust * x.ly, wxy=x.cust * x.gust * x.ly, wxx=x.cust * x.gust ** 2)
    S = a.groupby(unit)[["cust", "wx", "wy", "wxy", "wxx"]].sum()
    den = S.cust * S.wxx - S.wx ** 2
    out["slope"] = ((S.cust * S.wxy - S.wx * S.wy) / den.where(den > 0), x.groupby(unit).size())
    x = d[d.frac >= 0.01]
    out["restore"] = (_wmed(x, unit), x.groupby(unit).size())
    out["n40"] = (d[g >= 40].groupby(unit).size().astype(float), None)
    return out


def shrink(raw, n, prior):
    n = n.reindex(prior.index).fillna(0)
    r = raw.reindex(prior.index)
    return ((n * r.fillna(0) + K * prior) / (n + K)).where(n > 0, prior)


def profile(d):
    """u_* per utility and c_* per county from the county-day rows d."""
    st, ut, ct = stats(d, "state"), stats(d, "util"), stats(d, "fips")
    u_state = d.groupby(["util", "state"]).cust.sum().reset_index().sort_values("cust").groupby("util").state.last()
    c_util = d.groupby("fips").util.first()
    U, C = pd.DataFrame(index=u_state.index), pd.DataFrame(index=c_util.index)
    for k in ("calm", "g30", "g40", "rainset", "slope", "restore"):
        sv = st[k][0]
        U[k] = shrink(ut[k][0], ut[k][1], u_state.map(sv))
        C[k] = shrink(ct[k][0], ct[k][1], c_util.map(U[k]))
    for T in (U, C):
        T["rain"] = T.pop("rainset") - T["calm"]
    U["n40"] = ut["n40"][0].reindex(U.index).fillna(0)
    C["n40"] = ct["n40"][0].reindex(C.index).fillna(0)
    return U[F].add_prefix("u_"), C[F].add_prefix("c_"), c_util


if __name__ == "__main__":
    t0 = time.time()
    d, wins, names = base()
    print(f"county-days used: {len(d):,} ({d.fips.nunique()} counties, {d.util.nunique()} utilities); "
          f"gust >= 40 kt on {(d.gust >= 40).sum():,} county-days ({time.time() - t0:.0f} s)", flush=True)
    pairs = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY)
    parts = []
    for _, w in wins.sort_values("win_start").iterrows():
        U, C, cu = profile(d[d.day < w.win_start.floor("D")])
        g = pairs[pairs.storm_id == w.storm_id]
        x = g.assign(util=g.fips.map(cu)).merge(U, left_on="util", right_index=True, how="left").merge(
            C, left_on="fips", right_index=True, how="left")
        parts.append(x.drop(columns="util"))
    P = pd.concat(parts, ignore_index=True)
    P.to_parquet(HERE / "data/profiles.parquet", index=False)
    print(f"profiles: {len(P):,} pairs, missing u_g40 {P.u_g40.isna().mean():.1%}, c_g40 {P.c_g40.isna().mean():.1%} "
          f"({time.time() - t0:.0f} s)", flush=True)
    # full-period profile for the report (all ordinary days), with names and size
    U, C, cu = profile(d)
    cust_u = d.drop_duplicates("fips").groupby("util").cust.sum()
    U = U.assign(name=U.index.map(names), customers=cust_u.reindex(U.index),
                 counties=d.drop_duplicates("fips").groupby("util").size().reindex(U.index))
    U.sort_values("u_g40", ascending=False).to_csv(HERE / "results/utility_profile_full.csv")
    ok = U[U.customers >= 50000]
    print(f"sanity: g40 > g30 > calm for {((ok.u_g40 > ok.u_g30) & (ok.u_g30 > ok.u_calm)).mean():.0%} of "
          f"{len(ok)} utilities with >= 50k customers; g40 > calm for {(ok.u_g40 > ok.u_calm).mean():.0%}")
    cols = ["name", "customers", "u_calm", "u_g30", "u_g40", "u_restore", "u_n40"]
    print("most fragile (share out on 40+ kt days):")
    print(ok.sort_values("u_g40", ascending=False)[cols].head(10).round(4).to_string())
    print("least fragile:")
    print(ok.sort_values("u_g40")[cols].head(10).round(4).to_string())
