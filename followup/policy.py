"""Decision-oriented scoring of the held-out forecasts (numpy / pandas only; no model is trained here).

Four questions a utility or an emergency manager would ask of a county outage forecast:
    coverage     if crews can be staged in only a fraction of the counties in a storm's footprint, what share of the
                 customers who really lose power live in the counties chosen from the forecast?  (per storm, counties
                 ranked by forecast customers out; summed over storms)
    allocation   if crews are split across counties in proportion to the forecast customers out, what share of them
                 is in the wrong county?  (half the L1 distance between forecast and real shares, per storm)
    warnings     if a county is warned when its forecast passes a threshold, what share of severe counties (and of the
                 customers in them) is warned, and what share of warnings is a false alarm?
    equity       are severe outages missed more often, or forecasts lower, in vulnerable, rural or co-operative counties?
    leads        coverage and warnings again for forecasts made 6 to 48 h before landfall
95% ranges: the 46 storms redrawn 2,000 times.

    .venv/bin/python followup/policy.py -> results/policy_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NB, SEED = 2000, 0
d = pd.read_parquet(HERE / "data/table.parquet")
p = pd.read_parquet(HERE / "data/headline_pred.parquet")
assert (d.storm_id.values == p.storm_id.values).all() and (d.fips.values == p.fips.values).all()
mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=["storm_id", "fips", "customers"])
d = d.merge(mt, on=["storm_id", "fips"], how="left", validate="one_to_one")
d["gust_mph"] = d.ge_gust_max9 * 2.23694
M = {"StormSight": p.stormsight.to_numpy(), "NOAA-fed model": p.noaa_fed.to_numpy(), "Weather and county data only": p.weather.to_numpy(),
     "Gust forecast alone (ranking)": (d.gust_mph / 400).to_numpy(), "Outage history alone (ranking)": (d.h2_recent90.rank(pct=True) / 10).to_numpy(),
     "Customers only (largest counties first)": np.full(len(d), 0.1), "Perfect foresight": d.y.to_numpy()}
y, cust, g = d.y.to_numpy(), d.customers.to_numpy(float), d.storm_id.to_numpy()
storms = sorted(set(g))
IDX = {s: np.flatnonzero(g == s) for s in storms}
rng = np.random.default_rng(SEED)
DRAWS = [rng.choice(storms, len(storms)) for _ in range(NB)]


def boot(per_storm, agg):
    """per_storm: {storm: tuple of sums}; agg: function of the summed tuple -> value."""
    tot = lambda ss: agg(np.sum([per_storm[s] for s in ss], axis=0))
    b = [tot(dr) for dr in DRAWS]
    return tot(storms), np.percentile(b, 2.5), np.percentile(b, 97.5)


def boot_diff(a, b_, agg):
    tot = lambda ps, ss: agg(np.sum([ps[s] for s in ss], axis=0))
    dd = [tot(a, dr) - tot(b_, dr) for dr in DRAWS]
    return tot(a, storms) - tot(b_, storms), np.percentile(dd, 2.5), np.percentile(dd, 97.5)


def coverage_parts(pred, frac, ii_of=IDX, yy=y, cc=cust):
    out = {}
    for s, ii in ii_of.items():
        k = max(1, int(round(frac * len(ii))))
        top = ii[np.argsort(-(pred[ii] * cc[ii]), kind="stable")[:k]]
        out[s] = (np.sum(yy[top] * cc[top]), np.sum(yy[ii] * cc[ii]))
    return out


def misalloc_parts(pred, ii_of=IDX):
    out = {}
    for s, ii in ii_of.items():
        a, t = pred[ii] * cust[ii], y[ii] * cust[ii]
        out[s] = (0.5 * np.abs(a / a.sum() - t / t.sum()).sum() * t.sum(), t.sum())      # weighted by the storm's real customers out
    return out


ratio = lambda v: 100 * v[0] / v[1]
rows = []
cov = {}
for name, pr in M.items():
    for frac in (0.05, 0.10, 0.20, 0.30):
        cov[name, frac] = coverage_parts(pr, frac)
        v, lo, hi = boot(cov[name, frac], ratio)
        r = dict(model=name, counties_staged_pct=100 * frac, customers_out_covered_pct=v, lo=lo, hi=hi)
        if name != "StormSight":
            r["stormsight_minus_this"], r["diff_lo"], r["diff_hi"] = boot_diff(cov["StormSight", frac], cov[name, frac], ratio)
        rows.append(r)
C = pd.DataFrame(rows)
C.to_csv(HERE / "results/policy_coverage.csv", index=False)
print(C.pivot(index="model", columns="counties_staged_pct", values="customers_out_covered_pct").round(1).to_string())
print(C[C.counties_staged_pct == 10].round(1).to_string(index=False))

rows = []
mis = {n: misalloc_parts(pr) for n, pr in M.items() if n != "Perfect foresight"}
for name in mis:
    v, lo, hi = boot(mis[name], ratio)
    r = dict(model=name, crews_in_wrong_county_pct=v, lo=lo, hi=hi)
    if name != "StormSight":
        r["this_minus_stormsight"], r["diff_lo"], r["diff_hi"] = boot_diff(mis[name], mis["StormSight"], ratio)
    rows.append(r)
A = pd.DataFrame(rows)
A.to_csv(HERE / "results/policy_allocation.csv", index=False)
print(A.round(1).to_string(index=False))

# warnings: threshold on the forecast share, and the simple gust rule
sev = y > 0.2
rows = []


def warn_row(name, flag, label):
    ps = {s: (np.sum(flag[ii] & sev[ii]), np.sum(sev[ii]), np.sum(flag[ii]), np.sum((flag[ii] & sev[ii]) * cust[ii] * y[ii]), np.sum(sev[ii] * cust[ii] * y[ii]),
              np.sum(flag[ii] * cust[ii] * y[ii]), np.sum(cust[ii] * y[ii]), len(ii)) for s, ii in IDX.items()}
    r = dict(model=name, rule=label)
    for k, f in (("severe_counties_warned_pct", lambda v: 100 * v[0] / v[1]), ("warnings_that_were_severe_pct", lambda v: 100 * v[0] / max(v[2], 1)),
                 ("counties_warned_pct", lambda v: 100 * v[2] / v[7]), ("all_customers_out_in_warned_counties_pct", lambda v: 100 * v[5] / v[6])):
        r[k], r[k + "_lo"], r[k + "_hi"] = boot(ps, f)
    rows.append(r)


for name in ("StormSight", "NOAA-fed model", "Weather and county data only"):
    for t in (0.05, 0.10, 0.15, 0.20, 0.30):
        warn_row(name, M[name] > t, f"forecast above {100 * t:.0f}%")
for t in (40, 50, 58, 67):
    warn_row("Gust forecast alone", d.gust_mph.to_numpy() > t, f"gust forecast above {t} mph")
W = pd.DataFrame(rows)
W.to_csv(HERE / "results/policy_warnings.csv", index=False)
print(W[["model", "rule", "counties_warned_pct", "severe_counties_warned_pct", "warnings_that_were_severe_pct", "all_customers_out_in_warned_counties_pct"]].round(1).to_string(index=False))

# reliability of the forecast level
rows = []
bins = [0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.5, 1.01]
for name in ("StormSight", "NOAA-fed model"):
    b = np.digitize(M[name], bins) - 1
    for k in range(len(bins) - 1):
        m = b == k
        if m.sum():
            ps = {s: (np.sum(M[name][ii][m[ii]]), np.sum(y[ii][m[ii]]), np.sum(m[ii]), np.sum(sev[ii][m[ii]])) for s, ii in IDX.items()}
            r = dict(model=name, forecast_bin=f"{100 * bins[k]:.0f} to {100 * min(bins[k + 1], 1):.0f}%", pairs=int(m.sum()))
            r["mean_forecast_pct"] = 100 * M[name][m].mean()
            r["mean_real_pct"], r["real_lo"], r["real_hi"] = boot(ps, lambda v: 100 * v[1] / max(v[2], 1))
            r["share_severe_pct"] = 100 * sev[m].mean()
            rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(HERE / "results/policy_reliability.csv", index=False)
print(R.round(1).to_string(index=False))

# equity: by county group (quartiles within the 10,567 pairs' counties)
rows = []
pr = M["StormSight"]
k_top = int(sev.sum())
top = np.zeros(len(d), bool)
top[np.argsort(-pr, kind="stable")[:k_top]] = True
per_storm_top = np.zeros(len(d), bool)            # top tenth of the storm's counties by forecast customers out
for s, ii in IDX.items():
    per_storm_top[ii[np.argsort(-(pr[ii] * cust[ii]), kind="stable")[:max(1, int(round(0.1 * len(ii))))]]] = True
groups = {"Social vulnerability index": "svi_overall", "Share of mobile homes": "pct_mobile_homes", "Share below 150% of poverty": "pct_poverty150",
          "Share aged 65 or over": "pct_age65", "Population density": "pop_density_per_km2", "Share of customers on co-operatives": "frac_coop",
          "Tree cover (county U-Net)": "land_u_tree_frac"}
for label, col in groups.items():
    x = d[col].to_numpy(float)
    cq = d.groupby("fips")[col].first()
    cuts = np.nanquantile(cq, [0.25, 0.75])
    for gname, m in (("lowest quarter", x <= cuts[0]), ("middle half", (x > cuts[0]) & (x <= cuts[1])), ("highest quarter", x > cuts[1])):
        ps = {s: (np.sum(m[ii]), np.sum(y[ii][m[ii]]), np.sum(pr[ii][m[ii]]), np.sum((sev & m)[ii]), np.sum((sev & m & top)[ii]), np.sum((sev & m & (pr > 0.10))[ii]),
                  np.sum(np.abs(pr - y)[ii][m[ii]]), np.sum((y * cust)[ii][m[ii]]), np.sum((pr * cust)[ii][m[ii]]), np.sum((sev & m & per_storm_top)[ii]))
              for s, ii in IDX.items()}
        r = dict(grouping=label, group=gname, pairs=int(m.sum()), severe_pairs=int((sev & m).sum()))
        for k, f in (("mean_real_pct", lambda v: 100 * v[1] / v[0]), ("mean_forecast_pct", lambda v: 100 * v[2] / v[0]), ("forecast_over_real_customers", lambda v: v[8] / v[7]),
                     ("severe_in_top_list_pct", lambda v: 100 * v[4] / max(v[3], 1)), ("severe_warned_at_10_pct", lambda v: 100 * v[5] / max(v[3], 1)),
                     ("mean_abs_error_per_100", lambda v: 100 * v[6] / v[0])):
            r[k], r[k + "_lo"], r[k + "_hi"] = boot(ps, f)
        rows.append((r, ps))
    hi_, lo_ = rows[-1][1], rows[-3][1]
    for k, f in (("severe_in_top_list_pct", lambda v: 100 * v[4] / max(v[3], 1)), ("severe_warned_at_10_pct", lambda v: 100 * v[5] / max(v[3], 1)),
                 ("forecast_over_real_customers", lambda v: v[8] / v[7])):
        dv = boot_diff(hi_, lo_, f)
        rows[-1][0][f"{k}_high_minus_low"], rows[-1][0][f"{k}_hml_lo"], rows[-1][0][f"{k}_hml_hi"] = dv
E = pd.DataFrame([r for r, _ in rows])
E.to_csv(HERE / "results/policy_equity.csv", index=False)
pd.set_option("display.width", 250)
print(E[["grouping", "group", "pairs", "severe_pairs", "mean_real_pct", "mean_forecast_pct", "forecast_over_real_customers", "severe_in_top_list_pct", "severe_warned_at_10_pct",
         "severe_in_top_list_pct_high_minus_low", "severe_in_top_list_pct_hml_lo", "severe_in_top_list_pct_hml_hi"]].round(2).to_string(index=False))

# lead times
rows = []
COLS = {"StormSight": "+ county U-Net land measures (final)", "NOAA-fed model": "NOAA's hurricane forecast (recommended model)",
        "Weather and county data only": "weather only (no storm information)"}
for lead in (6, 12, 24, 36, 48):
    f = ROOT / f"homemade/results/pred2_pictures_global_unet{'' if lead == 12 else f'_L{lead}'}.parquet"
    q = pd.read_parquet(f).merge(mt, on=["storm_id", "fips"], how="left", validate="one_to_one")
    gi = {s: np.flatnonzero(q.storm_id.to_numpy() == s) for s in sorted(set(q.storm_id))}
    yy, cc = q.y.to_numpy(), q.customers.to_numpy(float)
    parts = {}
    for name, col in COLS.items():
        parts[name] = coverage_parts(q[col].to_numpy(), 0.10, gi, yy, cc)
        v, lo, hi = boot(parts[name], ratio) if set(gi) == set(storms) else (ratio(np.sum(list(parts[name].values()), axis=0)), np.nan, np.nan)
        s20 = yy > 0.2
        fl = q[col].to_numpy() > 0.10
        rows.append(dict(lead_h=lead, model=name, storms=len(gi), covered_by_top_tenth_pct=v, lo=lo, hi=hi, severe_warned_at_10_pct=100 * (fl & s20).sum() / s20.sum(),
                         warnings_severe_pct=100 * (fl & s20).sum() / fl.sum()))
L = pd.DataFrame(rows)
L.to_csv(HERE / "results/policy_leads.csv", index=False)
print(L.round(1).to_string(index=False))

# full coverage curve for the figure
rows = []
for name, pr_ in M.items():
    if "history" in name:
        continue
    for frac in np.arange(0.02, 0.52, 0.02):
        v = ratio(np.sum(list(coverage_parts(pr_, frac).values()), axis=0))
        rows.append(dict(model=name, counties_staged_pct=100 * frac, customers_out_covered_pct=v))
pd.DataFrame(rows).to_csv(HERE / "results/policy_coverage_curve.csv", index=False)
