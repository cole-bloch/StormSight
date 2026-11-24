"""Figure for find_connection.py. Run from the repo root: python m2/leonida/find_connection_fig.py"""
import json, sys
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, "."); import paper_style as ps      # noqa: E402
HERE, FIG = Path(__file__).parent, Path("figures/leonida"); ps.apply()
R = json.load(open(HERE / "find_connection.json")); M, D = R["maryland"], R["demand_scan"]
s = pd.read_csv(HERE / "md_outages_snapshots.csv"); s["ts"] = pd.to_datetime(s.ts, utc=True).dt.tz_convert("US/Eastern").dt.tz_localize(None)
b = pd.read_csv(HERE / "demand_scan_daily_best.csv"); b["day"] = pd.to_datetime(b.day)
L0 = pd.Timestamp("2026-11-19")

fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.0), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.28})
a = ax[0]
a.axvspan(L0, L0 + pd.Timedelta(days=1), color=ps.ORANGE, alpha=0.13, lw=0)
a.vlines(s.ts, 0, s.out, color=ps.BLUE, lw=0.8, alpha=0.5); a.scatter(s.ts, s.out, s=7, color=ps.BLUE, zorder=3)
pk = pd.Timestamp(M["peak_time"][:19])
a.scatter([pk], [M["peak_customers"]], s=60, color=ps.ORANGE, edgecolor=ps.SURFACE, linewidth=1.2, zorder=4)
a.annotate(f"{M['peak_customers']:,} customers out at 5:16 a.m.,\n{M['hours_after_unlock']:.1f} hours after the game unlocked",
           (pk, M["peak_customers"]), (pk - pd.Timedelta(days=9.5), M["peak_customers"] * 0.93), fontsize=8.5, color=ps.INK,
           arrowprops=dict(arrowstyle="-", color=ps.INK2, lw=0.8), va="center")
a.text(L0 + pd.Timedelta(hours=30), M["peak_customers"] * 0.62, "launch\nday", ha="left", va="center", fontsize=8.5, color=ps.ORANGE, fontweight="bold")
a.set_ylim(0, M["peak_customers"] * 1.12); a.set_ylabel("Maryland customers without power")
a.xaxis.set_major_locator(mdates.DayLocator(interval=3)); a.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
a.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}"); a.grid(axis="x", visible=False)
a.set_title("A. The biggest outage in the record is on launch day")

c = ax[1]
z = b.sort_values("z", ascending=False).reset_index(drop=True); isl = z.day == L0
c.bar(z.index[~isl] + 1, z.z[~isl], 0.8, color=ps.BLUE, alpha=0.55, label="Other weekdays since 1 Sep")
c.bar(z.index[isl] + 1, z.z[isl], 0.8, color=ps.ORANGE, label="GTA VI launch day")
c.set_yscale("log"); c.set_xlabel(f"Weekdays ranked by their most extreme finding\n(best of {D['looks_per_day']:,} authority-hours per day)")
c.set_ylabel("Largest demand surprise of the day (robust z)"); c.grid(axis="x", visible=False)
c.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
r = int(z.index[isl][0]) + 1
c.annotate(f"Launch day: rank {r} of {len(z)}", (r, float(z.z[isl].iloc[0])), (r + 6, float(z.z[isl].iloc[0]) * 3.2), fontsize=8.5, color=ps.INK,
           arrowprops=dict(arrowstyle="-", color=ps.INK2, lw=0.8))
c.legend(loc="upper right"); c.set_title("B. Every day has a finding if you look 1,152 times")
fig.savefig(FIG / "find_connection.png"); fig.savefig(FIG / "find_connection.pdf")
