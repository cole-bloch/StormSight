"""Build the addendum slides (ideas under discussion + population-density weighting) for the project review deck.

Every number is read from result files in the repo, so the slides can be rebuilt:

    .venv/bin/python slides_addendum/build.py        -> slides_addendum/addendum.html (960 x 540 pt pages)

Then print the HTML to PDF with headless Chrome and append it to the deck (see README in this folder's chat log):
    data/processed/cnn/lab/results.csv           Anthony's leave-one-storm-out scores (46 storms)
    outage/predictions.parquet                   best single XGBoost, per county (36 h)
    weighted_scoring/results/weighting.csv       Milestone 3 test (2022-2025) scored with each weighting
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "addendum.html"
LEADS = [72, 48, 24, 12]


# ------------------------------------------------------------------ numbers
def lab():
    r = pd.read_csv(ROOT / "data/processed/cnn/lab/results.csv").set_index("name")
    return lambda n: (r.loc[n, "rho"], r.loc[n, "hit20"])


def best_model():
    p = pd.read_parquet(ROOT / "outage/predictions.parquet")
    pairs = pd.read_parquet(ROOT / "data/processed/inputs/inputs_pairs.parquet",
                            columns=["storm_id", "fips", "year", "pop_density_per_km2"])
    d = p.merge(pairs, on=["storm_id", "fips"], validate="one_to_one")
    tot, n = d.y.sum(), len(d)
    s = d.groupby("storm_id").y.agg(["sum", "size"])
    d["naive"] = d.storm_id.map((tot - s["sum"]) / (n - s["size"]))   # average outage of the other storms

    def score(g, w):
        sev = (g.y > 0.2).to_numpy()
        flag = np.zeros(len(g), bool)
        flag[np.argsort(-g.pred.to_numpy(), kind="stable")[:int(sev.sum())]] = True
        miss = np.average(np.abs(g.pred - g.y), weights=w)
        return dict(hit=100 * w[flag & sev].sum() / w[flag].sum(), rand=100 * w[sev].sum() / w.sum(),
                    miss=100 * miss, removed=100 * (1 - miss / np.average(np.abs(g.naive - g.y), weights=w)),
                    neff=w.sum() ** 2 / (w ** 2).sum(), n=len(g))

    out = {}
    for name, g in (("all", d), ("recent", d[d.year >= 2022])):
        g = g.reset_index(drop=True)
        out[name] = {"once": score(g, np.ones(len(g))), "dens": score(g, g.pop_density_per_km2.to_numpy(float))}
    cls = pd.cut(d.pop_density_per_km2, [0, 40, 150, 500, np.inf], right=False,
                 labels=["Rural (&lt;40/km²)", "Small town (40–150)", "Suburban (150–500)", "Urban (500+)"])
    out["types"] = [(c, (cls == c).mean() * 100, score(d[cls == c].reset_index(drop=True), np.ones((cls == c).sum())))
                    for c in cls.cat.categories]
    return out


def m3_weighting():
    w = pd.read_csv(ROOT / "weighted_scoring/results/weighting.csv")

    def cells(method, col, weighting):
        v = w[(w.method == method) & (w.weighting == weighting)].set_index("lead").loc[LEADS, col]
        return " / ".join(f"{x:.3f}".lstrip("0") for x in v)
    rows = [("Quantile XGBoost", "80% range holds the truth (goal 0.80)", "(b) Quantile XGBoost", "cov80"),
            ("Storm simulation", "80% range holds the truth (goal 0.80)", "(c) Simulation", "cov80"),
            ("Combined forecast", "80% range holds the truth (goal 0.80)", "(d') Joint, expectile", "cov80"),
            ("Quantile XGBoost", "Overall error (CRPS, lower is better)", "(b) Quantile XGBoost", "crps"),
            ("Storm simulation", "Overall error (CRPS, lower is better)", "(c) Simulation", "crps"),
            ("Combined forecast", "Overall error (CRPS, lower is better)", "(d') Joint, expectile", "crps"),
            ("Combined forecast", "Spotting severe counties (AUC)", "(d') Joint, expectile", "auc"),
            ("High-leaning XGBoost", "Its own loss (too-low guesses cost 2×)", "(a) Cole XGBoost", "loss")]
    return [(a, b, cells(m, c, "per county (M3)"), cells(m, c, "population density")) for a, b, m, c in rows]


# ------------------------------------------------------------------ slides
CSS = """
@page { size: 1280px 720px; margin: 0; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body { font-family: "Liberation Sans", Arial, Helvetica, sans-serif; color: #1b1f24;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.slide { width: 1280px; height: 720px; padding: 84px 85px 0 85px; position: relative; overflow: hidden;
         background: #e3e8ee; page-break-after: always; break-after: page; }
.slide:last-child { page-break-after: auto; break-after: auto; }
.navy { background: #1f3557; color: #f2f5f9; }
h1 { font-size: 37px; font-weight: 700; margin: 0 0 6px 0; line-height: 1.15; letter-spacing: -0.2px; }
.sub { font-size: 14.5px; color: #4a5562; margin: 0 0 20px 0; }
.navy .sub { color: #c9d3e0; }
p, li { font-size: 17px; line-height: 1.42; color: #2a3038; margin: 0; }
.navy p, .navy li { color: #dce4ee; }
ul { margin: 6px 0 0 0; padding-left: 22px; }
li { margin-bottom: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 14.5px; }
th { background: #cdd6df; text-align: left; font-weight: 700; padding: 7px 7px; border: 1px solid #b6bec7;
     vertical-align: top; }
td { padding: 6px 7px; border: 1px solid #b6bec7; vertical-align: top; }
td.num, th.num { text-align: right; white-space: nowrap; }
tr.group td { background: #d8dfe6; font-weight: 700; }
.foot { position: absolute; left: 85px; right: 85px; bottom: 40px; font-size: 13.5px; color: #4a5562; }
.navy .foot { color: #b9c6d6; }
.row { display: flex; gap: 26px; }
.col { flex: 1; }
.card { background: #f8f9fb; padding: 16px 18px; flex: 1; }
.card h3 { font-size: 17.5px; margin: 0 0 6px 0; }
.card p { font-size: 15.5px; line-height: 1.4; color: #3a424c; }
.card.dark { background: #1f3557; }
.card.dark h3 { color: #f2f5f9; } .card.dark p { color: #d3dce8; }
.step { font-size: 15px; font-weight: 700; color: #2b5d8a; margin-bottom: 4px; }
.label { font-size: 15.5px; font-weight: 700; margin: 0 0 6px 0; }
.cover h1 { font-size: 52px; margin-top: 190px; }
.cover .sub { font-size: 19px; max-width: 980px; line-height: 1.4; }
"""


def pct(x):
    return f"{x:.0f}%"


def build():
    L, B, M3 = lab(), best_model(), m3_weighting()
    lead_rows = [("72", "S+GE+H2_L72:RCT-MC"), ("48", "S+GE+H2_L48:RCT-MC"), ("36", "S+GE+H2:RCT-MC"),
                 ("24", "S+GE+H2_L24:RCT-MC"), ("12", "S+GE+H2_L12:RCT-MC")]
    lead_html = "".join(f"<tr><td>{h} h</td><td class='num'>{L(n)[0]:.3f}</td><td class='num'>{pct(100 * L(n)[1])}</td></tr>"
                        for h, n in lead_rows)
    rt, rw = L("ORACLE_track+GE+H2"), L("ORACLE_weather+GE+H2")
    s_rule, c_rule = L("S+GE+H2:RCT-MC"), L("C+GE+H2:RCT-MC")
    s_blend, c_blend = L("FINAL_S_4way"), L("FINAL_C_4way")

    slides = []
    # 1. divider
    slides.append("""<section class="slide navy cover">
<h1>Ideas we are discussing</h1>
<p class="sub">Forecasting closer to the storm, using what has already happened during a storm, and how the scores
change when counties are weighted by population density</p>
<div class="foot">Added December 2026 · nothing in this section has been adopted yet</div></section>""")

    # 2. shorter lead times
    slides.append(f"""<section class="slide">
<h1>Idea 1: Train and forecast closer to landfall</h1>
<p class="sub">Today the outage models forecast 72, 48, 24 or 12 hours ahead (36 hours in the leave-one-storm-out tests)</p>
<div class="row">
<div class="col" style="flex:1.05">
<p class="label">The idea</p>
<ul>
<li>Add shorter lead times, down to about 3 hours before landfall</li>
<li>Report accuracy at every lead time, so each use picks its own: staging crews (1–3 days), customer and
hospital alerts, final positioning, restoration order (hours)</li>
<li>Near landfall, live data could be added. Radar (NEXRAD), satellite images (GOES), NHC advisories and GEFS
forecasts are free online and were reachable from our code</li>
</ul>
<p class="label" style="margin-top:14px">To work out</p>
<ul>
<li>Strong winds reach the coast hours before the center, so at 3 h many coastal counties are already in the storm</li>
<li>Inland counties are reached later, so "3 hours before landfall" means more notice for them</li>
</ul>
</div>
<div class="col" style="flex:0.95">
<table>
<tr><th>Best single XGBoost, one forecast per storm</th><th class="num">Ranking (ρ)</th><th class="num">Severe counties caught</th></tr>
{lead_html}
<tr><td>3 h</td><td class="num">not tested</td><td class="num">not tested</td></tr>
<tr class="group"><td colspan="3">Best case at 36 h (uses information only known afterwards)</td></tr>
<tr><td>Given the real path</td><td class="num">{rt[0]:.3f}</td><td class="num">{pct(100 * rt[1])}</td></tr>
<tr><td>Given the real path and real weather</td><td class="num">{rw[0]:.3f}</td><td class="num">{pct(100 * rw[1])}</td></tr>
</table>
</div></div>
<div class="foot">Leave-one-storm-out over 46 storms; hours are before landfall · "Severe counties caught": flag as many
counties as truly had over 20% out, and count the share that really did · data/processed/cnn/lab/results.csv</div>
</section>""")

    # 3. idea 2a
    slides.append(f"""<section class="slide">
<h1>Idea 2a: Use newer forecasts for later counties</h1>
<p class="sub">Example: while the storm is over Florida, North Carolina is still a day or more away, and newer forecasts exist</p>
<div class="row" style="margin-bottom:22px">
<div class="card"><h3>Landfall rule (current leave-one-storm-out tests)</h3>
<p>Every county uses the forecast issued 36 hours before landfall. A county the storm reaches two days after landfall
is really being forecast 60 to 90 hours ahead.</p></div>
<div class="card dark"><h3>County rule (idea 2a)</h3>
<p>Each county uses the latest forecast issued at least 36 hours before the storm reaches that county, so later
counties get forecasts issued while the storm is already over land.</p></div>
</div>
<div class="row">
<div class="col" style="flex:1.1">
<table>
<tr><th>Model, 36 h</th><th class="num">Ranking (ρ)</th><th class="num">Severe counties caught</th></tr>
<tr><td>Best single XGBoost, landfall rule</td><td class="num">{s_rule[0]:.3f}</td><td class="num">{pct(100 * s_rule[1])}</td></tr>
<tr><td>Best single XGBoost, county rule</td><td class="num">{c_rule[0]:.3f}</td><td class="num">{pct(100 * c_rule[1])}</td></tr>
<tr><td>Blend with storm transformers, landfall rule</td><td class="num">{s_blend[0]:.3f}</td><td class="num">{pct(100 * s_blend[1])}</td></tr>
<tr><td>Blend with storm transformers, county rule</td><td class="num">{c_blend[0]:.3f}</td><td class="num">{pct(100 * c_blend[1])}</td></tr>
</table></div>
<div class="col" style="flex:0.9">
<ul>
<li>Under the county rule, counties get a median of 34 hours of real notice, against 50 hours under the landfall rule</li>
<li>With 48 hours of notice for every county, ranking was 0.538 against 0.535 (measured before gust forecasts were added)</li>
<li>The forecast-time tables (slide 11) already time each county's forecast by when strong winds reach it</li>
</ul></div>
</div>
<div class="foot">Leave-one-storm-out over 46 storms · data/processed/cnn/lab/results.csv · cnn/REPORT.md, section 7.11</div>
</section>""")

    # 4. idea 2b
    slides.append("""<section class="slide">
<h1>Idea 2b: Learn from outages earlier in the storm</h1>
<p class="sub">Each storm has a storm-wide surprise: when it turns out worse than forecast, most of its counties are
under-predicted together. The storm simulation already models this as a storm-wide effect.</p>
<div class="row" style="margin-bottom:22px">
<div class="card"><div class="step">1 · Watch the first counties</div>
<p>EAGLE-I records outages every 15 minutes. Counties the storm has already passed show whether it is running worse or
better than forecast.</p></div>
<div class="card"><div class="step">2 · Estimate the surprise</div>
<p>Compare those early outages with what the model predicted for the same counties.</p></div>
<div class="card dark"><div class="step" style="color:#a9c4e4">3 · Adjust the counties ahead</div>
<p>Raise or lower the forecasts for counties the storm has not reached yet.</p></div>
</div>
<div class="row">
<div class="col">
<p class="label">Example</p>
<p>Helene (2024): heavy outages along Florida's Big Bend came first; inland Georgia and the Carolinas were later
under-predicted (cnn/REPORT.md, section 7.3).</p>
<p class="label" style="margin-top:14px">How it could be tested</p>
<p>Replay past storms with EAGLE-I's 15-minute records, using only outages recorded before each forecast time, and
score only the counties the storm has not reached yet.</p>
</div>
<div class="col">
<p class="label">Status and scope</p>
<ul>
<li>Not tried yet; needs no new data</li>
<li>Applies to storms that cross several areas in turn, and only to the counties reached later</li>
<li>Related work: Zhu et al. (Argonne, Georgia Tech) model outages that spread between connected areas over time,
using quarter-hourly outage data (arXiv 2109.09711)</li>
</ul>
</div></div>
<div class="foot">Data: EAGLE-I outages every 15 minutes, 2014–2025 (DOE)</div>
</section>""")

    # 5. density weighting, best model
    a, r = B["all"], B["recent"]

    def trio(key, fmt):
        return (f"<td class='num'>{fmt(a['once'][key])}</td><td class='num'>{fmt(a['dens'][key])}</td>"
                f"<td class='num'>{fmt(r['once'][key])}</td><td class='num'>{fmt(r['dens'][key])}</td>")
    types = "".join(f"<tr><td>{c}</td><td class='num'>{share:.0f}%</td><td class='num'>{pct(s['hit'])}</td>"
                    f"<td class='num'>{s['miss']:.0f}</td></tr>" for c, share, s in B["types"])
    slides.append(f"""<section class="slide">
<h1>Weighting counties by population density: best single model</h1>
<p class="sub">Same predictions as before; each county now counts in proportion to its people per km². Full-feature
XGBoost, forecasts from 36 hours before landfall.</p>
<div class="row">
<div class="col" style="flex:1.12">
<table>
<tr><th rowspan="2">Measure</th><th class="num" colspan="2">All 46 storms</th><th class="num" colspan="2">2022–2025 storms only</th></tr>
<tr><th class="num">Each county once</th><th class="num">By density</th><th class="num">Each county once</th><th class="num">By density</th></tr>
<tr><td>Severe counties caught</td>{trio('hit', pct)}</tr>
<tr><td>Same, with random flags</td>{trio('rand', pct)}</tr>
<tr><td>Average miss (percentage points)</td>{trio('miss', lambda x: f"{x:.0f}")}</tr>
<tr><td>Error removed vs. guessing the average outage</td>{trio('removed', pct)}</tr>
<tr><td>Counties, counted as equal-weight counties</td>{trio('neff', lambda x: f"{x:,.0f}")}</tr>
</table></div>
<div class="col" style="flex:0.88">
<table>
<tr><th>County type (all 46 storms)</th><th class="num">Share of rows</th><th class="num">Caught</th><th class="num">Miss (pts)</th></tr>
{types}
</table>
<p style="font-size:14.5px;margin-top:10px;color:#4a5562">Within each type every county counts once. Density weighting
moves weight from the rural rows toward the urban ones.</p>
</div></div>
<div class="foot">Leave-one-storm-out predictions over 46 storms (outage/predictions.parquet) · "Guessing the average
outage" uses the average of the other storms · weighted_scoring/best_model.py</div>
</section>""")

    # 6. density weighting, M3 test
    m3 = "".join(f"<tr><td>{a_}</td><td>{b_}</td><td class='num'>{c_}</td><td class='num'>{d_}</td></tr>" for a_, b_, c_, d_ in M3)
    slides.append(f"""<section class="slide">
<h1>Weighting counties by population density: 2022–2025 test</h1>
<p class="sub">Each cell shows 72 / 48 / 24 / 12 hours before landfall · same predictions as slide 24, scored two ways</p>
<table>
<tr><th>Method</th><th>Measure</th><th class="num">Each county counts once</th><th class="num">Weighted by population density</th></tr>
{m3}
</table>
<div class="foot">Tested on 11 storms from 2022–2025 · weighted_scoring/results/weighting.csv (produced by
weighted_scoring/analysis.py)</div>
</section>""")

    OUT.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>StormSight addendum</title>"
                   f"<style>{CSS}</style></head><body>{''.join(slides)}</body></html>")
    print("wrote", OUT)


if __name__ == "__main__":
    build()
