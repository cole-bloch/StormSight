"""Writes the appendix tables of the paper from the result files (pandas only).
    .venv/bin/python final_report/make_tables.py -> final_report/tables/*.tex"""
from pathlib import Path
import pandas as pd

H = Path(__file__).resolve().parent
R = H.parent / "followup/results"
T = H / "tables"
esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
sg = lambda v, n=2: f"${v:+.{n}f}$"
rng = lambda lo, hi, n=2: f"(${lo:+.{n}f}$ to ${hi:+.{n}f}$)"
fm = lambda v: f"{v / 1e6:.2f}\\,M" if v >= 1e6 else f"{v / 1e3:.0f}\\,k"


def write(name, lines):
    (T / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print("wrote", name)


# every storm
s = pd.read_csv(R / "storm_summary.csv")
L = [r"\begin{longtable}{@{}lrrrrrrrl@{}}",
     r"\caption{Every storm in the study. Customers out are summed over counties (real, StormSight, NOAA-fed). ``Severe'' counts counties with more than 20\% of customers out and how many of them are in StormSight's pooled top list. Error is the density-weighted mean absolute error in customers per 100 for StormSight, the NOAA-fed model and the model without storm input. The rank correlation is between forecast and real outage within the storm.}\label{tab:storms}\\",
     r"\toprule Storm & Wind & Counties & \multicolumn{1}{c}{Customers out} & Severe & Error & Rank & Best \\",
     r" & (mph) & & \multicolumn{1}{c}{real / StormSight / NOAA-fed} & real / found & SS / NOAA / none & corr. & \\ \midrule \endfirsthead",
     r"\toprule Storm & Wind & Counties & \multicolumn{1}{c}{Customers out} & Severe & Error & Rank & Best \\ \midrule \endhead",
     r"\bottomrule \endfoot"]
L[2] = L[2].replace("{@{}lrrrrrrrl@{}}", "")
L[0] = r"\begin{longtable}{@{}lrrcccrl@{}}"
for r in s.itertuples():
    L.append(f"{r.name} {r.year} & {r.landfall_wind_mph} & {r.counties} & {fm(r.customers_out_true)} / {fm(r.customers_out_stormsight)} / {fm(r.customers_out_noaa_fed)} & "
             f"{r.counties_over_20pct} / {r.caught_by_stormsight} & {r.err_stormsight:.1f} / {r.err_noaa_fed:.1f} / {r.err_weather:.1f} & {r.rank_corr_stormsight:.2f} & {esc(r.best).replace('weather', 'no storm')} \\\\")
L.append(r"\end{longtable}")
write("storms", L)

# correlations of every input
c = pd.read_csv(R / "correlations_inputs.csv")
c = c.reindex(c.pooled.abs().sort_values(ascending=False).index)
L = [r"\begin{longtable}{@{}lrrrr@{}}",
     r"\caption{Rank correlation of every input of the outage model with the share of customers out: over all cases, within each storm, and after removing the storm and the county's wind exposure (95\% interval over storms). Inputs that are constant within a storm, or that are themselves wind controls, have no entry in the later columns.}\label{tab:corrall}\\",
     r"\toprule Input & All cases & Within storm & \multicolumn{2}{c}{Same storm and same wind} \\ \midrule \endfirsthead",
     r"\toprule Input & All cases & Within storm & \multicolumn{2}{c}{Same storm and same wind} \\ \midrule \endhead", r"\bottomrule \endfoot"]
f2 = lambda v: "" if pd.isna(v) else sg(v)
for r in c.itertuples():
    L.append(f"\\texttt{{{esc(r.input)}}} & {f2(r.pooled)} & {f2(r.within)} & {f2(r.partial)} & {'' if pd.isna(r.partial) else rng(r.partial_lo, r.partial_hi)} \\\\")
L.append(r"\end{longtable}")
write("correlations", L)

# ablation
a = pd.read_csv(R / "ablation_groups.csv")
g = pd.read_csv(R / "attribution_groups.csv").set_index("group")
al = a[a.kind == "alone"].set_index("group")
d = a[a.kind == "drop"].sort_values("d_removed_w")
L = [r"\begin{tabular}{@{}lrcccc@{}}", r"\toprule", r" & & \multicolumn{2}{c}{Removed and retrained (change, 95\% interval)} & Shuffled & Alone \\",
     r"Group of inputs & $n$ & Error removed & Hit rate & error removed & hit rate \\ \midrule"]
for r in d.itertuples():
    n = len(a) and (64 - r.n_inputs)
    sh = f"${-g.perm_removed_loss[r.group]:+.1f}$" if r.group in g.index else ""
    alone = f"{al.hit_w[r.group]:.0f}\\%" if r.group in al.index else ""
    nm = r.group.replace("(everything that does not change with the storm)", "").replace("(path, strength, wind chances)", "").replace("Gust forecast and soil moisture (all weather-model inputs)", "All weather-model inputs")
    L.append(f"{esc(nm.strip())} & {n} & {sg(r.d_removed_w)} {rng(r.d_removed_w_lo, r.d_removed_w_hi)} & {sg(r.d_hit_w, 1)} {rng(r.d_hit_w_lo, r.d_hit_w_hi, 1)} & {sh} & {alone} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("ablation", L)

# unified
x = pd.read_csv(R / "unified_xgb.csv")
n = pd.read_csv(R / "unified_nn_scored.csv")
rows = [(r.model, r.removed_w, r.hit_w, r.d_removed_w, r.d_removed_w_lo, r.d_removed_w_hi, r.d_hit_w, r.d_hit_w_lo, r.d_hit_w_hi) for r in x.itertuples()]
rows += [(r.model, r.error_removed, r.hit_rate, r.removed_vs_stormsight, r.removed_vs_stormsight_lo, r.removed_vs_stormsight_hi, r.hit_vs_stormsight, r.hit_vs_stormsight_lo, r.hit_vs_stormsight_hi) for r in n.itertuples()]
rows.sort(key=lambda r: -r[1])
L = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule", r"Model & Error removed & Hit rate & \multicolumn{2}{c}{Against the final two-stage model (95\% interval)} \\",
     r" & & & Error removed & Hit rate \\ \midrule"]
for m, rem, hit, dr, lo, hi, dh, hlo, hhi in rows:
    final = "final" in m
    L.append(f"{esc(m)} & {rem:.1f}\\% & {hit:.1f}\\% & " + ("& \\\\" if final else f"{sg(dr, 1)} {rng(lo, hi, 1)} & {sg(dh, 1)} {rng(hlo, hhi, 1)} \\\\"))
L += [r"\bottomrule", r"\end{tabular}"]
write("unified", L)

# simple models
m = pd.read_csv(R / "simple_models.csv")
L = [r"\begin{tabular}{@{}lrccc@{}}", r"\toprule", r"Model & Inputs & Error removed (95\% interval) & Hit rate & Against the final model \\ \midrule"]
for r in m.itertuples():
    k = "" if pd.isna(r.inputs) else f"{int(r.inputs)}"
    vs = "" if "Full" in r.model else f"{sg(r.removed_vs_stormsight, 1)} {rng(r.removed_vs_stormsight_lo, r.removed_vs_stormsight_hi, 1)}"
    L.append(f"{esc(r.model)} & {k} & {r.error_removed:.1f}\\% ({r.error_removed_lo:.1f} to {r.error_removed_hi:.1f}) & {r.hit_rate:.1f}\\% & {vs} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("simple", L)

# terrain ablation
t = pd.read_csv(R / "ablation_terrain.csv")
L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule", r"Added to the model without land measures & Error removed & Hit rate & Change in error removed (95\% interval) \\ \midrule"]
for r in t[t.kind != "drop one"].itertuples():
    L.append(f"{esc(r.what)} & {r.removed_w:.2f}\\% & {r.hit_w:.1f}\\% & {sg(r.vs_no_land_removed_w)} {rng(r.vs_no_land_removed_w_lo, r.vs_no_land_removed_w_hi)} \\\\")
L.append(r"The nine land measures (final model) & 69.29\% & 71.2\% & $+0.25$ ($-0.02$ to $+0.55$) \\ \midrule")
L.append(r"Removed from the final model & & & Change against the final model \\ \midrule")
for r in t[t.kind == "drop one"].itertuples():
    L.append(f"\\texttt{{{esc(r.what)}}} & {r.removed_w:.2f}\\% & {r.hit_w:.1f}\\% & {sg(r.vs_final_removed_w)} {rng(r.vs_final_removed_w_lo, r.vs_final_removed_w_hi)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("terrain_ablation", L)

# equity
e = pd.read_csv(R / "policy_equity.csv")
L = [r"\begin{tabular}{@{}llrrccc@{}}", r"\toprule", r"County grouping & Quarter & Cases & Severe & Real share out & Forecast share out & Severe cases in top list \\ \midrule"]
for r in e[e.group != "middle half"].itertuples():
    L.append(f"{esc(r.grouping) if r.group.startswith('lowest') else ''} & {r.group.split()[0]} & {r.pairs:,} & {r.severe_pairs} & {r.mean_real_pct:.1f}\\% & {r.mean_forecast_pct:.1f}\\% & "
             f"{r.severe_in_top_list_pct:.0f}\\% ({r.severe_in_top_list_pct_lo:.0f} to {r.severe_in_top_list_pct_hi:.0f}) \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("equity", L)

# warnings
w = pd.read_csv(R / "policy_warnings.csv")
L = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule", r"Forecast & Warning rule & Counties warned & Severe counties warned & Warnings that were severe & Customers out covered \\ \midrule"]
for r in w[w.model.isin(["StormSight", "Gust forecast alone"])].itertuples():
    L.append(f"{r.model} & {esc(r.rule)} & {r.counties_warned_pct:.0f}\\% & {r.severe_counties_warned_pct:.0f}\\% & {r.warnings_that_were_severe_pct:.0f}\\% & {r.all_customers_out_in_warned_counties_pct:.0f}\\% \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("warnings", L)
