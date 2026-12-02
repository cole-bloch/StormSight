"""Print every number quoted in draft_team.md from the current results/stats (lead 48, ratio 5 unless stated)."""
from pathlib import Path

import pandas as pd

S = Path(__file__).resolve().parent.parent / "results" / "stats"
pv = pd.read_csv(S / "paired_vs_baseline.csv")
b = pv[(pv.exp == "main") & (pv.reference == "baseline")]


def q(metric, model, cond, ratio=5, lead=48, ref="baseline", exp="main"):
    r = pv[(pv.exp == exp) & (pv.reference == ref) & (pv.metric == metric) & (pv.model == model) & (pv.cond == cond)
           & (pv.ratio == ratio) & (pv.lead == lead)]
    if r.empty:
        return "NA"
    r = r.iloc[0]
    return (f"mean {r['mean']:+.4f} ({-100 * r['mean'] / r.ref_mean:+.1f}% of ref {r.ref_mean:.4f}) "
            f"CI [{r.ci_lo:+.4f},{r.ci_hi:+.4f}] improved {r.pct_improved:.0f}% Holm t {r.t_p_holm:.2g} w {r.w_p_holm:.2g}")


print("n_seeds main:", pd.read_csv(S / "summary.csv").query("exp=='main' and method=='baseline'").n_seeds.max())
for m in ("xgb", "ridge"):
    for c in ("physics", "physics_flat", "physics_steep", "perturb", "redraw", "copula", "recycled", "smote"):
        print(f"{m:5s} {c:14s} asym {q('asym', m, c)}")
    print(f"{m:5s} baseline_long asym {q('asym', m, 'baseline_long', ratio=0)}")
    for c in ("physics", "copula", "perturb"):
        print(f"{m:5s} {c:8s} rho_storm {q('rho_storm', m, c)} | rec50 {q('rec50', m, c)}")
        print(f"{m:5s} {c:8s} rec50 @24 {q('rec50', m, c, lead=24)}")
    print(f"{m:5s} physics vs baseline_long {q('asym', m, 'physics', ref='baseline_long')}")
    for L in (24, 72):
        print(f"{m:5s} perturb asym @{L} {q('asym', m, 'perturb', lead=L)}")
ref = pv[(pv.exp == "main") & (pv.metric == "rec50") & (pv.lead == 48) & (pv.cond == "physics") & (pv.ratio == 5)]
print("baseline rec50 (ref_mean):", ref[["model", "ref_mean"]].to_dict("records"))
sb = pd.read_csv(S / "storm_bootstrap.csv")
print(sb[(sb.exp == "main") & (sb.reference == "baseline") & (sb.cond == "physics") & (sb.ratio == 5) & (sb.lead == 48)]
      [["model", "mean_diff", "boot_lo", "boot_hi"]].to_string(index=False))
dm = pd.read_csv(S / "diebold_mariano.csv")
print(dm[(dm.exp == "main") & (dm.reference == "baseline") & (dm.ratio == 5) & (dm.lead == 48) & (dm.model == "xgb")]
      [["cond", "share_sig_better", "share_sig_worse", "pooled_p"]].to_string(index=False))
iv = pd.read_csv(S / "info_vs_recycle.csv")
print(iv[(iv.exp == "main") & (iv.lead == 48) & (iv.ratio == 5) & iv.comparison.isin(["pair: physics - recycled", "group: info - recycle"])]
      [["metric", "model", "comparison", "mean", "ci_lo", "ci_hi", "t_p_holm"]].to_string(index=False))
fv = pd.read_csv(S / "fidelity_vs_gain.csv")
print(fv[(fv.exp == "main") & (fv.model == "xgb") & (fv.leads.astype(str) == "48") & (fv.level == "method_means")]
      [["gain_metric", "fidelity", "n", "spearman", "spearman_p", "pearson"]].to_string(index=False))
sc = S / "scarcity.csv"
if sc.exists():
    d = pd.read_csv(sc)
    d = d[(d.metric == "asym") & (d.lead == 48)]
    print(d.pivot_table(index=["model", "method", "ratio"], columns="n_storms", values="gain_mean").round(4).to_string())
