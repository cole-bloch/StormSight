"""Joins the report parts into followup/REPORT.md and fills the terrain-ablation section from its result table."""
from pathlib import Path
import pandas as pd
H = Path(__file__).resolve().parent
t = pd.read_csv(H.parent / "results/ablation_terrain.csv")
f = lambda r, k: f"{r[k]:+.2f} ({r[k + '_lo']:+.2f} to {r[k + '_hi']:+.2f})".replace("-", "−")
a = t[t.kind.isin(["add one", "all types", "both"])]
N = {"tree_frac": "Share of land under trees", "tree_h": "Mean height of trees", "tall_frac": "Share under trees taller than 10 m", "built_frac": "Share of built-up land",
     "built_near_tree": "Share of built-up land within 30 m of trees", "built_near_tall": "Share of built-up land within 30 m of tall trees", "trees_near_built": "Share of land that is trees within 30 m of built-up land",
     "water_frac": "Share of open water", "crop_frac": "Share of cropland"}
b = t[t.kind == "drop one"].assign(what=lambda x: x.what.map(N))
sec = ["### 2.6 Ablation of the county U-Net output, one terrain type at a time\n",
       "The model without any land measure scores 69.04% error removed and a 70.5% hit rate. Each terrain share was added to it alone "
       "and the whole model retrained; then each of the nine land measures was removed from the final model in turn.\n",
       "![Terrain ablation](figures/terrain_ablation.png)\n",
       "| Added to the model without land measures | Error removed | Hit rate | Change in error removed (95% range) | Change in hit rate (95% range) |", "|---|---|---|---|---|"]
sec += [f"| {r['what']} | {r['removed_w']:.2f} | {r['hit_w']:.1f} | {f(r, 'vs_no_land_removed_w')} | {f(r, 'vs_no_land_hit_w')} |" for r in a.to_dict("records")]
sec += ["| The nine land measures (final model) | 69.29 | 71.2 | +0.25 (−0.02 to +0.55) | +0.70 (−1.63 to +2.38) |", "",
        "| Removed from the final model | Error removed | Hit rate | Change in error removed (95% range) | Change in hit rate (95% range) |", "|---|---|---|---|---|"]
sec += [f"| {r['what']} | {r['removed_w']:.2f} | {r['hit_w']:.1f} | {f(r, 'vs_final_removed_w')} | {f(r, 'vs_final_hit_w')} |" for r in b.to_dict("records")]
body = "".join((H / p).read_text() for p in ("1_unified.md", "2_factors.md", "3_storms.md", "4_files.md"))
note = (H / "2_6_notes.md").read_text() if (H / "2_6_notes.md").exists() else ""
(H.parent / "REPORT.md").write_text(body.replace("TERRAIN_ABLATION", "\n".join(sec) + "\n\n" + note))
print("wrote REPORT.md", len(body))
