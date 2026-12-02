#!/usr/bin/env python3
"""Recreate tile-inventory figures from StormSight's processed summary.

Run from repository root: python cv_section/analyze_tiles.py
Optional --summary PATH overrides the JSON input; --outdir PATH changes outputs.
This analyzes tile counts, not image pixels or model performance.
"""
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('--summary', type=Path, default=ROOT/'data/processed/data_sufficiency_summary.json')
p.add_argument('--outdir', type=Path, default=Path(__file__).resolve().parent/'figures')
a = p.parse_args()
s = json.loads(a.summary.read_text())
a.outdir.mkdir(parents=True, exist_ok=True)

# Scope / inventory comparison
fig, ax = plt.subplots(figsize=(8.2, 4.5))
labels = ['All county tiles', 'Road or urban\n(candidate pool)', 'Urban only', 'Cap at 64\nper pair']
vals = [s['patches_total_all_tiles'], s['patches_total_road_or_urban'], s['patches_total_urban_only'], s['patches_total_cap64']]
colors = ['#aeb9c4', '#147d92', '#55a6a3', '#e19b45']
bars = ax.bar(labels, [v/1e6 for v in vals], color=colors, width=.66)
ax.set_ylabel('Candidate 2.56 km tiles (millions)')
ax.set_title('Tile inventory and a practical sampling cap')
ax.grid(axis='y', alpha=.2)
ax.set_axisbelow(True)
for b,v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, b.get_height()+.035, f'{v/1e6:.2f}M', ha='center', fontsize=10)
ax.set_ylim(0, max(vals)/1e6*1.2)
fig.tight_layout(); fig.savefig(a.outdir/'tile_inventory.png', dpi=200); plt.close(fig)

# Per-label distribution as known summary statistics; show interval, median, and mean implied by totals.
pairs=s['modeling_pairs']; total=s['patches_total_road_or_urban']; med=s['patches_per_pair_median']; lo,hi=s['patches_per_pair_p10_p90']
fig, ax = plt.subplots(figsize=(7.6, 2.6))
ax.hlines(0, lo, hi, color='#147d92', linewidth=8, alpha=.75)
ax.scatter([med], [0], color='#e19b45', s=100, zorder=3, label=f'Median: {med:.0f}')
ax.scatter([total/pairs], [0], color='#263746', marker='D', s=55, zorder=3, label=f'Mean: {total/pairs:.1f}')
ax.set_yticks([]); ax.set_xlabel('Candidate tiles per county–storm pair')
ax.set_title(f'Highly variable tile count across {pairs:,} labeled pairs (10th–90th percentile)')
ax.legend(frameon=False, ncol=2, loc='upper right'); ax.grid(axis='x', alpha=.2)
fig.tight_layout(); fig.savefig(a.outdir/'tiles_per_pair.png', dpi=200); plt.close(fig)

print(f"pairs={pairs}; counties={s['modeling_distinct_counties']}; storms={s['modeling_storms']}")
print(f"candidate_tiles={total}; median={med}; p10-p90={lo}-{hi}; outputs={a.outdir}")
