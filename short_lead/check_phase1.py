"""Phase 1 checks 2-4: the rebuilt 36 h storm-lead inputs and tracks against Anthony's saved export (outage/).

    .venv/bin/python short_lead/check_phase1.py     (after build_lead.py --lead 36)
Writes short_lead/results/phase1_checks.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from build_lead import LEAD_DEP  # noqa: E402
from run_model import run  # noqa: E402
import score as S  # noqa: E402

lines = []


def say(s):
    print(s, flush=True)
    lines.append(s)


ref = pd.read_parquet(ROOT / "outage/table.parquet")
new = pd.read_parquet(HERE / "data/table_L36.parquet")
assert (ref.fips.values == new.fips.values).all()
say("CHECK 2: rebuilt 36 h columns vs outage/table.parquet (max |difference|, NaN mismatches)")
worst = 0
for c in LEAD_DEP:
    a, b = ref[c].to_numpy(float), new[c].to_numpy(float)
    nan = int((np.isnan(a) != np.isnan(b)).sum())
    both = ~np.isnan(a) & ~np.isnan(b)
    diff = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
    bad = ref.storm_id[both & (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) > 1e-6)].unique()
    worst = max(worst, diff if nan == 0 else np.inf)
    say(f"  {c:20s} max diff {diff:.2e}  NaN mismatches {nan}" + (f"  storms off: {list(bad)[:6]}" if len(bad) else ""))
say(f"  -> {'PASS' if worst <= 1e-6 else 'FAIL'} (tolerance 1e-6)")

zr, zn = np.load(ROOT / "outage/simulated_tracks.npz"), np.load(HERE / "data/tracks_L36.npz")
say(f"Simulated tracks: {len(zr.files)} storms saved, {len(zn.files)} rebuilt; same storms: {set(zr.files) == set(zn.files)}")
td = max(float(np.nanmax(np.abs(zr[k].astype(float) - zn[k].astype(float)))) for k in zr.files if k in zn.files)
say(f"  max |difference| over all tracks: {td:.2e} -> {'identical (same seed)' if td < 1e-3 else 'different'}")

say("CHECK 3: rebuilt table + saved tracks reproduce outage/predictions.parquet")
p_saved = pd.read_parquet(ROOT / "outage/predictions.parquet")
p3 = run("L36", tracks="outage", out="check_L36_savedtracks")
say(f"  max |pred difference| {np.abs(p3.pred.values - p_saved.pred.values).max():.2e}")

say("CHECK 4: rebuilt table + newly simulated tracks")
p4 = run("L36", out="A_L36")
p5 = run("L36", tracks="L36_anthony", out="check_L36_anthonytracks")
for nm, p in (("saved (Anthony)", p_saved), ("rebuilt, own tracks", p4), ("rebuilt, his RNG", p5)):
    say(f"  {nm:16s} " + S.fmt(S.metrics(S.attach(p[["storm_id", "fips", "y", "pred"]]))))
(HERE / "results/phase1_checks.txt").write_text("\n".join(lines) + "\n")
