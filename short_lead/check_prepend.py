"""Phase 2 check: the past-track fix (prepend mode) must change nothing at leads >= 24 h.

At 24 h the chosen advisory is issued <= landfall - 24 h = the start of the training window, so no past points can be
added. The only other change in prepend mode is the clean-up of the forecast itself (duplicate points dropped, the
current position timed at the issue time), so any difference measures that clean-up alone.

    .venv/bin/python short_lead/check_prepend.py     (after build_lead.py --lead 24 --prepend on)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402
from build_lead import GEO  # noqa: E402
from run_model import run  # noqa: E402

a = pd.read_parquet(HERE / "data/table_L24.parquet")
b = pd.read_parquet(HERE / "data/table_L24_prep.parquet")
lines = [f"past-track points added at 24 h: max {b.past_pts.max():.0f} (must be 0)"]
for c in GEO:
    diff = np.abs(a[c] - b[c])
    lines.append(f"  {c:20s} counties changed {(diff > 1e-6).mean():6.1%}   max change {np.nanmax(diff):.3g}")
p = run("L24_prep", out="check_L24_prep")
c, mb, ma = S.compare(S.attach(p), S.attach(pd.read_parquet(HERE / "results/pred_A_L24.parquet")))
lines.append("without fix: " + S.fmt(ma))
lines.append("with fix:    " + S.fmt(mb))
lines.append(f"difference: hit_w {c['d_hit_w']:+.2f} [{c['d_hit_w_lo']:+.2f}, {c['d_hit_w_hi']:+.2f}], "
             f"error removed {c['d_removed_w']:+.2f} [{c['d_removed_w_lo']:+.2f}, {c['d_removed_w_hi']:+.2f}]")
print("\n".join(lines))
(HERE / "results/check_prepend24.txt").write_text("\n".join(lines) + "\n")
