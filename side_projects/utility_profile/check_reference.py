"""Step 1: the harness reproduces the reference predictions exactly (max abs diff < 1e-9), else stop.

    .venv/bin/python utility_profile/check_reference.py > utility_profile/results/check_reference.txt
"""
import time

import numpy as np

from harness import KEY, LEADS, S, reference, run

ok = True
for lead in LEADS:
    t0 = time.time()
    p = run(lead)
    r = reference(lead)
    m = p.merge(r[KEY + ["pred"]], on=KEY, suffixes=("", "_ref"), validate="one_to_one")
    diff = np.abs(m.pred - m.pred_ref).max()
    ok &= len(m) == len(r) == 10567 and diff < 1e-9
    print(f"{lead}: {len(m)} pairs, max abs diff {diff:.1e} ({time.time() - t0:.0f} s) | {S.fmt(S.metrics(S.attach(p)))}")
print("REFERENCE REPRODUCED" if ok else "REFERENCE NOT REPRODUCED - STOP")
