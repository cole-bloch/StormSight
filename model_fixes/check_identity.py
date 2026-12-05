"""PLAN section 3 check: with every switch off, model_fixes reproduces the saved short_lead predictions exactly
(A 36 h, B 3 h, C 3 h). Writes results/check_identity.txt."""
import time
import numpy as np
from common import HERE, KEY, features, load, loso_splits, ref, run_C, loso_nested_from_short_lead, run_split

lines = []
for v, L in (("A", 36), ("B", 3)):
    t0 = time.time()
    d, tr = load(f"L{L}" + ("_pc" if v == "B" else ""))
    p = run_split(d, features(v == "B"), tr, loso_splits(d.storm_id.unique()))
    r = ref(v, L).set_index(KEY).loc[p.set_index(KEY).index]
    diff = np.abs(p.pred.to_numpy() - r.pred.to_numpy()).max()
    assert diff == 0, diff
    lines.append(f"{v} {L} h: identical to short_lead (max abs diff {diff}), {time.time() - t0:.0f} s")
    print(lines[-1], flush=True)
t0 = time.time()
d, _ = load("L3_pc")
p, _ = run_C(3, loso_splits(d.storm_id.unique()), B_pred=ref("B", 3), nested=loso_nested_from_short_lead(3))
r = ref("C", 3).set_index(KEY).loc[p.set_index(KEY).index]
diff = np.abs(p.pred.to_numpy() - r.pred.to_numpy()).max()
assert diff == 0, diff
lines.append(f"C 3 h: identical to short_lead (max abs diff {diff}), {time.time() - t0:.0f} s")
print(lines[-1])
(HERE / "results/check_identity.txt").write_text("\n".join(lines) + "\n")
