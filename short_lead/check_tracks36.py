"""Phase 1 check: do the rebuilt 36 h tracks equal Anthony's outage/simulated_tracks.npz once the random-number
stream is consumed as in cnn/mc_tracks.py build() (200 test-time tracks, then K_AUG training-augmentation tracks per
storm from the same generator)? The augmentation draws are discarded; only the stream position matters.

    .venv/bin/python short_lead/check_tracks36.py   -> data/tracks_L36_anthony.npz (identical to the saved file if OK)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "cnn")]
import outage_pipeline as op  # noqa: E402
from build_lead import advisories  # noqa: E402
from mc_tracks import best_tracks, geometry, perturb, synthetic_forecast  # noqa: E402

d = pd.read_parquet(op.PROC / "modeling_table.parquet")
t = pd.read_parquet(HERE / "data/table_L36.parquet", columns=["storm_id", "fips", "adv_k"]) if False else \
    pd.read_parquet(HERE / "data/table_L36.parquet", columns=["storm_id", "issued"])
issued = t.groupby("storm_id").issued.first()
adv = {}
for sid in sorted(d.storm_id.unique()):
    if pd.isna(issued.get(sid)):
        continue
    a = [x for x in advisories(sid) if x["issued"] == issued[sid]][0]
    adv[sid] = dict(F=a["F"], vmax=a["vmax"], T=a["T"], tau=a["tau"], synoptic=a["syn"])
bt = best_tracks(d, adv)
K_AUG = 1   # found by search: the export consumed ONE augmentation draw per storm (21 normals after storm 1)
rng = np.random.default_rng(0)
out = {}
for sid, g in d.groupby("storm_id"):
    if sid not in adv:
        continue
    P, a = g[["cx", "cy"]].to_numpy(), adv[sid]
    out[sid] = np.stack([geometry(P, *perturb(a["F"], a["vmax"], a["tau"], rng, 1.0), a["T"]) for _ in range(200)]).astype(np.float32)
    sf = synthetic_forecast(bt[sid], a)
    if sf is not None:
        for _ in range(K_AUG):
            perturb(sf[0], sf[1], sf[3], rng, 1.0)
np.savez_compressed(HERE / "data/tracks_L36_anthony.npz", **out)
z = np.load(HERE.parent / "outage/simulated_tracks.npz")
diff = max(float(np.nanmax(np.abs(z[k].astype(float) - out[k].astype(float)))) for k in z.files)
print(f"{len(out)} storms; max |difference| from outage/simulated_tracks.npz: {diff:.2e} -> "
      f"{'IDENTICAL' if diff < 1e-3 else 'DIFFERENT'}")
