"""Regenerate Mark's Milestone 2 simulation samples without touching m2/.

m2/out/samples.npz is git-ignored, so it is not in the repo. This script runs Mark's own code unchanged
(m2/simulate.py with 50 scenarios, then m2/run.py: 5-member fragility ensemble, 4 draws per scenario = 200
samples per county) and only redirects where the outputs are written, to M3/cache/.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python M3/regen_sim.py

CPU only. Seeds are the ones hard-coded in m2/ (scenario seed 0, ensemble seeds 0-4, sampling seed 0).
"""
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "M3/cache"
CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from m2 import simulate                     # noqa: E402
from m2 import run                          # noqa: E402
from m2.data import split                   # noqa: E402

M2_OUT = ROOT / "m2/out"
simulate.OUT = CACHE                        # redirect every write (and run.py's reads) to M3/cache
run.OUT = CACHE


def main():
    t0 = time.time()
    shutil.copy2(M2_OUT / "baselines.parquet", CACHE / "baselines.parquet")     # run.py reads it from OUT
    if not (CACHE / "scenarios.parquet").exists():
        simulate.simulate(sorted(split()[1]), n_scen=50)
        print(f"scenarios done ({time.time() - t0:.0f} s)", flush=True)
    run.main()
    print(f"all done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
