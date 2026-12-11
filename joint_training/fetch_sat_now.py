"""satellite/fetch.py without the pictures 3 h earlier (frames=1 everywhere: satellite/train.py, sat_early.py, latents.py
never read them). Halves the GridSat files read. Run from satellite/: ../.venv/bin/python ../joint_training/fetch_sat_now.py"""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "satellite"))
import fetch  # noqa: E402

_jobs = fetch.jobs
fetch.jobs = lambda: _jobs().pipe(lambda d: d[~d.dest.str.endswith("_prev.npz")])

if __name__ == "__main__":
    fetch.PROCS = 3                      # 8 processes x 8 threads used ~5.5 GB of this laptop's 8 GB; the line is the limit anyway
    mp.set_start_method("fork")          # worker processes inherit the patched job list
    fetch.main()
