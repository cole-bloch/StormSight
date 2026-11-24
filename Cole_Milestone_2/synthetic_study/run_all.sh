#!/usr/bin/env bash
# Full reproducible pipeline. Every step checkpoints per seed, so rerunning resumes where it stopped.
#   bash run_all.sh            # full run (~90 min on 8 cores)
#   SEEDS=5 bash run_all.sh    # smoke-sized run
set -euo pipefail
cd "$(dirname "$0")"
PY=../../.venv/bin/python
SEEDS=${SEEDS:-200}
W=${WORKERS:-8}
$PY generate.py                                  # calibration check vs real labels (prints marginals)
$PY montecarlo.py main     0 "$SEEDS" --workers "$W"
$PY montecarlo.py main_gru 0 "$SEEDS" --workers "$W"
$PY montecarlo.py scarce30 0 "$SEEDS" --workers "$W"
$PY montecarlo.py scarce15 0 "$SEEDS" --workers "$W"
$PY stats.py
$PY report.py
