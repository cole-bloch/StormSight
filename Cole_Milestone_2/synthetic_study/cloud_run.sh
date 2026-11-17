#!/usr/bin/env bash
# Run a block of Monte Carlo seeds on another machine (cloud agent / teammate laptop).
#   bash cloud_run.sh <first_seed> <n_seeds> "<exp list>"
#   e.g. bash cloud_run.sh 100 20 "main main_gru scarce30 scarce15"
# Results land in results/raw/<exp>_s<seed>_*.parquet (one set per seed; finished seeds are skipped on rerun).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
W=${WORKERS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu)}
mkdir -p results/raw
for e in $3; do "$PY" montecarlo.py "$e" "$1" "$2" --workers "$W"; done
echo "CLOUD_BLOCK_DONE first=$1 n=$2 exps=$3"
