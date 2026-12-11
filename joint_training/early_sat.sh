#!/bin/bash
# Start homemade/sat_early.py as soon as every 2000-2017 picture is in (it trains on 2000-2015 and reads 2016-2017),
# instead of waiting for 2018-2025. Marks the stage done for run_all.sh.
cd "$(dirname "$0")/.."
PY=$PWD/.venv/bin/python
until $PY -c "
import os, sys, pandas as pd
s = pd.read_parquet('data/satellite/samples.parquet'); s = s[s.time.dt.year <= 2017]
have = set(os.listdir('data/satellite/crops'))
miss = sum(f'{a}_{b:%Y%m%d%H}.npz' not in have for a, b in zip(s.storm_id, s.time))
sys.exit(0 if miss <= 5 else 1)"; do sleep 60; done
echo "$(date '+%m-%d %H:%M') start sat_early (early start)" >> joint_training/logs/run_all.log
cd homemade && mkdir -p data && caffeinate -i -s env PYTHONPATH=$PWD/../joint_training/.torch $PY sat_early.py >> ../joint_training/logs/sat_early.log 2>&1 && touch ../joint_training/data/markers/sat_early && echo "$(date '+%m-%d %H:%M') done  sat_early" >> ../joint_training/logs/run_all.log
