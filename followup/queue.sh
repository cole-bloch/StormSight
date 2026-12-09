#!/bin/zsh
# runs the remaining retraining jobs one after another, after the group ablation has finished
cd /Users/anthony/StormSight/followup
while pgrep -f "ablation.py drop" > /dev/null; do sleep 20; done
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python unified_xgb.py > results/unified_xgb.log 2>&1
PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python terrain_ablation.py > results/terrain_ablation.log 2>&1
