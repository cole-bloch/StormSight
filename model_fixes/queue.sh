#!/bin/bash
# CPU queue for model_fixes (status in results/queue.log). Downloads run separately; their steps wait for them.
cd "$(dirname "$0")"
PY=../.venv/bin/python
log() { echo "[$(date +%H:%M)] $*" >> results/queue.log; }
step() { log "START $1"; $PY -u $2 > results/log_$1.txt 2>&1 && log "END   $1 (ok)" || log "FAILED $1 (exit $?)"; }
wait_py() { while pgrep -f "$1" > /dev/null; do sleep 20; done; }
wait_py "MacOS/Pytho[n] -u fix1_weights.py"
log "fix1 finished"
step fix2 fix2_stack.py
step fix5 fix5_baselines.py
step fix6 fix6_intervals.py
wait_py "MacOS/Pytho[n] -u fix3_gefs.py gfs_fill"
step fix3_patch "fix3_gefs.py patch"
step fix3_run "fix3_gefs.py run"
wait_py "MacOS/Pytho[n] -u fix4_asos.py download"
step fix4_features "fix4_asos.py features"
step fix4_run "fix4_asos.py run"
log "queue finished"
