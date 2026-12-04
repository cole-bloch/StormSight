#!/bin/bash
# Overnight queue for the remaining short_lead phases. Each step logs to short_lead/results/log_<step>.txt and a
# one-line status to short_lead/results/queue.log; a failed step is logged and the queue moves on.
#     nohup bash short_lead/overnight.sh &
# Waits use pgrep patterns with a bracket ("Pytho[n]") so they match only the real Python process, never a shell
# whose command line contains the pattern text (macOS pgrep -f would otherwise match the waiting shells: deadlock).
cd "$(dirname "$0")/.." || exit 1
PY=".venv/bin/python -u"
export PYTHONDONTWRITEBYTECODE=1
Q=short_lead/results/queue.log
say() { echo "[$(date '+%a %H:%M')] $*" >> $Q; }
step() {  # step <name> <command...>
  local name=$1; shift
  say "START $name"
  "$@" > short_lead/results/log_$name.txt 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then say "END   $name (ok)"; else say "FAILED $name (exit $rc)"; fi
}
wait_py() { while pgrep -f "$1" > /dev/null; do sleep 30; done; }

say "queue (re)started with safe waits"
wait_py "MacOS/Pytho[n] -u short_lead/curve.py A"
say "Phase 2 (curve A) finished"

( step prepend24 $PY short_lead/build_lead.py --lead 24 --prepend on
  step curve_B $PY short_lead/curve.py B ) &
CB=$!
( step gefs4 $PY short_lead/gefs4.py ) &
G4=$!

until grep -q "DONE L3 synoptic" short_lead/results/log_hrrr_prefetch.txt 2>/dev/null; do
  pgrep -f "from hrrr_test import add_hrr[r]" > /dev/null || pgrep -f "MacOS/Pytho[n] -u -$" > /dev/null || break
  sleep 30
done
say "HRRR prefetch finished or stopped"
step hrrr_test_A $PY short_lead/hrrr_test.py --leads 18,12,9,6,3 --kinds hourly,synoptic

wait $CB
say "Phase 4 (curve B) finished"
step check_prepend $PY short_lead/check_prepend.py
for L in 24 12 6 3; do step observed_L$L $PY short_lead/observed.py --lead $L; done
wait $G4
step analysis $PY short_lead/analysis.py
step figures $PY short_lead/figures.py
say "queue finished"
