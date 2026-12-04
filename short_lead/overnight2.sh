#!/bin/bash
# Follow-up queue: Phase 5 second way (observed signals as model inputs), then analysis + figures again.
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1
Q=short_lead/results/queue.log
say() { echo "[$(date '+%a %H:%M')] $*" >> $Q; }
until grep -qE "(END|FAILED) +observed_L3" $Q; do sleep 30; done
for L in 24 12 6 3; do
  say "START observed2_L$L"
  .venv/bin/python -u short_lead/observed2.py --lead $L > short_lead/results/log_observed2_L$L.txt 2>&1 && say "END   observed2_L$L (ok)" || say "FAILED observed2_L$L"
done
until grep -q "queue finished" $Q; do sleep 30; done
say "START analysis2"; .venv/bin/python -u short_lead/analysis.py > short_lead/results/log_analysis2.txt 2>&1 && say "END   analysis2 (ok)" || say "FAILED analysis2"
say "queue2 finished"
