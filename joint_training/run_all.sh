#!/bin/bash
# The whole joint-training job, in order, resumable (a stage is skipped when its marker file exists).
# PyTorch (joint.py, sat_early.py) and XGBoost (refit.py) always run in separate processes.
#   stage A  satellite: retrain the 2000-2015 copy (homemade/sat_early.py); rebuild check of the original pipeline
#   stage B  boundary labels (boundary/labels.py)
#   stage C  control runs (starting networks, 10 groups) + refit
#   stage D  sat, satbnd runs (12 h), then sat at 36 h
#   stage E  county: land_base, controlR, county, all (needs the retrained county U-Net)
cd "$(dirname "$0")/.."
PY=$PWD/.venv/bin/python
# PyTorch scripts use PyTorch 2.9.1 (joint_training/.torch): 2.15 cannot train on the GPU under macOS 14
PYT="env PYTHONPATH=$PWD/joint_training/.torch $PY"
L=joint_training/logs
M=joint_training/data/markers
mkdir -p $M
say() { echo "$(date '+%m-%d %H:%M') $*" | tee -a $L/run_all.log; }
step() {  # marker, then command
  local m=$1; shift
  if [ -f $M/$m ]; then return 0; fi
  say "start $m"
  if caffeinate -i -s "$@" >> $L/$m.log 2>&1; then touch $M/$m; say "done  $m"; else say "FAILED $m (see $L/$m.log)"; return 1; fi
}
groups() {  # config lead: joint run + refit for the 10 groups, then score
  local c=$1 lead=$2
  for g in 0 1 2 3 4 5 6 7 8 9; do
    if [ "$c" != "controlR" ]; then step ${c}_L${lead}_g${g}_train $PYT joint_training/joint.py $c $g --lead $lead || return 1; fi
    step ${c}_L${lead}_g${g}_refit $PY joint_training/refit.py run $c $g $lead || return 1
  done
  step ${c}_L${lead}_score $PY joint_training/refit.py score $c $lead
}

until grep -q "sat_now round 4" $L/sat_now.log; do sleep 60; done
step sat_early bash -c "cd homemade && mkdir -p data && $PYT sat_early.py" || exit 1
step rebuild $PY joint_training/refit.py rebuild
until grep -q "boundary_frames done" $L/boundary_frames.log; do sleep 60; done
step boundary_labels bash -c "cd boundary && $PY labels.py" || exit 1
groups control 12 || exit 1
until [ -f $M/go_joint ]; do sleep 60; done          # set by hand once the trainer has been checked on one group
groups sat 12 || exit 1
groups satbnd 12 || exit 1
# county part: wait for the retrained county U-Net (after_downloads.sh)
until grep -q "county U-Net retrained" $L/queue.log 2>/dev/null; do sleep 120; done
step landbase $PYT joint_training/joint.py landbase 0 || exit 1
groups controlR 12 || exit 1
groups county 12 || exit 1
groups all 12 || exit 1
say "ALL 12 h RUNS DONE"
