#!/bin/zsh
# Second half of the unattended run (tiles are done; labels are already running under a watchdog).
# The U-Net starts at once; the honest storm CNN starts as soon as the forecast features exist.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
C=data/processed/cnn
LOG=$C/overnight.log
say() { echo "[$(date '+%a %H:%M')] $*" >> $LOG; }
step() {
  local name=$1; shift
  say "START $name"
  "$@" > $C/step_$name.log 2>&1
  local rc=$?
  say "END   $name (exit $rc)"
  return $rc
}
wait_for() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }
say "second-half script started"

( wait_for forecast_features.py
  if [[ -f $C/forecast_storm_county.parquet ]]; then
    step storm_cnn_forecast $PY -u cnn/train_storm_cnn.py --mode forecast --epochs 20 --seeds 2
  else
    say "forecast features missing; honest CNN skipped"
  fi ) &
CNN_PID=$!

step embed_ssl4eo $PY -u cnn/embed_tiles.py --model ssl4eo
step train_unet $PY -u cnn/train_pretext.py --epochs 20 --batch 16 --workers 6
step embed_pretext $PY -u cnn/embed_tiles.py --model pretext
wait $CNN_PID
step storm_cnn_forecast_pretext $PY -u cnn/train_storm_cnn.py --mode forecast --emb pretext --epochs 20 --seeds 2
step evaluate $PY -u cnn/evaluate.py
step figures $PY -u cnn/figures.py
say "main work finished; tree-height labels may still be running"
wait_for pretext_labels.py
say "overnight run finished"
