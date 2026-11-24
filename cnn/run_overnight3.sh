#!/bin/zsh
# Third part of the unattended run: lead-time experiment, then retrain the U-Net once every
# tree-height label is in, and refresh the comparison and figures.
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
C=data/processed/cnn
LOG=$C/overnight.log
say() { echo "[$(date '+%a %H:%M')] $*" >> $LOG; }
step() { local name=$1; shift; say "START $name"; "$@" > $C/step_$name.log 2>&1; local rc=$?; say "END   $name (exit $rc)"; return $rc; }
wait_for() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }
say "third-part script started"

for L in 12 24 48 72; do
  step forecast_L$L $PY -u cnn/forecast_features.py --lead $L
done
step lead_time $PY -u cnn/lead_time.py
step figures_lead $PY -u cnn/figures.py --only lead_time

say "waiting for tree-height labels"
wait_for pretext_labels.py
say "tree-height labels finished: $(grep -c . $C/step_labels.log) log lines"
[[ -d $C/pretext_v1 ]] || cp -r $C/pretext $C/pretext_v1
cp $C/emb_pretext.npz $C/emb_pretext_v1.npz 2>/dev/null
rm -f $C/pretext/best.pt $C/pretext/last.pt $C/pretext/history.csv
step train_unet_v2 $PY -u cnn/train_pretext.py --epochs 20 --batch 16 --workers 6
step embed_pretext_v2 $PY -u cnn/embed_tiles.py --model pretext
step evaluate_v2 $PY -u cnn/evaluate.py
step figures_v2 $PY -u cnn/figures.py
say "third part finished"
