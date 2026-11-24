#!/bin/zsh
# Runs every remaining step of the CNN pipeline unattended, in order, logging to
# data/processed/cnn/overnight.log. A failed step is logged and the script carries on with the
# steps that do not depend on it.
#
#     nohup zsh cnn/run_overnight.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python
C=data/processed/cnn
LOG=$C/overnight.log
say() { echo "[$(date '+%a %H:%M')] $*" >> $LOG; }
step() {   # step <name> <command...>: run, log start / end / exit code
  local name=$1; shift
  say "START $name"
  "$@" > $C/step_$name.log 2>&1
  local rc=$?
  say "END   $name (exit $rc)"
  return $rc
}
wait_for() { while pgrep -f "$1" > /dev/null; do sleep 60; done; }

say "overnight run started"

# 1. finish the Sentinel-2 tiles: AWS pass, then Planetary Computer for anything still missing.
#    Each pass runs under a watchdog that restarts it if no new tile appears for 10 minutes.
step aws_tiles zsh cnn/watchdog.sh $C/tiles 10 8 $PY -u cnn/s2_tiles.py --source aws --workers 32
step pc_fill zsh cnn/watchdog.sh $C/tiles 10 4 $PY -u cnn/s2_tiles.py --source pc --fill --workers 4
step pc_fill_retry zsh cnn/watchdog.sh $C/tiles 10 2 $PY -u cnn/s2_tiles.py --source pc --fill --workers 2
say "tiles on disk: $(ls $C/tiles | grep -c npz)"

# 2. labels for every tile: land cover first (fast), then tree height (slow; keeps running)
pkill -f pretext_labels.py; sleep 5
$PY - <<'PYEOF' >> $LOG 2>&1
# drop label files that were cut off mid-write when the old job was stopped (they are rebuilt)
import numpy as np, pathlib
bad = 0
for f in pathlib.Path("data/processed/cnn/labels").glob("*.npz"):
    try:
        with np.load(f) as z:
            z["lc"]; z["chm"]
    except Exception:
        f.unlink(); bad += 1
for f in pathlib.Path("data/processed/cnn/labels").glob("*.tmp.npz"):
    f.unlink()
print(f"removed {bad} damaged label files")
PYEOF
zsh cnn/watchdog.sh $C/labels 30 6 $PY -u cnn/pretext_labels.py --workers 8 > $C/step_labels.log 2>&1 &
LABELS_PID=$!
say "labels started (pid $LABELS_PID)"
while ! grep -q "canopy:" $C/step_labels.log && kill -0 $LABELS_PID 2>/dev/null; do sleep 60; done
say "land-cover labels done: $(ls $C/labels | grep -c npz) label files"

# 3. honest storm-map CNN (needs the forecast features; runs alongside the U-Net)
wait_for forecast_features.py
( step storm_cnn_forecast $PY -u cnn/train_storm_cnn.py --mode forecast --epochs 20 --seeds 2 ) &
CNN_PID=$!

# 4. frozen SSL4EO descriptions of every tile
step embed_ssl4eo $PY -u cnn/embed_tiles.py --model ssl4eo

# 5. train the U-Net from scratch on land cover + tree height
step train_unet $PY -u cnn/train_pretext.py --epochs 20 --batch 16 --workers 6

# 6. describe every tile with our own trained encoder
step embed_pretext $PY -u cnn/embed_tiles.py --model pretext

# 7. honest CNN with our satellite descriptions added
wait $CNN_PID
step storm_cnn_forecast_pretext $PY -u cnn/train_storm_cnn.py --mode forecast --emb pretext --epochs 20 --seeds 2

# 8. final comparison of every model, then the figures
step evaluate $PY -u cnn/evaluate.py
step figures $PY -u cnn/figures.py

say "waiting for tree-height labels to finish"
wait $LABELS_PID
say "tree-height labels finished"
say "overnight run finished"
