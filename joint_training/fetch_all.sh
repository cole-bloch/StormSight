#!/bin/bash
# Downloads everything joint training needs that is not in git. Safe to re-run: finished files are skipped.
#   satellite crops (satellite/fetch.py), boundary frames (boundary/fetch_gridsat.py), Sentinel-2 county tiles (cnn/s2_tiles.py)
# Logs in joint_training/logs/. Runs under caffeinate (keep the laptop plugged in with the lid open).
cd "$(dirname "$0")/.."
PY=$PWD/.venv/bin/python
L=$PWD/joint_training/logs
T=$PWD/data/processed/cnn/tiles
PARTS=${*:-sat boundary s2}   # which downloads to run

loop() {  # name, then the command; reruns until the command reports nothing failed (max 6 rounds)
  name=$1; shift
  for round in 1 2 3 4 5 6; do
    echo "=== $name round $round $(date)" >> $L/$name.log
    caffeinate -i -s "$@" >> $L/$name.log 2>&1
    if ! tail -20 $L/$name.log | grep -q "^failed"; then break; fi
  done
  echo "=== $name done $(date)" >> $L/$name.log
}

s2() {  # watchdog: restart a stalled tile run after 10 idle minutes
  for round in $(seq 1 30); do
    caffeinate -i -s $PY cnn/s2_tiles.py --workers 3 "$@" >> $L/s2_tiles.log 2>&1 &
    pid=$!; last=$(ls $T 2>/dev/null | wc -l); idle=0
    while kill -0 $pid 2>/dev/null; do
      sleep 15
      n=$(ls $T | wc -l)
      if [ "$n" -gt "$last" ]; then last=$n; idle=0; else idle=$((idle+15)); fi
      if [ $idle -ge 600 ]; then echo "watchdog: stalled at $n tiles, restarting" >> $L/s2_tiles.log; kill $pid; sleep 3; break; fi
    done
    if [ $idle -lt 600 ]; then wait $pid; return 0; fi
  done
}

case " $PARTS " in *" sat "*) (cd satellite && loop sat_crops $PY fetch.py) & ;; esac
case " $PARTS " in *" boundary "*) (cd boundary && loop boundary_frames $PY fetch_gridsat.py) & ;; esac
# Microsoft's copy (same ESA L2A product) for every county: 512-px blocks, about 4x fewer bytes per tile than AWS here
case " $PARTS " in *" s2 "*) ( s2 --source pc --fill; echo "=== pc pass over, AWS pass for anything missing $(date)" >> $L/s2_tiles.log; s2 --fill
  echo "=== s2 done $(date)" >> $L/s2_tiles.log ) & ;; esac
wait
echo "ALL FETCH DONE $(date)" >> $L/fetch_all.log
