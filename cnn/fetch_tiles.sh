#!/bin/zsh
# Download the county tiles (main source, then Microsoft archive for 2016 and anything missing). Restarts itself after 10 idle minutes. Safe to re-run: finished tiles are skipped.
cd /Users/anthony/StormSight
T=data/processed/cnn/tiles
run() {
for round in $(seq 1 60); do
  .venv/bin/python cnn/s2_tiles.py --workers 2 "$@" >> data/processed/cnn/s2_tiles.log 2>&1 &
  pid=$!
  last=$(ls $T | wc -l); idle=0
  while kill -0 $pid 2>/dev/null; do
    sleep 15
    n=$(ls $T | wc -l)
    if [ "$n" -gt "$last" ]; then last=$n; idle=0; else idle=$((idle+15)); fi
    if [ $idle -ge 600 ]; then echo "watchdog: stalled at $n tiles, restarting (round $round)" >> data/processed/cnn/s2_tiles.log; kill $pid; sleep 3; break; fi
  done
  if ! kill -0 $pid 2>/dev/null && [ $idle -lt 600 ]; then wait $pid; echo "watchdog: run ended with code $? at $(ls $T | wc -l) tiles" >> data/processed/cnn/s2_tiles.log; return 0; fi
done
}
run
echo "=== main source pass over, starting Microsoft archive pass ===" >> data/processed/cnn/s2_tiles.log
run --source pc --fill
