#!/bin/zsh
# watchdog.sh <dir> <stall_minutes> <max_restarts> <command...>
# Runs a resumable command; if nothing in <dir> is created or rewritten for <stall_minutes>, kills it
# and starts it again (it resumes where it stopped). Gives up after <max_restarts> restarts.
dir=$1; stall=$2; max=$3; shift 3
sig() { ls -lt "$dir" 2>/dev/null | sed -n 2p; ls -1 "$dir" 2>/dev/null | wc -l; }
for attempt in $(seq 0 $max); do
  "$@" &
  pid=$!
  last=$(sig); idle=0
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    now=$(sig)
    if [[ $now == $last ]]; then idle=$((idle + 1)); else idle=0; last=$now; fi
    if (( idle >= stall )); then
      echo "[watchdog] nothing written in $dir for $stall min; restarting (attempt $((attempt + 1)))"
      kill $pid; sleep 5; kill -9 $pid 2>/dev/null
      break
    fi
  done
  if ! kill -0 $pid 2>/dev/null && (( idle < stall )); then
    wait $pid; exit $?
  fi
done
exit 1
