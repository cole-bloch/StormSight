#!/usr/bin/env bash
# Pull result files pushed by cloud workers (branches cole-synthetic-study-results-*) into results/raw/
# without touching the working tree's branch. Never overwrites a seed that already exists locally.
set -uo pipefail
cd "$(dirname "$0")/../.."
git fetch origin 'refs/heads/cole-synthetic-study-results-*:refs/remotes/origin/cole-synthetic-study-results-*' -q 2>/dev/null
RAW=Cole_Milestone_2/synthetic_study/results/raw
for b in $(git branch -r --list 'origin/cole-synthetic-study-results-*'); do
  n=0
  for f in $(git ls-tree -r --name-only "$b" -- "$RAW" | grep '\.parquet$' | grep -v '\.tmp\.'); do
    if [ ! -e "$f" ]; then git show "$b:$f" > "$f"; n=$((n+1)); fi
  done
  echo "$b: copied $n new files"
done
for e in main main_gru scarce30 scarce15; do printf "%s=%s " $e $(ls $RAW/${e}_s*_metrics.parquet 2>/dev/null | wc -l | tr -d ' '); done; echo
