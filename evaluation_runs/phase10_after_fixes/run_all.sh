#!/bin/bash
# The ten queries live, one at a time. Usage: run_all.sh q03 q01 ...   Stops when the daily allowance is used up.
cd "$(dirname "$0")/../.." || exit 1
for q in "$@"; do
  .venv/bin/python evaluation/run_live.py "$q" evaluation_runs/phase10_after_fixes
  last=$(ls -dt evaluation_runs/phase10_after_fixes/"$q"/attempt* | head -1)
  if grep -q '"quota_exhausted"' "$last/run.json" "$last/state.json"; then echo "daily allowance used up at $q"; exit 2; fi
  sleep 45
done
