#!/bin/sh
# Sequential; pauses PAUSE seconds (default 300) between queries. Stops at the first failure, except the already
# diagnosed one (Groq 413 "Request too large" ended the run): that is saved and the next query runs.
cd "$(dirname "$0")/../.." || exit 1
first=1
for q in "$@"; do
  [ $first = 1 ] || sleep "${PAUSE:-300}"; first=0
  if ! .venv/bin/python evaluation_runs/phase8_ten_query/run_query.py "$q"; then
    last=$(ls -d evaluation_runs/phase8_ten_query/$q/attempt* | tail -1)
    grep '"error": "LegalResearchFlowError' "$last/run.json" | grep -q 'Request too large' || { echo "STOPPED at $q"; exit 1; }
    echo "  (diagnosed 413; continuing)"
  fi
done
echo ALL DONE
