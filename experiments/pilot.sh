#!/usr/bin/env bash
# 20-question pilot for the exclusion note (Section 5): how often K=3 samples repeat the greedy action.
# beam_iid.jsonl in results/pilot was run with an earlier version of the code (before forced finishes).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}

for sampling in iid diverse; do
  $PY -m experiments.run_search --method beam --scorer heuristic --sampling $sampling --split "validation[:20]" \
    --delta-prune 0.1 --delta-abort 0.15 --output results/pilot/beam_$sampling.jsonl
done
