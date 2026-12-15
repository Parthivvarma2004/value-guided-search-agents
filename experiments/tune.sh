#!/usr/bin/env bash
# delta_prune x delta_abort grid for 7B beam search (K=3) on the tuning split validation[300:450].
# We picked dp = da = 0.1 and used it for every method and both models.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/tune

for dp in 0.05 0.1 0.2; do
  for da in 0.1 0.2 0.3; do
    run_sharded $OUT/beam_K3_W1_gate_dp${dp}_da${da}.jsonl --method beam --scorer vtheta --K 3 --beam-width 1 \
      --sampling diverse --gate either --gate-value 0.33 --gate-entropy 0.08 --split "validation[300:450]" \
      --delta-prune $dp --delta-abort $da --no-value-log
  done
done
$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
