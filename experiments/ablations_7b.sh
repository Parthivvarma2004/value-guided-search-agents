#!/usr/bin/env bash
# Table 2, seed 0, 7,533-token soft cap: K in {2, 5} (K=3 is in softcap_7b), MCTS with N=5,
# and beam with the hand-written score. The random-score row comes from random_scores.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/ablations_7b
SPLIT="validation[:300]"
gate=(--sampling diverse --gate either --gate-value 0.33 --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1)

for k in 2 5; do
  run_sharded $OUT/beam_K${k}_W1_gate.jsonl --method beam --beam-width 1 --K $k --scorer vtheta "${gate[@]}" --split "$SPLIT"
  run_sharded $OUT/mcts_K${k}_N3_gate.jsonl --method mcts --N 3 --K $k --scorer vtheta "${gate[@]}" --split "$SPLIT"
  run_sharded $OUT/phs_K${k}_gate.jsonl --method phs --K $k --scorer vtheta "${gate[@]}" --split "$SPLIT"
done
run_sharded $OUT/mcts_K3_N5_gate.jsonl --method mcts --N 5 --K 3 --scorer vtheta "${gate[@]}" --split "$SPLIT"
run_sharded $OUT/beam_K3_W1_gate_heuristic.jsonl --method beam --beam-width 1 --K 3 --scorer heuristic \
  "${gate[@]}" --split "$SPLIT"
$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
