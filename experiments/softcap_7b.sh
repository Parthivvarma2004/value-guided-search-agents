#!/usr/bin/env bash
# Qwen2.5-7B search under the same 7,533-token soft cap as greedy (3 seeds), and the LATS baseline.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/softcap_7b
SPLIT="validation[:300]"

for seed in 0 1 2; do
  common=(--split "$SPLIT" --seed $seed --scorer vtheta --K 3 --sampling diverse
          --gate either --gate-value 0.33 --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1)
  run_sharded $OUT/beam_K3_W1_gate_s$seed.jsonl --method beam --beam-width 1 "${common[@]}"
  run_sharded $OUT/mcts_K3_N3_gate_s$seed.jsonl --method mcts --N 3 "${common[@]}"
  run_sharded $OUT/phs_K3_gate_s$seed.jsonl --method phs "${common[@]}"
done
# LATS: LLM self-evaluation as the value, no gate, no pruning
run_sharded $OUT/lats_K5_N3_s0.jsonl --method lats --K 5 --N 3 --sampling diverse --split "$SPLIT"
$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
