#!/usr/bin/env bash
# Table 1, Qwen2.5-32B: greedy (7,533-token soft cap) and beam / MCTS / PHS (20k hard cap), 3 seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/qwen32b
SPLIT="validation[:300]"

run_sharded $OUT/greedy.jsonl --method greedy --model qwen2.5:32b --split "$SPLIT"
for seed in 0 1 2; do
  common=(--model qwen2.5:32b --split "$SPLIT" --seed $seed --scorer vtheta --K 3 --sampling diverse --gate either
          --gate-value 0.33 --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1
          --max-query-tokens 20000 --hard-budget)
  run_sharded $OUT/beam_K3_W1_cap20000_s$seed.jsonl --method beam --beam-width 1 "${common[@]}"
  run_sharded $OUT/mcts_K3_N3_cap20000_s$seed.jsonl --method mcts --N 3 "${common[@]}"
  run_sharded $OUT/phs_K3_cap20000_s$seed.jsonl --method phs "${common[@]}"
done
$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
