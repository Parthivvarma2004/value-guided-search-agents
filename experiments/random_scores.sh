#!/usr/bin/env bash
# Beam search with uniform random scores in place of V_theta, same thresholds, 3 seeds:
#   32B at the 20k hard cap (compare results/qwen32b/beam_K3_W1_cap20000_s*)
#   7B at the 7,533 soft cap (compare results/softcap_7b/beam_K3_W1_gate_s*)
set -uo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/random_scores
beam=(--method beam --K 3 --beam-width 1 --sampling diverse --gate either --gate-value 0.33 --gate-entropy 0.08
      --delta-prune 0.1 --delta-abort 0.1 --scorer random --split "validation[:300]")

for seed in 0 1 2; do
  run_sharded $OUT/beam32b_cap20000_s$seed.jsonl "${beam[@]}" --model qwen2.5:32b --seed $seed \
    --max-query-tokens 20000 --hard-budget
done
for seed in 0 1 2; do
  run_sharded $OUT/beam7b_cap7533_s$seed.jsonl "${beam[@]}" --model qwen2.5:7b --seed $seed --max-query-tokens 7533
done
for f in $OUT/beam32b_cap20000_s $OUT/beam7b_cap7533_s; do
  $PY -m experiments.summarize "$f*.jsonl"
done
