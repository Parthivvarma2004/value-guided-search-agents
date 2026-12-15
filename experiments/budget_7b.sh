#!/usr/bin/env bash
# Figure 1(c): Qwen2.5-7B beam search and greedy under hard caps on C(q), seed 0.
# 2511 is B_token, GPT-4o's mean C(q). Greedy at 20k is in greedy20k.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/budget_7b
SPLIT="validation[:300]"

for cap in 2511 5000 10000 20000 40000; do
  run_sharded $OUT/beam_K3_hardcap$cap.jsonl --method beam --scorer vtheta --K 3 --beam-width 1 --sampling diverse \
    --gate either --gate-value 0.33 --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1 --split "$SPLIT" \
    --seed 0 --hard-budget --max-query-tokens $cap
done
for cap in 2511 5000; do
  run_sharded $OUT/greedy_hardcap$cap.jsonl --method greedy --split "$SPLIT" --hard-budget --max-query-tokens $cap
done
$PY -m experiments.summarize "$OUT/*.jsonl" --csv $OUT/summary.csv
