#!/usr/bin/env bash
# Greedy under the same 20k hard cap as search, both models.
set -euo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh

for tag in 7b 32b; do
  run_sharded results/greedy20k/qwen$tag.jsonl --method greedy --model qwen2.5:$tag --split "validation[:300]" \
    --max-query-tokens 20000 --hard-budget
done
