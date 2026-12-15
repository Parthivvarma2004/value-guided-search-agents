#!/usr/bin/env bash
# Refit the value model on search trees, for each policy.
#   1. beam trees on train[:500] (width 2, keep going after the first answer until the cap)
#   2. fit and cross-validate (value_model/branch_value.py)
#   3. only if the pre-set check passes: one beam seed on validation[:300] with the new model,
#      V_theta and random scores. Neither model passed, so step 3 was never run.
set -uo pipefail
cd "$(dirname "$0")/.."
source experiments/_shards.sh
OUT=results/refit
beam=(--method beam --beam-width 2 --K 3 --sampling diverse --gate either --gate-value 0.33
      --gate-entropy 0.08 --delta-prune 0.1 --delta-abort 0.1 --seed 0
      --max-query-tokens 20000 --hard-budget --expand-until-budget)

for tag in 7b 32b; do
  model=qwen2.5:$tag
  run_sharded $OUT/train_trees_$tag.jsonl "${beam[@]}" --model $model --scorer vtheta --split "train[:500]"
  if ! $PY -m value_model.branch_value "$OUT/train_trees_$tag*.jsonl" \
       --model-out data/value_model_${tag}_branch.joblib --strict; then
    echo "$model: check failed, no test run"
    continue
  fi
  run_sharded $OUT/test_new_$tag.jsonl "${beam[@]}" --model $model --scorer vtheta \
    --value-model data/value_model_${tag}_branch.joblib --split "validation[:300]"
  run_sharded $OUT/test_old_$tag.jsonl "${beam[@]}" --model $model --scorer vtheta --split "validation[:300]"
  run_sharded $OUT/test_random_$tag.jsonl "${beam[@]}" --model $model --scorer random --split "validation[:300]"
done
