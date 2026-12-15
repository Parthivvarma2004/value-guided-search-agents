# Sourced by the run scripts.
# run_sharded OUT.jsonl ARGS... runs experiments.run_search over $SHARDS parallel workers, one output
# file per shard (OUT.shard0of4.jsonl, ...). OLLAMA_BASE_URLS="url0 url1" sends shard i to url[i mod n],
# e.g. one Ollama server per GPU.
PY=${PY:-python}
SHARDS=${SHARDS:-1}
read -r -a _BASE_URLS <<< "${OLLAMA_BASE_URLS:-}"

run_sharded() {
  local out=$1
  shift
  if [[ "$SHARDS" -le 1 ]]; then
    $PY -m experiments.run_search "$@" --output "$out"
    return
  fi
  local pids=() i
  for ((i = 0; i < SHARDS; i++)); do
    local url=()
    if [[ ${#_BASE_URLS[@]} -gt 0 ]]; then
      url=(--base-url "${_BASE_URLS[i % ${#_BASE_URLS[@]}]}")
    fi
    $PY -m experiments.run_search "$@" ${url[@]+"${url[@]}"} --shard "$i/$SHARDS" \
      --output "${out%.jsonl}.shard${i}of${SHARDS}.jsonl" &
    pids+=($!)
  done
  local pid status=0
  for pid in "${pids[@]}"; do
    wait "$pid" || status=1
  done
  return $status
}
