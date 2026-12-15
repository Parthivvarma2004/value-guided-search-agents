# Value-guided trajectory search for multi-step tool agents

CS 680 project, by Ramprakash Raja and Parthiv Varma.

A ReAct agent answers HotpotQA questions with three tools (search, lookup, finish). We train a
small logistic-regression value model V_theta on features of partial trajectories and use it to
guide beam search, MCTS and policy-guided heuristic search (PHS) over the agent's tool calls,
counting every token the search spends. The question is whether Qwen2.5-7B/32B with search can
match GPT-4o run greedily, and at what cost.

Short version of the results (300 questions, `validation[:300]` of the HotpotQA distractor set):

| | EM (%) | tokens / question |
|---|---|---|
| GPT-4o greedy | 51.7 | 2,511 |
| Qwen2.5-32B greedy | 47.7 | 4,315 |
| Qwen2.5-32B beam search | 51.5 ± 0.7 | 7,932 |
| Qwen2.5-32B MCTS | 51.7 ± 0.9 | 9,637 |
| Qwen2.5-7B greedy | 34.0 | 4,048 |
| Qwen2.5-7B beam search | 37.0 ± 2.0 | 8,350 |

Search runs are 3 seeds (mean ± std). The 32B rows use the 298 questions every 32B run completed.
Search adds about 4 points on the 32B model; most of that comes from questions where greedy runs
out of steps without answering. With random scores in place of V_theta, beam search is 4.8 points
worse on 32B (6.4 on 7B) and no better than greedy, so V_theta is needed; but it mainly stops search from abandoning
good paths. It picks the correct sibling action at chance, and value models refit on search trees
did not beat chance by our pre-set margin. All numbers are in `results/report_numbers.txt`; the report has the details.

## Layout

```
agent/rollout_runner.py   greedy ReAct agent over the MCP server (V_theta training data, GPT-4o baseline)
agent/search/             common.py (tree, token ledger, policies, scorers), beam, mcts, phs, lats
envs/hotpot_mcp.py        HotpotQA tools as an MCP server
envs/hotpot_env.py        same tools in-process, with snapshot/restore for branching
value_model/              features.py, train_value.py (V_theta), branch_value.py (refit on search trees)
data/value_model.joblib   the trained V_theta used in every run
experiments/run_search.py one method on one split -> one JSONL line per question
experiments/*.sh          the runs behind the report (below)
experiments/report_figs.py every number in the report + Figure 1
results/                  per-question outputs of every reported run
figures/                  Figure 1
tests/                    pytest, no LLM needed (mock policy)
```

## Setup

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

The Qwen runs need Ollama with a 4,096-token context:

```
ollama pull qwen2.5:7b && ollama pull qwen2.5:32b
OLLAMA_CONTEXT_LENGTH=4096 ollama serve
```

## Reproducing

To recompute the report's numbers and the figure from the saved results (no GPU needed, about
a minute):

```
python -m experiments.report_figs
```

To rerun the experiments themselves, run the scripts from the repo root. Each script writes to the
matching folder under `results/`. We ran them on two RTX 4090s with one Ollama server per GPU and
four workers:

```
export SHARDS=4 OLLAMA_NUM_PARALLEL=2
export OLLAMA_BASE_URLS="http://127.0.0.1:11500/v1 http://127.0.0.1:11501/v1"
bash experiments/qwen7b.sh
```

| script | results/ | what |
|---|---|---|
| `tune.sh` | `tune/` | delta_prune x delta_abort grid on `validation[300:450]` |
| `qwen7b.sh`, `qwen32b.sh` | `qwen7b/`, `qwen32b/` | Table 1: greedy + beam/MCTS/PHS, 20k hard cap, 3 seeds |
| `greedy20k.sh` | `greedy20k/` | greedy under the same 20k cap as search |
| `softcap_7b.sh` | `softcap_7b/` | 7B search at greedy's 7,533-token cap, and LATS |
| `ablations_7b.sh` | `ablations_7b/` | Table 2: K, N and the hand-written score |
| `random_scores.sh` | `random_scores/` | random scores instead of V_theta, 3 seeds |
| `budget_7b.sh` | `budget_7b/` | Figure 1(c): accuracy under hard caps from 2,511 to 40k |
| `value_refit.sh` | `refit/` | search trees on `train[:500]` and the refit value model |
| `pilot.sh` | `pilot/` | 20-question check of the "propose a different action" note |

GPU inference is not deterministic, so a rerun will not give exactly the same answers
(two identical 7B beam runs agreed on 250 of 300 questions).

V_theta was trained on 500 greedy Qwen2.5-7B rollouts on `train[:500]`:

```
python -m agent.rollout_runner --split "train[:500]" --output data/train_rollouts.jsonl
python -m agent.rollout_runner --split "validation[:300]" --output data/val_rollouts.jsonl
python -m value_model.train_value
```

The GPT-4o baseline is the same runner with `--model gpt-4o --base-url https://api.openai.com/v1`
and `OPENAI_API_KEY` set; its per-question results are in `results/gpt4o_val300.csv`.

## Output format

Each line of a results file is one question: `is_correct`, `final_answer`, `C_q` (all prompt +
completion tokens, pruned branches included), `prompt_tokens`, `completion_tokens`, `stop_reason`,
`forced_finish`, the chosen `trajectory`, and `value_log` with every node of the search tree
(its step, V_theta score, parent, and whether it was pruned). Runs split over workers are stored
as `name.shard{i}of4.jsonl`; `report_figs.py` and `summarize.py` merge them.
