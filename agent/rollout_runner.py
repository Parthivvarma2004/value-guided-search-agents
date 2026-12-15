"""Greedy ReAct rollouts on HotpotQA through the MCP server.

Used for the value-model training data (train[:500], Qwen2.5-7B) and the GPT-4o baseline
(validation[:300]). One Trajectory per line in the output JSONL; reruns skip finished ids.

    python -m agent.rollout_runner --split "train[:500]" --output data/train_rollouts.jsonl
    python -m agent.rollout_runner --split "validation[:300]" --model gpt-4o \
        --base-url https://api.openai.com/v1 --output data/gpt4o_val300.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import string
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import datasets
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI
from tqdm import tqdm

from shared.schema import StepRecord, Trajectory

SYSTEM_PROMPT = (
    "You are an intelligent multi-hop question answering agent.\n"
    "You have access to the following tools:\n"
    "- search(entity: str): Search for an article by entity/title.\n"
    "- lookup(keyword: str): Scan the current article for the next sentence containing keyword.\n"
    "- finish(answer: str): Submit the final answer.\n\n"
    "Solve the question step-by-step. Gather facts using search and lookup.\n"
    "When calling finish(answer), provide ONLY the exact, concise answer phrase (e.g. 'yes', 'no', an entity name, or a number) without conversational filler or full sentences."
)

REMINDER = (
    "You responded with text instead of calling a tool. "
    "If you have determined the final answer, please call finish(answer=...). "
    "Otherwise, call search(entity=...) or lookup(keyword=...) to gather facts."
)

# argument name each tool expects; models sometimes use another key
ARG_NAMES = {"search": "entity", "lookup": "keyword", "finish": "answer"}


def normalize_answer(s: Optional[str]) -> str:
    """HotpotQA normalisation: lowercase, drop punctuation and articles, collapse whitespace."""
    if s is None:
        return ""
    text = str(s).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split()).strip()


def compute_exact_match(prediction: Optional[str], ground_truth: Optional[str]) -> int:
    return 1 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0


def extract_logprob_metrics(choice: Any) -> Tuple[float, float, float]:
    """(action_logprob, logit_margin, token_entropy) for one completion.

    action_logprob is summed over tokens. logit_margin is the mean top-1 minus top-2 logprob and
    token_entropy the mean entropy over the returned top logprobs (top_logprobs=2, so it is an
    approximation). All three are 0 when the server returns no logprobs.
    """
    if not choice or not getattr(choice, "logprobs", None) or not choice.logprobs.content:
        return 0.0, 0.0, 0.0
    tokens = [t for t in choice.logprobs.content if getattr(t, "logprob", None) is not None]
    if not tokens:
        return 0.0, 0.0, 0.0

    action_logprob = float(sum(t.logprob for t in tokens))
    margins: List[float] = []
    entropies: List[float] = []
    for t in tokens:
        top = getattr(t, "top_logprobs", None) or []
        if len(top) >= 2 and top[0].logprob is not None and top[1].logprob is not None:
            margins.append(float(top[0].logprob - top[1].logprob))
        terms = []
        for item in top:
            lp = getattr(item, "logprob", None)
            p = math.exp(lp) if lp is not None else 0.0
            if p > 0.0:
                terms.append(p * math.log(p))
        if terms:
            entropies.append(max(0.0, -sum(terms)))

    logit_margin = float(sum(margins) / len(margins)) if margins else 0.0
    token_entropy = float(sum(entropies) / len(entropies)) if entropies else 0.0
    return action_logprob, logit_margin, token_entropy


def extract_result_text(call_result: Any) -> str:
    if hasattr(call_result, "content"):
        texts = [item.text for item in call_result.content if hasattr(item, "text")]
        if texts:
            return "\n".join(texts)
    return str(call_result)


class RolloutRunner:
    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        max_steps: int = 8,
    ):
        self.model = model
        self.max_steps = max_steps
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def run_episode(self, session: ClientSession, row: Dict[str, Any], llm_tools: List[Dict[str, Any]]) -> Trajectory:
        task_id = str(row.get("id", ""))
        question = row.get("question", "")
        ground_truth = row.get("answer", "")

        ctx = row.get("context", {})
        context = dict(zip(ctx.get("title", []), ctx.get("sentences", [])))
        await session.call_tool("load_episode", arguments={"context_json": json.dumps(context)})

        trajectory = Trajectory(
            task_id=task_id,
            question=question,
            ground_truth=ground_truth,
            metadata={"model": self.model, "query_id": task_id, "mode": "greedy"},
        )
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}"},
        ]
        total_tokens = 0
        final_answer: Optional[str] = None
        is_correct = False

        for step_idx in range(1, self.max_steps + 1):
            request = dict(model=self.model, messages=messages, tools=llm_tools, temperature=0.0)
            try:
                response = await self.client.chat.completions.create(**request, logprobs=True, top_logprobs=2)
            except Exception:
                # some endpoints reject logprobs with tools
                response = await self.client.chat.completions.create(**request)

            choice = response.choices[0]
            message = choice.message
            usage = getattr(response, "usage", None)
            prompt_tokens = usage.prompt_tokens if usage else 0
            completion_tokens = usage.completion_tokens if usage else 0
            total_tokens += prompt_tokens + completion_tokens
            action_logprob, logit_margin, token_entropy = extract_logprob_metrics(choice)
            thought = message.content or ""

            def info(is_error: bool) -> Dict[str, Any]:
                return {
                    "action_logprob": action_logprob,
                    "logit_margin": logit_margin,
                    "token_entropy": token_entropy,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "is_error": is_error,
                }

            tool_calls = getattr(message, "tool_calls", None)
            if not tool_calls:
                trajectory.add_step(StepRecord(
                    step_idx=step_idx, thought=thought, action="reminder", action_input="",
                    observation=REMINDER, done=step_idx >= self.max_steps, info=info(False),
                ))
                messages.append({"role": "assistant", "content": thought})
                messages.append({"role": "user", "content": REMINDER})
                continue

            call = tool_calls[0]
            tool_name = call.function.name
            raw_args = call.function.arguments
            try:
                arguments = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except Exception:
                arguments = {"raw_input": raw_args}
            key = ARG_NAMES.get(tool_name)
            if key and key not in arguments:
                default = question if tool_name == "search" else ""
                arguments = {key: str(next(iter(arguments.values())) if arguments else default)}

            observation = extract_result_text(await session.call_tool(tool_name, arguments=arguments))
            is_error = observation.strip().startswith(("Error:", "Could not find"))

            if tool_name == "finish":
                final_answer = str(arguments.get("answer", "")).strip()
                is_correct = compute_exact_match(final_answer, ground_truth) == 1
                trajectory.add_step(StepRecord(
                    step_idx=step_idx, thought=thought, action="finish", action_input=arguments,
                    observation=observation, reward=1.0 if is_correct else 0.0, done=True, info=info(is_error),
                ))
                break

            trajectory.add_step(StepRecord(
                step_idx=step_idx, thought=thought, action=tool_name, action_input=arguments,
                observation=observation, info=info(is_error),
            ))
            messages.append({
                "role": "assistant",
                "content": thought,
                "tool_calls": [{
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }],
            })
            messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})

        trajectory.final_answer = final_answer
        trajectory.is_correct = is_correct
        trajectory.metadata["total_tokens"] = total_tokens
        trajectory.metadata["em_score"] = int(is_correct)
        return trajectory

    async def close(self) -> None:
        await self.client.close()


def done_ids(path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not path.exists():
        return ids
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = data.get("task_id") or data.get("query_id") or data.get("metadata", {}).get("query_id")
            if qid:
                ids.add(str(qid))
    return ids


async def main():
    parser = argparse.ArgumentParser(description="Greedy ReAct rollouts on HotpotQA (Ollama or OpenAI) via MCP.")
    parser.add_argument("--split", default="train[:500]")
    parser.add_argument("--output", default="data/train_rollouts.jsonl")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "ollama"))
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = done_ids(output_path)
    if existing:
        print(f"{len(existing)} questions already in {output_path}, skipping them")

    dataset = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor", split=args.split)
    server = Path(__file__).resolve().parent.parent / "envs" / "hotpot_mcp.py"
    params = StdioServerParameters(command=sys.executable, args=["-u", str(server)], env=os.environ.copy())
    runner = RolloutRunner(model=args.model, base_url=args.base_url, api_key=args.api_key, max_steps=args.max_steps)

    n = n_correct = tokens = 0
    try:
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                llm_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description or "",
                            "parameters": t.input_schema or {"type": "object", "properties": {}},
                        },
                    }
                    for t in (await session.list_tools()).tools
                    if t.name in ARG_NAMES
                ]

                pbar = tqdm(dataset, desc="rollouts")
                for row in pbar:
                    row_id = str(row.get("id", ""))
                    if row_id in existing:
                        continue
                    traj = await runner.run_episode(session, row, llm_tools)
                    with open(output_path, "a", encoding="utf-8") as f:
                        f.write(traj.to_json() + "\n")
                    existing.add(row_id)
                    n += 1
                    n_correct += int(bool(traj.is_correct))
                    tokens += traj.metadata.get("total_tokens", 0)
                    pbar.set_postfix(EM=f"{100 * n_correct / n:.1f}%", tok=f"{tokens / n:.0f}")
    finally:
        await runner.close()

    print(f"wrote {n} trajectories to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
