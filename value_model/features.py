"""Features phi(tau_{1:t}) of a trajectory prefix. Steps can be dicts or StepRecords."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set

import numpy as np

# order matters: it is the column order of the saved model
FEATURE_NAMES: List[str] = [
    # current step
    "action_logprob",
    "token_entropy",
    "logit_margin",
    # whole prefix
    "mean_token_entropy",
    "min_action_logprob",
    "cumulative_action_logprob",
    # tool errors
    "current_is_error",
    "total_errors",
    "error_fraction",
    # loops
    "repeat_action_count",
    "max_obs_jaccard_overlap",
    # current action
    "is_search",
    "is_lookup",
    "is_finish",
    # progress
    "normalized_depth",
    "normalized_total_tokens",
]

# Extra feature for the branch value model (branch_value.py): fraction of the question's content
# words that appear in the latest observation. The 16 above are mostly identical for siblings.
QUESTION_OBS_FEATURE = "question_obs_overlap"
BRANCH_FEATURE_NAMES: List[str] = FEATURE_NAMES + [QUESTION_OBS_FEATURE]
_QUESTION_STOPWORDS = frozenset({
    "a", "an", "the", "of", "and", "or", "to", "in", "on", "for", "with", "from", "by",
    "was", "were", "is", "are", "be", "as", "at", "that", "this", "it", "its",
    "what", "which", "who", "whom", "whose", "when", "where", "how", "did", "does", "do",
})

CONTEXT_TOKENS = 4096.0


def _get(step: Any, name: str, default: Any = None) -> Any:
    if isinstance(step, dict):
        return step.get(name, default)
    return getattr(step, name, default)


def _info(step: Any) -> Dict[str, Any]:
    info = _get(step, "info", {})
    return info if isinstance(info, dict) else {}


def _action_key(step: Any):
    action = str(_get(step, "action", "")).strip().lower()
    try:
        args = json.dumps(_get(step, "action_input", None), sort_keys=True)
    except Exception:
        args = str(_get(step, "action_input", None))
    return action, args


def _words(text: Optional[str]) -> Set[str]:
    if not text:
        return set()
    return set(re.findall(r"\w+", str(text).lower()))


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def extract_prefix_features(steps: List[Any], max_steps: int = 8) -> np.ndarray:
    """The 16 features of FEATURE_NAMES for a non-empty prefix."""
    if not steps:
        raise ValueError("empty prefix")

    current = steps[-1]
    cur = _info(current)

    entropies = [float(_info(s).get("token_entropy", 0.0) or 0.0) for s in steps]
    logprobs = [float(_info(s).get("action_logprob", 0.0) or 0.0) for s in steps]
    errors = [1.0 if bool(_info(s).get("is_error", False)) else 0.0 for s in steps]
    summed_tokens = sum(float(_info(s).get("prompt_tokens", 0) or 0) + float(_info(s).get("completion_tokens", 0) or 0)
                        for s in steps)

    action, _ = key = _action_key(current)
    repeats = float(sum(_action_key(s) == key for s in steps[:-1]))
    cur_words = _words(_get(current, "observation", ""))
    prior = [_words(_get(s, "observation", "")) for s in steps[:-1]]
    max_overlap = float(max(_jaccard(cur_words, w) for w in prior)) if prior else 0.0

    # total_tokens is the running total; older records only have per-step counts
    total_tokens = float(cur.get("total_tokens", 0.0) or 0.0)
    if total_tokens <= 0.0:
        total_tokens = summed_tokens

    return np.array([
        float(cur.get("action_logprob", 0.0) or 0.0),
        float(cur.get("token_entropy", 0.0) or 0.0),
        float(cur.get("logit_margin", 0.0) or 0.0),
        float(sum(entropies) / len(entropies)),
        float(min(logprobs)),
        float(sum(logprobs)),
        1.0 if bool(cur.get("is_error", False)) else 0.0,
        float(sum(errors)),
        float(sum(errors) / len(steps)),
        repeats,
        max_overlap,
        1.0 if action == "search" else 0.0,
        1.0 if action == "lookup" else 0.0,
        1.0 if action == "finish" else 0.0,
        float(len(steps) / max_steps),
        float(total_tokens / CONTEXT_TOKENS),
    ], dtype=np.float64)


def question_obs_overlap(question: str, observation: str) -> float:
    question_words = _words(question) - _QUESTION_STOPWORDS
    if not question_words:
        return 0.0
    return float(len(question_words & _words(observation)) / len(question_words))


def extract_branch_features(steps: List[Any], question: str = "", max_steps: int = 8) -> np.ndarray:
    """The 16 prefix features plus question_obs_overlap of the latest step."""
    base = extract_prefix_features(steps, max_steps=max_steps)
    overlap = question_obs_overlap(question, str(_get(steps[-1], "observation", "") or ""))
    return np.concatenate([base, np.array([overlap], dtype=np.float64)])
