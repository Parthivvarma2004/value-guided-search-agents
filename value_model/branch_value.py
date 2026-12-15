"""Value model for choosing between sibling branches, fit on search trees.

V_theta is fit on greedy rollouts. Here each node of a search tree is labelled 1 if it or a
descendant finishes with the correct answer, the question/observation overlap feature is added,
and the model is scored by cross-validation over questions: in sibling groups with one correct
and one wrong child, how often does the top-scoring child turn out correct?

    python -m value_model.branch_value "results/refit/train_trees_7b.shard*.jsonl" \
        --model-out data/value_model_7b_branch.joblib
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from agent.rollout_runner import compute_exact_match
from value_model.features import BRANCH_FEATURE_NAMES, FEATURE_NAMES, extract_branch_features

MIN_GROUPS = 50
HIT_BAR = 0.50
CHANCE_MARGIN = 0.10


class Example:
    __slots__ = ("question_id", "group_id", "features", "label")

    def __init__(self, question_id: str, group_id: str, features: np.ndarray, label: int):
        self.question_id = question_id
        self.group_id = group_id
        self.features = features
        self.label = label


def _question_id(record: dict) -> str:
    for key in ("task_id", "query_id", "id"):
        if record.get(key):
            return str(record[key])
    metadata = record.get("metadata") or {}
    if metadata.get("query_id"):
        return str(metadata["query_id"])
    return str(record.get("question", ""))


def _prefix_steps(node_id: int, by_id: Dict[int, dict]) -> List[dict]:
    steps: List[dict] = []
    current: Optional[int] = node_id
    while current in by_id:
        steps.append(by_id[current]["step"])
        current = by_id[current].get("parent_id")
    steps.reverse()
    return steps


def _branch_labels(nodes: Sequence[dict], ground_truth: str) -> Dict[int, int]:
    """1 if this node or a descendant finishes with the correct answer, else 0.

    Nodes that never reach a finish have no outcome and are omitted.
    """
    children: Dict[int, List[int]] = defaultdict(list)
    by_id = {int(node["node_id"]): node for node in nodes}
    finished: Dict[int, int] = {}
    for node in nodes:
        node_id = int(node["node_id"])
        parent_id = node.get("parent_id")
        if parent_id is not None:
            children[int(parent_id)].append(node_id)
        if node.get("final_answer") is not None:
            finished[node_id] = compute_exact_match(node.get("final_answer"), ground_truth)

    labels: Dict[int, int] = {}

    def resolve(node_id: int) -> Optional[int]:
        if node_id in labels:
            return labels[node_id]
        own = finished.get(node_id)
        child_labels = [resolve(child) for child in children.get(node_id, [])]
        known = [label for label in child_labels if label is not None]
        if own is None and not known:
            return None
        label = int(own == 1 or any(item == 1 for item in known))
        labels[node_id] = label
        return label

    for node_id in by_id:
        resolve(node_id)
    return labels


def examples_from_record(record: dict, max_steps: int) -> List[Example]:
    question = str(record.get("question", ""))
    question_id = _question_id(record)
    value_log = record.get("value_log") or []
    if value_log:
        by_id = {int(node["node_id"]): node for node in value_log}
        labels = _branch_labels(value_log, record.get("ground_truth"))
        examples = []
        for node_id, label in labels.items():
            steps = _prefix_steps(node_id, by_id)
            if not steps:
                continue
            parent_id = by_id[node_id].get("parent_id")
            examples.append(Example(
                question_id,
                f"{question_id}:{parent_id}",
                extract_branch_features(steps, question, max_steps=max_steps),
                int(label),
            ))
        return examples

    steps = record.get("steps") or (record.get("trajectory") or {}).get("steps") or []
    if not steps:
        return []
    label = int(bool(record.get("is_correct", False)))
    return [
        Example(question_id, f"{question_id}:greedy:{t}", extract_branch_features(steps[:t], question, max_steps=max_steps), label)
        for t in range(1, len(steps) + 1)
    ]


def load_examples(paths: Sequence[str], max_steps: int) -> List[Example]:
    files: List[str] = []
    for pattern in paths:
        matched = sorted(glob.glob(pattern))
        files.extend(matched or [pattern])
    missing = [path for path in files if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(f"Rollout file not found: {missing[0]}")
    examples: List[Example] = []
    for path in files:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    examples.extend(examples_from_record(json.loads(line), max_steps))
    if not examples:
        raise ValueError("No labeled prefixes found. Search files need a value_log; greedy files need steps.")
    return examples


def _fold_ids(question_ids: Iterable[str], folds: int, seed: int) -> List[set]:
    """Split questions into disjoint folds; every question is held out exactly once."""
    ids = sorted(set(question_ids))
    folds = max(2, min(folds, len(ids)))
    order = np.random.default_rng(seed).permutation(len(ids))
    return [{ids[i] for i in order[fold::folds]} for fold in range(folds)]


def _fit(examples: Sequence[Example], columns: slice) -> Pipeline:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=0)),
    ])
    features = np.vstack([example.features[columns] for example in examples])
    labels = np.array([example.label for example in examples])
    pipeline.fit(features, labels)
    return pipeline


def _group_rows(examples: Sequence[Example], pipeline: Pipeline, columns: slice) -> List[Tuple[np.ndarray, np.ndarray]]:
    grouped: Dict[str, List[Example]] = defaultdict(list)
    for example in examples:
        grouped[example.group_id].append(example)
    rows = []
    for group in grouped.values():
        if len(group) < 2:
            continue
        labels = np.array([example.label for example in group])
        if labels.min() == labels.max():
            continue
        features = np.vstack([example.features[columns] for example in group])
        scores = pipeline.predict_proba(features)[:, 1]
        rows.append((scores, labels))
    return rows


def sibling_hit_rate(rows: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[float, float]:
    """Fraction of sibling groups whose highest score is a correct branch, and the chance rate."""
    if not rows:
        return float("nan"), float("nan")
    hits = [int(labels[int(np.argmax(scores))] == 1) for scores, labels in rows]
    chance = [float(labels.mean()) for _, labels in rows]
    return float(np.mean(hits)), float(np.mean(chance))


def _bootstrap_hit(rows: Sequence[Tuple[np.ndarray, np.ndarray]], seed: int = 0, draws: int = 2000) -> Tuple[float, float]:
    if not rows:
        return float("nan"), float("nan")
    hits = np.array([int(labels[int(np.argmax(scores))] == 1) for scores, labels in rows])
    rng = np.random.default_rng(seed)
    means = hits[rng.integers(0, len(hits), (draws, len(hits)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def verdict(n_groups: int, hit: float, chance: float, old_hit: Optional[float] = None) -> Tuple[bool, str]:
    """The criteria fixed before running: enough groups, 10 points over chance, better than V_theta."""
    if n_groups < MIN_GROUPS:
        return False, f"only {n_groups} sibling groups with a correct and a wrong child (need {MIN_GROUPS})"
    if not (hit >= HIT_BAR and hit >= chance + CHANCE_MARGIN):
        return False, f"picks the correct child in {hit:.2f} of groups, chance is {chance:.2f}"
    if old_hit is not None and not hit > old_hit:
        return False, f"picks the correct child in {hit:.2f} of groups, V_theta already gets {old_hit:.2f}"
    return True, f"picks the correct child in {hit:.2f} of groups (chance {chance:.2f}" + (
        f", V_theta {old_hit:.2f})" if old_hit is not None else ")")


def _old_model_rows(examples: Sequence[Example], old_model_path: Optional[str]) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
    """Score the held-out sibling groups with an existing 16-feature value model, unchanged."""
    if not old_model_path or not Path(old_model_path).exists():
        return None
    loaded = joblib.load(old_model_path)
    pipeline = loaded["pipeline"] if isinstance(loaded, dict) and "pipeline" in loaded else loaded
    return _group_rows(examples, pipeline, slice(0, len(FEATURE_NAMES)))


def train_branch_value(
    paths: Sequence[str],
    model_out: str,
    max_steps: int = 8,
    folds: int = 5,
    seed: int = 0,
    old_model: Optional[str] = None,
) -> dict:
    examples = load_examples(paths, max_steps)
    if len(set(example.label for example in examples)) < 2:
        raise ValueError("Training prefixes contain only one label, so the model cannot be fit.")

    old_columns = slice(0, len(FEATURE_NAMES))
    rows: List[Tuple[np.ndarray, np.ndarray]] = []
    baseline_rows: List[Tuple[np.ndarray, np.ndarray]] = []
    fold_sets = _fold_ids((example.question_id for example in examples), folds, seed)
    for held_ids in fold_sets:
        train = [example for example in examples if example.question_id not in held_ids]
        held = [example for example in examples if example.question_id in held_ids]
        if len(set(example.label for example in train)) < 2:
            continue
        rows += _group_rows(held, _fit(train, slice(None)), slice(None))
        baseline_rows += _group_rows(held, _fit(train, old_columns), old_columns)

    pipeline = _fit(examples, slice(None))
    pipeline.feature_names_ = list(BRANCH_FEATURE_NAMES)
    hit, chance = sibling_hit_rate(rows)
    baseline_hit, _ = sibling_hit_rate(baseline_rows)
    old_rows = _old_model_rows(examples, old_model)
    old_hit = sibling_hit_rate(old_rows)[0] if old_rows else None
    low, high = _bootstrap_hit(rows, seed)
    passed, reason = verdict(len(rows), hit, chance, old_hit)

    out_path = Path(model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)
    return {
        "n_prefixes": len(examples),
        "n_questions": len({example.question_id for example in examples}),
        "folds": len(fold_sets),
        "positive_rate": float(np.mean([example.label for example in examples])),
        "n_groups": len(rows),
        "hit": hit,
        "hit_low": low,
        "hit_high": high,
        "chance": chance,
        "baseline_hit": baseline_hit,
        "old_hit": old_hit,
        "passed": passed,
        "reason": reason,
        "model_out": str(out_path),
        "pipeline": pipeline,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a value model that ranks sibling search branches.")
    parser.add_argument("inputs", nargs="+", help="Search JSONL files or globs. Greedy rollouts are accepted but cannot pass the check.")
    parser.add_argument("--model-out", default="data/value_model_branch.joblib")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--folds", type=int, default=5,
                        help="Cross-validation folds over questions; each question is scored by a model not fit on it.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--old-model", default="data/value_model.joblib",
                        help="Existing value model to compare against on the same held-out branches.")
    parser.add_argument("--strict", action="store_true", help="Exit with status 1 when the check fails.")
    args = parser.parse_args()

    result = train_branch_value(
        args.inputs, args.model_out, args.max_steps, args.folds, args.seed, args.old_model,
    )
    print(f"Prefixes: {result['n_prefixes']} from {result['n_questions']} questions, "
          f"{result['folds']}-fold cross-validation, positive rate {result['positive_rate']:.3f}")
    print(f"Sibling groups scored out of fold: {result['n_groups']}")
    print(f"Chance: {result['chance']:.3f}")
    if result["old_hit"] is not None:
        print(f"Old value model ({args.old_model}): {result['old_hit']:.3f}")
    print(f"Old 16 features refit on these trees: {result['baseline_hit']:.3f}")
    print(f"With question overlap: {result['hit']:.3f} [{result['hit_low']:.3f}, {result['hit_high']:.3f}]")
    coefficients = result["pipeline"].named_steps["classifier"].coef_[0]
    ranking = sorted(zip(BRANCH_FEATURE_NAMES, coefficients), key=lambda item: abs(item[1]), reverse=True)
    print("Largest weights:")
    for name, weight in ranking[:5]:
        print(f"  {name:28s} {weight:+.3f}")
    print(("PASS: " if result["passed"] else "FAIL: ") + result["reason"])
    print(f"Saved {result['model_out']}")
    if args.strict and not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
