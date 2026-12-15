"""Train V_theta: standardised logistic regression on prefix features, label = episode solved.

    python -m value_model.train_value --train-file data/train_rollouts.jsonl \
        --val-file data/val_rollouts.jsonl --model-out data/value_model.joblib

Every prefix tau_{1:t} of a rollout gets the rollout's final label. Prints Brier score, ECE and
AUC overall and by step on the validation file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from value_model.features import FEATURE_NAMES, extract_prefix_features


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error over equal-width bins (first bin includes 0)."""
    n = len(probs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (probs >= lo) & (probs <= hi) if i == 0 else (probs > lo) & (probs <= hi)
        if in_bin.any():
            ece += in_bin.sum() / n * abs(float(np.mean(probs[in_bin])) - float(np.mean(labels[in_bin])))
    return float(ece)


def load_prefixes(file_path: str, max_steps: int = 8) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(X, y, depth) with one row per prefix of every rollout in the JSONL file."""
    X: List[np.ndarray] = []
    y: List[int] = []
    depths: List[int] = []
    with open(file_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            traj = json.loads(line)
            steps = traj.get("steps", [])
            label = int(bool(traj.get("is_correct", False)))
            for t in range(1, len(steps) + 1):
                X.append(extract_prefix_features(steps[:t], max_steps=max_steps))
                y.append(label)
                depths.append(t)
    if not X:
        raise ValueError(f"no prefixes in {file_path}")
    return np.array(X, dtype=np.float64), np.array(y, dtype=np.int64), np.array(depths, dtype=np.int64)


def train_and_evaluate(args: argparse.Namespace) -> Pipeline:
    X_train, y_train, _ = load_prefixes(args.train_file, max_steps=args.max_steps)
    X_val, y_val, val_depths = load_prefixes(args.val_file, max_steps=args.max_steps)
    print(f"train: {len(y_train)} prefixes ({y_train.sum()} from solved rollouts)")
    print(f"val:   {len(y_val)} prefixes ({y_val.sum()} from solved rollouts)")

    # The MLP option was never used for the reported results.
    if args.mlp:
        classifier = MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, early_stopping=True, random_state=42)
    else:
        classifier = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    pipeline = Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
    pipeline.fit(X_train, y_train)

    probs = pipeline.predict_proba(X_val)[:, 1]
    print(f"\nBrier {brier_score_loss(y_val, probs):.4f}  ECE {compute_ece(probs, y_val):.4f}  "
          f"AUC {roc_auc_score(y_val, probs):.4f}")
    for label, mask in (("step 1", val_depths == 1), ("step 2", val_depths == 2),
                        ("step 3", val_depths == 3), ("step 4+", val_depths >= 4)):
        if len(np.unique(y_val[mask])) > 1:
            print(f"  {label:8s} AUC {roc_auc_score(y_val[mask], probs[mask]):.4f}  (n={mask.sum()})")
        else:
            print(f"  {label:8s} AUC n/a  (n={mask.sum()})")

    if hasattr(classifier, "coef_"):
        print("\nlargest standardised weights:")
        for name, w in sorted(zip(FEATURE_NAMES, classifier.coef_[0]), key=lambda x: -abs(x[1]))[:5]:
            print(f"  {name:28s} {w:+.4f}")

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pipeline.feature_names_ = FEATURE_NAMES
    pipeline.max_steps_ = args.max_steps
    joblib.dump(pipeline, out)
    print(f"\nsaved {out}")
    return pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-file", default="data/train_rollouts.jsonl")
    parser.add_argument("--val-file", default="data/val_rollouts.jsonl")
    parser.add_argument("--model-out", default="data/value_model.joblib")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mlp", action="store_true", help="MLP with one hidden layer of 32 instead of logistic regression")
    train_and_evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
