"""score_prefix: V_theta for a trajectory prefix, used by the search code."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

import joblib

from value_model.features import QUESTION_OBS_FEATURE, extract_branch_features, extract_prefix_features

_CACHED_MODEL: Any = None
_CACHED_MODEL_PATH: Optional[str] = None


def score_prefix(
    trajectory: Any,
    max_steps: int = 8,
    model_path: str = "data/value_model.joblib",
    question: str = "",
) -> float:
    """P(success | tau_{1:t}) from the saved model.

    `trajectory` can be a Trajectory, a dict with "steps", or a list of steps. Returns 0.5 for an
    empty prefix or a missing model file. Models trained by value_model/branch_value.py have the
    extra question/observation overlap feature, which needs `question`.
    """
    global _CACHED_MODEL, _CACHED_MODEL_PATH

    if hasattr(trajectory, "steps"):
        steps = trajectory.steps
    elif isinstance(trajectory, dict) and "steps" in trajectory:
        steps = trajectory["steps"]
    elif isinstance(trajectory, list):
        steps = trajectory
    else:
        steps = []
    if not steps:
        return 0.5

    p = Path(model_path)
    if not p.exists():
        return 0.5

    resolved_path = str(p.resolve())
    if _CACHED_MODEL is None or _CACHED_MODEL_PATH != resolved_path:
        try:
            loaded = joblib.load(resolved_path)
            _CACHED_MODEL = loaded["pipeline"] if isinstance(loaded, dict) and "pipeline" in loaded else loaded
            _CACHED_MODEL_PATH = resolved_path
        except Exception:
            return 0.5

    try:
        names = list(getattr(_CACHED_MODEL, "feature_names_", []) or [])
        if QUESTION_OBS_FEATURE in names:
            feat = extract_branch_features(steps, question=question, max_steps=max_steps)
        else:
            feat = extract_prefix_features(steps, max_steps=max_steps)
        return float(_CACHED_MODEL.predict_proba([feat])[0, 1])
    except Exception:
        return 0.5


@runtime_checkable
class ValueEstimator(Protocol):
    def score_prefix(self, trajectory: Any) -> float: ...
