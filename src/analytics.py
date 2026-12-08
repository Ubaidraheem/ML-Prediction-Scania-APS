"""Pure retrospective decision calculations used by the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd


MODEL_NAMES = {
    "gradient_boosted_trees": "Boosted trees",
    "keras_mlp": "Keras ANN",
    "logistic_regression": "Logistic regression",
}
COLORS = {
    "gradient_boosted_trees": "#39E1BD",
    "keras_mlp": "#F6B66B",
    "logistic_regression": "#8EA8FF",
}


def budget_curve(labels: np.ndarray, scores: np.ndarray,
                 false_positive_cost: int = 10, false_negative_cost: int = 500) -> pd.DataFrame:
    """Exact outcome at every capacity, including inspect none and inspect all."""
    if len(labels) != len(scores) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Scores and binary labels must have the same length")
    if false_positive_cost < 0 or false_negative_cost < 0:
        raise ValueError("Costs must be nonnegative")
    order = np.argsort(-scores, kind="stable")
    picked = labels[order].astype(np.int64)
    budget = np.arange(len(labels) + 1)
    tp = np.r_[0, np.cumsum(picked)]
    fp = budget - tp
    fn = int(labels.sum()) - tp
    tn = len(labels) - int(labels.sum()) - fp
    return pd.DataFrame({"budget": budget, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "cost": false_positive_cost * fp + false_negative_cost * fn})


def policy_flags(scores: np.ndarray, threshold: float | None = None,
                 budget: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return flags and 1-based stable ranks for one policy."""
    if (threshold is None) == (budget is None):
        raise ValueError("Choose exactly one of threshold or budget")
    order = np.argsort(-scores, kind="stable")
    rank = np.empty(len(scores), dtype=np.int64)
    rank[order] = np.arange(1, len(scores) + 1)
    if budget is not None:
        if not 0 <= budget <= len(scores):
            raise ValueError("Budget is outside the batch")
        return rank <= budget, rank
    return scores >= threshold, rank


def outcome_names(labels: np.ndarray, flagged: np.ndarray) -> np.ndarray:
    return np.select(
        [flagged & (labels == 1), flagged & (labels == 0),
         ~flagged & (labels == 1), ~flagged & (labels == 0)],
        ["Fault caught", "Unnecessary check", "Missed fault", "Correctly unflagged"],
        default="Unknown",
    )
