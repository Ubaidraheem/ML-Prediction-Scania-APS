"""Decision-curve and queue-policy checks for the interactive modules."""

from __future__ import annotations

import unittest

import numpy as np

from src.analytics import budget_curve, outcome_names, policy_flags
from src.scoring import budget_metrics


class DecisionAnalyticsChecks(unittest.TestCase):
    def test_budget_curve_matches_single_budget_metrics(self) -> None:
        labels = np.array([1, 0, 1, 0, 0])
        scores = np.array([.8, .7, .6, .6, .1])
        curve = budget_curve(labels, scores)
        for k in range(len(labels) + 1):
            point = curve.iloc[k]
            metrics = budget_metrics(labels, scores, k)
            for key in ("tp", "fp", "fn", "tn", "cost"):
                self.assertEqual(int(point[key]), metrics[key])

    def test_custom_penalty_is_explicit_calculation(self) -> None:
        labels = np.array([1, 0, 1])
        scores = np.array([.9, .8, .1])
        point = budget_curve(labels, scores, false_positive_cost=20,
                             false_negative_cost=300).iloc[2]
        self.assertEqual((int(point.tp), int(point.fp), int(point.fn), int(point.cost)),
                         (1, 1, 1, 320))

    def test_stable_rank_and_outcomes(self) -> None:
        labels = np.array([1, 0, 1])
        flags, ranks = policy_flags(np.array([.9, .9, .1]), budget=1)
        self.assertEqual(ranks.tolist(), [1, 2, 3])
        self.assertEqual(outcome_names(labels, flags).tolist(),
                         ["Fault caught", "Correctly unflagged", "Missed fault"])


if __name__ == "__main__":
    unittest.main()
