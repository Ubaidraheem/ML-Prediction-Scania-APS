"""Automated cost and CSV-scoring checks for the frozen demo."""

from __future__ import annotations

import io
import unittest
from pathlib import Path

import numpy as np

from src.scoring import FrozenModels, budget_metrics, ranked_results, read_batch_csv


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "historical_sample.csv"


class CostChecks(unittest.TestCase):
    def test_official_cost_example(self) -> None:
        labels = np.array([1, 1] + [0] * 10)
        scores = np.array([0.0, 0.0] + [1.0] * 10)
        result = budget_metrics(labels, scores, 10)
        self.assertEqual((result["fp"], result["fn"], result["cost"]), (10, 2, 1100))

    def test_stable_top_k_tie(self) -> None:
        result = budget_metrics(np.array([1, 0, 1]), np.array([0.9, 0.9, 0.1]), 1)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 1))


class CsvScoringChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = FrozenModels()
        cls.x, cls.labels = read_batch_csv(SAMPLE, cls.bundle.features)

    def test_reordered_csv_scores_match(self) -> None:
        reversed_frame = self.x.loc[:, list(reversed(self.bundle.features))].copy()
        reversed_frame.insert(0, "class", np.where(self.labels == 1, "pos", "neg"))
        reordered, labels = read_batch_csv(reversed_frame.to_csv(index=False, na_rep="na"),
                                           self.bundle.features)
        self.assertEqual(list(reordered.columns), self.bundle.features)
        np.testing.assert_array_equal(labels, self.labels)
        original_scores = self.bundle.scores(self.x)
        reordered_scores = self.bundle.scores(reordered)
        for name in original_scores:
            np.testing.assert_allclose(original_scores[name], reordered_scores[name], atol=1e-6)
        ranked = ranked_results(reordered_scores, self.bundle.selected, 20,
                                self.bundle.metadata["models"][self.bundle.selected]["threshold"])
        self.assertEqual(int(ranked["budget_inspection_flag"].sum()), 20)
        self.assertEqual(len(ranked), len(self.x))
        self.assertNotIn("historical_class", ranked)

    def test_missing_column_has_useful_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing 1 required sensor columns"):
            read_batch_csv(self.x.drop(columns=self.bundle.features[0]).head(1).to_csv(index=False),
                           self.bundle.features)

    def test_malformed_value_has_row_and_column(self) -> None:
        frame = self.x.head(2).copy()
        frame[self.bundle.features[0]] = frame[self.bundle.features[0]].astype(object)
        frame.loc[frame.index[1], self.bundle.features[0]] = "bad"
        with self.assertRaisesRegex(ValueError, f"{self.bundle.features[0]}, record 2"):
            read_batch_csv(frame.to_csv(index=False), self.bundle.features)

    def test_upload_can_be_scored_after_rerun(self) -> None:
        upload = io.BytesIO(self.x.head(1).to_csv(index=False, na_rep="na").encode("utf-8"))
        upload.read()  # A UI rerun may leave the cursor at the end.
        parsed, labels = read_batch_csv(upload, self.bundle.features)
        self.assertEqual(len(parsed), 1)
        self.assertIsNone(labels)


if __name__ == "__main__":
    unittest.main()
