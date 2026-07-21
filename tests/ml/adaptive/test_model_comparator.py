"""Unit tests for adaptive model comparison."""

from __future__ import annotations

import unittest

from src.ml.adaptive.model_comparator import ModelComparator


class ModelComparatorTests(unittest.TestCase):
    """Tests for ``ModelComparator.compare_models``."""

    def setUp(self) -> None:
        self.comparator = ModelComparator()

    def test_candidate_improves_f1(self) -> None:
        current = {
            "f1_score": 0.90,
            "accuracy": 0.91,
            "precision": 0.88,
            "recall": 0.92,
            "roc_auc": 0.95,
        }
        candidate = {
            "f1_score": 0.94,
            "accuracy": 0.93,
            "precision": 0.91,
            "recall": 0.97,
            "roc_auc": 0.97,
        }
        result = self.comparator.compare_models(current, candidate)
        self.assertTrue(result["candidate_is_better"])
        self.assertAlmostEqual(result["current_f1"], 0.90)
        self.assertAlmostEqual(result["candidate_f1"], 0.94)
        self.assertAlmostEqual(result["improvement"], 0.04)
        self.assertEqual(result["reason"], "Candidate model improves performance")
        self.assertAlmostEqual(result["candidate_accuracy"], 0.93)
        self.assertAlmostEqual(result["candidate_precision"], 0.91)
        self.assertAlmostEqual(result["candidate_recall"], 0.97)
        self.assertAlmostEqual(result["candidate_roc_auc"], 0.97)

    def test_equal_f1(self) -> None:
        current = {"f1_score": 0.92, "accuracy": 0.90}
        candidate = {"f1_score": 0.92, "accuracy": 0.95}
        result = self.comparator.compare_models(current, candidate)
        self.assertFalse(result["candidate_is_better"])
        self.assertAlmostEqual(result["improvement"], 0.0)
        self.assertEqual(result["reason"], "Current model retained")
        # Secondary metrics differ but must not flip the decision.
        self.assertAlmostEqual(result["candidate_accuracy"], 0.95)
        self.assertAlmostEqual(result["current_accuracy"], 0.90)

    def test_candidate_worse(self) -> None:
        current = {"f1_score": 0.95, "precision": 0.94, "recall": 0.96}
        candidate = {"f1_score": 0.90, "precision": 0.99, "recall": 0.80}
        result = self.comparator.compare_models(current, candidate)
        self.assertFalse(result["candidate_is_better"])
        self.assertAlmostEqual(result["improvement"], -0.05)
        self.assertEqual(result["reason"], "Current model retained")

    def test_missing_metrics(self) -> None:
        with self.assertRaises(KeyError):
            self.comparator.compare_models(
                {"accuracy": 0.9},
                {"f1_score": 0.91},
            )
        with self.assertRaises(KeyError):
            self.comparator.compare_models(
                {"f1_score": 0.9},
                {"accuracy": 0.91},
            )

    def test_f1_alias_accepted(self) -> None:
        result = self.comparator.compare_models(
            {"f1": 0.80},
            {"f1": 0.85},
        )
        self.assertTrue(result["candidate_is_better"])
        self.assertIsNone(result["current_accuracy"])
        self.assertIsNone(result["candidate_roc_auc"])


if __name__ == "__main__":
    unittest.main()
