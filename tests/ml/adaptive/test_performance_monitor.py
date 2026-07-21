"""Unit tests for adaptive performance monitoring."""

from __future__ import annotations

import unittest

from src.ml.adaptive.config import PERFORMANCE_DROP_THRESHOLD
from src.ml.adaptive.performance_monitor import PerformanceMonitor


class CalculateMetricsTests(unittest.TestCase):
    """Tests for ``PerformanceMonitor.calculate_metrics``."""

    def setUp(self) -> None:
        self.monitor = PerformanceMonitor()

    def test_perfect_predictions(self) -> None:
        samples = [
            {"prediction": 1, "verified_label": 1},
            {"prediction": 0, "verified_label": 0},
            {"prediction": 1, "verified_label": 1},
            {"prediction": 0, "verified_label": 0},
        ]
        metrics = self.monitor.calculate_metrics(samples)
        self.assertEqual(metrics["sample_count"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["f1_score"], 1.0)

    def test_partially_correct_predictions(self) -> None:
        # TP=1, FP=1, FN=1, TN=1 → precision=0.5, recall=0.5, f1=0.5, acc=0.5
        samples = [
            {"prediction": 1, "verified_label": 1},
            {"prediction": 1, "verified_label": 0},
            {"prediction": 0, "verified_label": 1},
            {"prediction": 0, "verified_label": 0},
        ]
        metrics = self.monitor.calculate_metrics(samples)
        self.assertEqual(metrics["sample_count"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1_score"], 0.5)

    def test_zero_precision(self) -> None:
        # All predicted positives are false positives; no true positives.
        samples = [
            {"prediction": 1, "verified_label": 0},
            {"prediction": 1, "verified_label": 0},
            {"prediction": 0, "verified_label": 0},
        ]
        metrics = self.monitor.calculate_metrics(samples)
        self.assertAlmostEqual(metrics["precision"], 0.0)
        self.assertAlmostEqual(metrics["recall"], 0.0)
        self.assertAlmostEqual(metrics["f1_score"], 0.0)
        self.assertAlmostEqual(metrics["accuracy"], 1.0 / 3.0)

    def test_zero_recall(self) -> None:
        # Positives exist but none are predicted.
        samples = [
            {"prediction": 0, "verified_label": 1},
            {"prediction": 0, "verified_label": 1},
            {"prediction": 0, "verified_label": 0},
        ]
        metrics = self.monitor.calculate_metrics(samples)
        self.assertAlmostEqual(metrics["precision"], 0.0)
        self.assertAlmostEqual(metrics["recall"], 0.0)
        self.assertAlmostEqual(metrics["f1_score"], 0.0)
        self.assertAlmostEqual(metrics["accuracy"], 1.0 / 3.0)

    def test_empty_sample_list(self) -> None:
        metrics = self.monitor.calculate_metrics([])
        self.assertEqual(metrics["sample_count"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)
        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["f1_score"], 0.0)


class DegradationDetectionTests(unittest.TestCase):
    """Tests for ``PerformanceMonitor.has_performance_degraded``."""

    def setUp(self) -> None:
        self.monitor = PerformanceMonitor(
            drop_threshold=PERFORMANCE_DROP_THRESHOLD
        )

    def test_degradation_detection(self) -> None:
        baseline = {"f1_score": 0.96}
        current = {"f1_score": 0.90}
        self.assertTrue(
            self.monitor.has_performance_degraded(baseline, current)
        )

    def test_no_degradation(self) -> None:
        baseline = {"f1_score": 0.96}
        current = {"f1_score": 0.94}
        self.assertFalse(
            self.monitor.has_performance_degraded(baseline, current)
        )

    def test_exact_threshold_is_degradation(self) -> None:
        baseline = {"f1_score": 0.95}
        current = {"f1_score": 0.90}  # drop == 0.05
        self.assertTrue(
            self.monitor.has_performance_degraded(baseline, current)
        )


if __name__ == "__main__":
    unittest.main()
