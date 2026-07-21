"""Unit tests for DriftDetector decision orchestration."""

from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import MagicMock

import pandas as pd

from src.ml.adaptive.drift_detector import DriftDetector
from src.ml.adaptive.ks_test import DatasetKSSummary
from src.ml.adaptive.performance_monitor import PerformanceMetrics, PerformanceMonitor
from src.ml.adaptive.psi import DatasetPSISummary


def _psi_summary(*, drifted: bool) -> DatasetPSISummary:
    return {
        "feature_scores": {"url_length": 0.30 if drifted else 0.01},
        "average_psi": 0.30 if drifted else 0.01,
        "max_psi": 0.30 if drifted else 0.01,
        "drifted_features": ["url_length"] if drifted else [],
    }


def _ks_summary(*, significant: bool) -> DatasetKSSummary:
    return {
        "feature_results": {
            "url_length": {
                "ks_statistic": 0.40 if significant else 0.05,
                "p_value": 0.001 if significant else 0.80,
                "significant": significant,
            }
        },
        "significant_features": ["url_length"] if significant else [],
        "average_ks": 0.40 if significant else 0.05,
        "max_ks": 0.40 if significant else 0.05,
    }


def _performance(*, f1_score: float) -> PerformanceMetrics:
    return {
        "accuracy": f1_score,
        "precision": f1_score,
        "recall": f1_score,
        "f1_score": f1_score,
        "sample_count": 10,
    }


class _StubPSI:
    def __init__(self, summary: DatasetPSISummary) -> None:
        self._summary = summary
        self.calls = 0

    def calculate_dataset_psi(self, **_: Any) -> DatasetPSISummary:
        self.calls += 1
        return self._summary


class _StubKS:
    def __init__(self, summary: DatasetKSSummary) -> None:
        self._summary = summary
        self.calls = 0

    def calculate_dataset_ks(self, **_: Any) -> DatasetKSSummary:
        self.calls += 1
        return self._summary


class DriftDetectorDecisionTests(unittest.TestCase):
    """Tests for the conjunctive adaptive-retraining decision rule."""

    def setUp(self) -> None:
        self.reference_df = pd.DataFrame({"url_length": [1.0, 2.0, 3.0]})
        self.current_df = pd.DataFrame({"url_length": [1.0, 2.0, 3.0]})
        self.feature_names = ["url_length"]
        self.verified_samples = [
            {"prediction": 1, "verified_label": 1},
            {"prediction": 0, "verified_label": 0},
        ]
        self.baseline_metrics = {"f1_score": 0.96}

    def _run(
        self,
        *,
        psi_drifted: bool,
        ks_significant: bool,
        current_f1: float,
    ) -> dict[str, Any]:
        performance_monitor = PerformanceMonitor(drop_threshold=0.05)
        detector = DriftDetector(
            psi_calculator=_StubPSI(_psi_summary(drifted=psi_drifted)),  # type: ignore[arg-type]
            ks_calculator=_StubKS(_ks_summary(significant=ks_significant)),  # type: ignore[arg-type]
            performance_monitor=performance_monitor,
        )

        # Force current metrics via stubbed calculate_metrics while keeping
        # real degradation comparison logic.
        performance_monitor.calculate_metrics = MagicMock(  # type: ignore[method-assign]
            return_value=_performance(f1_score=current_f1)
        )

        return detector.detect_drift(
            reference_df=self.reference_df,
            current_df=self.current_df,
            feature_names=self.feature_names,
            baseline_metrics=self.baseline_metrics,
            verified_samples=self.verified_samples,
        )

    def test_no_drift(self) -> None:
        result = self._run(
            psi_drifted=False,
            ks_significant=False,
            current_f1=0.95,
        )
        self.assertFalse(result["drift_detected"])
        self.assertFalse(result["psi_trigger"])
        self.assertFalse(result["ks_trigger"])
        self.assertFalse(result["performance_trigger"])
        self.assertEqual(result["reason"], "No drift")

    def test_psi_only(self) -> None:
        result = self._run(
            psi_drifted=True,
            ks_significant=False,
            current_f1=0.95,
        )
        self.assertFalse(result["drift_detected"])
        self.assertTrue(result["psi_trigger"])
        self.assertFalse(result["ks_trigger"])
        self.assertFalse(result["performance_trigger"])
        self.assertEqual(result["reason"], "Distribution shifted")

    def test_ks_only(self) -> None:
        result = self._run(
            psi_drifted=False,
            ks_significant=True,
            current_f1=0.95,
        )
        self.assertFalse(result["drift_detected"])
        self.assertFalse(result["psi_trigger"])
        self.assertTrue(result["ks_trigger"])
        self.assertFalse(result["performance_trigger"])
        self.assertEqual(result["reason"], "Distribution shifted")

    def test_performance_only(self) -> None:
        result = self._run(
            psi_drifted=False,
            ks_significant=False,
            current_f1=0.90,
        )
        self.assertFalse(result["drift_detected"])
        self.assertFalse(result["psi_trigger"])
        self.assertFalse(result["ks_trigger"])
        self.assertTrue(result["performance_trigger"])
        self.assertEqual(result["reason"], "Performance degraded")

    def test_psi_and_ks_only(self) -> None:
        result = self._run(
            psi_drifted=True,
            ks_significant=True,
            current_f1=0.95,
        )
        self.assertFalse(result["drift_detected"])
        self.assertTrue(result["psi_trigger"])
        self.assertTrue(result["ks_trigger"])
        self.assertFalse(result["performance_trigger"])
        self.assertEqual(result["reason"], "Distribution shifted")

    def test_psi_and_performance_only(self) -> None:
        result = self._run(
            psi_drifted=True,
            ks_significant=False,
            current_f1=0.90,
        )
        self.assertFalse(result["drift_detected"])
        self.assertTrue(result["psi_trigger"])
        self.assertFalse(result["ks_trigger"])
        self.assertTrue(result["performance_trigger"])
        self.assertEqual(result["reason"], "Performance degraded")

    def test_ks_and_performance_only(self) -> None:
        result = self._run(
            psi_drifted=False,
            ks_significant=True,
            current_f1=0.90,
        )
        self.assertFalse(result["drift_detected"])
        self.assertFalse(result["psi_trigger"])
        self.assertTrue(result["ks_trigger"])
        self.assertTrue(result["performance_trigger"])
        self.assertEqual(result["reason"], "Performance degraded")

    def test_all_three_trigger(self) -> None:
        result = self._run(
            psi_drifted=True,
            ks_significant=True,
            current_f1=0.90,
        )
        self.assertTrue(result["drift_detected"])
        self.assertTrue(result["psi_trigger"])
        self.assertTrue(result["ks_trigger"])
        self.assertTrue(result["performance_trigger"])
        self.assertEqual(result["reason"], "Adaptive retraining recommended")
        self.assertIn("feature_scores", result["psi"])
        self.assertIn("feature_results", result["ks"])
        self.assertIn("f1_score", result["performance"])

    def test_default_dependencies_instantiate(self) -> None:
        detector = DriftDetector()
        self.assertIsNotNone(detector.psi_calculator)
        self.assertIsNotNone(detector.ks_calculator)
        self.assertIsNotNone(detector.performance_monitor)


if __name__ == "__main__":
    unittest.main()
