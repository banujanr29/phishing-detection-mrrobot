"""Integration tests for AdaptiveLearningPipeline orchestration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.ml.adaptive import (
    AdaptiveDatasetManager,
    AdaptiveLearningPipeline,
    AdaptivePipeline,
    DriftDetector,
    ModelComparator,
    PerformanceMonitor,
    PredictionLogger,
    RetrainingEngine,
    SlidingWindowManager,
    VerificationService,
    VersionManager,
)


def _frame(n: int, *, seed: int) -> pd.DataFrame:
    rng_values = [(float(i + seed), float((i + seed) % 3)) for i in range(n)]
    return pd.DataFrame(
        {
            "feat_a": [row[0] for row in rng_values],
            "feat_b": [row[1] for row in rng_values],
            "label": [i % 2 for i in range(n)],
        }
    )


class _StubDrift:
    def __init__(self, decision: dict[str, Any]) -> None:
        self.decision = decision
        self.calls = 0

    def detect_drift(self, **_: Any) -> dict[str, Any]:
        self.calls += 1
        return self.decision


class _StubRetrain:
    def __init__(self, *, f1: float = 0.95) -> None:
        self.f1 = f1
        self.calls = 0

    def train_candidate_model(self, **_: Any) -> dict[str, Any]:
        self.calls += 1
        model = DecisionTreeClassifier(max_depth=1, random_state=0)
        model.fit([[0.0], [1.0]], [0, 1])
        return {
            "candidate_model": model,
            "metrics": {
                "accuracy": self.f1,
                "precision": self.f1,
                "recall": self.f1,
                "f1_score": self.f1,
                "roc_auc": self.f1,
            },
            "training_size": 10,
            "adaptive_sample_count": 2,
            "model_family": "XGBoost",
        }


def _drift_decision(*, detected: bool) -> dict[str, Any]:
    return {
        "drift_detected": detected,
        "psi": {
            "feature_scores": {"feat_a": 0.3 if detected else 0.01},
            "average_psi": 0.3 if detected else 0.01,
            "max_psi": 0.3 if detected else 0.01,
            "drifted_features": ["feat_a"] if detected else [],
        },
        "ks": {
            "feature_results": {},
            "significant_features": ["feat_a"] if detected else [],
            "average_ks": 0.4 if detected else 0.05,
            "max_ks": 0.4 if detected else 0.05,
        },
        "performance": {
            "accuracy": 0.8,
            "precision": 0.8,
            "recall": 0.8,
            "f1_score": 0.8,
            "sample_count": 3,
        },
        "psi_trigger": detected,
        "ks_trigger": detected,
        "performance_trigger": detected,
        "reason": (
            "Adaptive retraining recommended" if detected else "No drift"
        ),
    }


class AdaptivePipelineIntegrationTests(unittest.TestCase):
    """End-to-end orchestration coverage with stubbed heavy components."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        self.features = ["feat_a", "feat_b"]
        self.original = _frame(12, seed=1)
        self.validation = _frame(6, seed=2)
        self.version_manager = VersionManager(
            deployed_dir=root / "deployed",
            archive_dir=root / "archive",
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _build(
        self,
        *,
        window_size: int = 3,
        drift: _StubDrift | None = None,
        retrain: _StubRetrain | None = None,
        comparator: ModelComparator | None = None,
        enable_magg: bool = False,
        min_adaptive_growth_for_retrain: int = 2000,
    ) -> AdaptiveLearningPipeline:
        return AdaptiveLearningPipeline(
            prediction_logger=PredictionLogger(),
            verification_service=VerificationService(),
            adaptive_dataset=AdaptiveDatasetManager(),
            sliding_window=SlidingWindowManager(window_size=window_size),
            drift_detector=drift or _StubDrift(_drift_decision(detected=False)),  # type: ignore[arg-type]
            performance_monitor=PerformanceMonitor(),
            retraining_engine=retrain or _StubRetrain(),  # type: ignore[arg-type]
            model_comparator=comparator or ModelComparator(),
            version_manager=self.version_manager,
            persist_experiment_artefacts=False,
            feature_columns=self.features,
            target_column="label",
            enable_magg=enable_magg,
            min_adaptive_growth_for_retrain=min_adaptive_growth_for_retrain,
        )

    def _fill_window(self, pipeline: AdaptiveLearningPipeline, n: int) -> None:
        for index in range(n):
            record = pipeline.process_prediction(
                url=f"https://example.test/{index}",
                features={"feat_a": float(index), "feat_b": float(index % 2)},
                prediction=index % 2,
                probability=0.8 if index % 2 else 0.2,
                model_version="v0",
            )
            pipeline.verify_prediction(record, true_label=index % 2)

    def test_prediction_logging(self) -> None:
        pipeline = self._build()
        record = pipeline.process_prediction(
            url="https://example.test/a",
            features={"feat_a": 1.0, "feat_b": 0.0},
            prediction=1,
            probability=0.9,
            model_version="v0",
        )
        self.assertEqual(pipeline.prediction_logger.count(), 1)
        self.assertEqual(record.verification_status, "PENDING")
        status = pipeline.get_status()
        self.assertTrue(status["prediction_logged"])
        self.assertFalse(status["verified"])

    def test_verification(self) -> None:
        pipeline = self._build()
        record = pipeline.process_prediction(
            url="https://example.test/a",
            features={"feat_a": 1.0, "feat_b": 0.0},
            prediction=1,
            probability=0.9,
            model_version="v0",
        )
        verified = pipeline.verify_prediction(record, true_label=1)
        self.assertEqual(verified.verification_status, "VERIFIED")
        self.assertEqual(pipeline.adaptive_dataset.size(), 1)
        self.assertEqual(pipeline.sliding_window.size(), 1)

    def test_window_growth(self) -> None:
        pipeline = self._build(window_size=3)
        self._fill_window(pipeline, 2)
        self.assertEqual(pipeline.sliding_window.size(), 2)
        self.assertFalse(pipeline.sliding_window.is_full())

    def test_window_not_full(self) -> None:
        drift = _StubDrift(_drift_decision(detected=True))
        pipeline = self._build(window_size=3, drift=drift)
        self._fill_window(pipeline, 2)
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.9},
        )
        self.assertFalse(status["window_full"])
        self.assertEqual(status["drift_reason"], "Window not full")
        self.assertEqual(drift.calls, 0)
        self.assertFalse(status["retraining_triggered"])

    def test_window_full(self) -> None:
        pipeline = self._build(window_size=3)
        self._fill_window(pipeline, 3)
        self.assertTrue(pipeline.sliding_window.is_full())
        status = pipeline.get_status()
        self.assertTrue(status["window_full"])
        self.assertEqual(status["window_count"], 3)

    def test_no_drift(self) -> None:
        drift = _StubDrift(_drift_decision(detected=False))
        retrain = _StubRetrain()
        pipeline = self._build(window_size=3, drift=drift, retrain=retrain)
        self._fill_window(pipeline, 3)
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.9},
        )
        self.assertTrue(status["window_full"])
        self.assertFalse(status["drift_detected"])
        self.assertFalse(status["retraining_triggered"])
        self.assertEqual(retrain.calls, 0)
        self.assertEqual(status["drift_reason"], "No drift")

    def test_drift_detected(self) -> None:
        drift = _StubDrift(_drift_decision(detected=True))
        # Candidate worse than baseline → no promotion.
        retrain = _StubRetrain(f1=0.80)
        pipeline = self._build(window_size=3, drift=drift, retrain=retrain)
        self._fill_window(pipeline, 3)
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertTrue(status["drift_detected"])
        self.assertTrue(status["retraining_triggered"])
        self.assertTrue(status["candidate_created"])

    def test_retraining_triggered(self) -> None:
        drift = _StubDrift(_drift_decision(detected=True))
        retrain = _StubRetrain(f1=0.80)
        pipeline = self._build(window_size=3, drift=drift, retrain=retrain)
        self._fill_window(pipeline, 3)
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertEqual(retrain.calls, 1)
        self.assertTrue(status["retraining_triggered"])

    def test_candidate_rejected(self) -> None:
        drift = _StubDrift(_drift_decision(detected=True))
        retrain = _StubRetrain(f1=0.80)
        pipeline = self._build(window_size=3, drift=drift, retrain=retrain)
        self._fill_window(pipeline, 3)
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertTrue(status["candidate_rejected"])
        self.assertFalse(status["candidate_promoted"])
        self.assertIsNone(status["current_model_version"])
        self.assertEqual(list((Path(self._tmpdir.name) / "archive").iterdir()), [])

    def test_candidate_promoted(self) -> None:
        drift = _StubDrift(_drift_decision(detected=True))
        retrain = _StubRetrain(f1=0.95)
        pipeline = self._build(window_size=3, drift=drift, retrain=retrain)
        self._fill_window(pipeline, 3)
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertTrue(status["candidate_promoted"])
        self.assertFalse(status["candidate_rejected"])
        self.assertEqual(status["current_model_version"], "v1.0")
        self.assertIsNotNone(status["deployment_summary"])

    def test_version_updated(self) -> None:
        drift = _StubDrift(_drift_decision(detected=True))
        pipeline = self._build(
            window_size=3,
            drift=drift,
            retrain=_StubRetrain(f1=0.96),
        )
        self._fill_window(pipeline, 3)
        first = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertEqual(first["current_model_version"], "v1.0")

        second = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertEqual(second["current_model_version"], "v1.1")
        self.assertEqual(
            pipeline.version_manager.get_current_metadata()["previous_version"],
            "v1.0",
        )

    def test_alias_and_error_preserves_deployment(self) -> None:
        self.assertIs(AdaptivePipeline, AdaptiveLearningPipeline)
        drift = _StubDrift(_drift_decision(detected=True))
        retrain = _StubRetrain(f1=0.95)
        pipeline = self._build(window_size=3, drift=drift, retrain=retrain)
        self._fill_window(pipeline, 3)
        pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertEqual(
            pipeline.version_manager.get_current_metadata()["version"],
            "v1.0",
        )

        pipeline.retraining_engine.train_candidate_model = MagicMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("boom")
        )
        status = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertIsNotNone(status["error"])
        self.assertFalse(status["candidate_promoted"])
        self.assertEqual(
            pipeline.version_manager.get_current_metadata()["version"],
            "v1.0",
        )

    def test_magg_disabled_matches_experiment_a(self) -> None:
        """With MAGG off, every drift-positive cycle may retrain."""
        from src.ml.adaptive.config import ENABLE_MAGG, MIN_ADAPTIVE_GROWTH_FOR_RETRAIN

        self.assertFalse(ENABLE_MAGG)
        self.assertEqual(MIN_ADAPTIVE_GROWTH_FOR_RETRAIN, 2000)

        drift = _StubDrift(_drift_decision(detected=True))
        retrain = _StubRetrain(f1=0.80)
        pipeline = self._build(
            window_size=3,
            drift=drift,
            retrain=retrain,
            enable_magg=False,
        )
        self._fill_window(pipeline, 3)
        first = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        second = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertEqual(retrain.calls, 2)
        self.assertTrue(first["retraining_triggered"])
        self.assertTrue(second["retraining_triggered"])
        # Experiment A: MAGG audit keys must not appear when disabled.
        self.assertNotIn("gate_checked", first)
        self.assertNotIn("suppression_reason", first)
        self.assertNotIn("retrain_suppressed_by_growth_gate", first)
        self.assertIsNone(pipeline.last_retrain_attempt_adaptive_size)
        self.assertEqual(drift.calls, 2)

    def test_magg_suppresses_retrain_until_growth(self) -> None:
        """With MAGG on, second drift cycle is suppressed until growth >= G."""
        drift = _StubDrift(_drift_decision(detected=True))
        retrain = _StubRetrain(f1=0.80)
        pipeline = self._build(
            window_size=3,
            drift=drift,
            retrain=retrain,
            enable_magg=True,
            min_adaptive_growth_for_retrain=2000,
        )
        self._fill_window(pipeline, 3)
        first = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertTrue(first["drift_detected"])
        self.assertTrue(first["retraining_triggered"])
        self.assertFalse(first["retrain_suppressed_by_growth_gate"])
        self.assertEqual(retrain.calls, 1)
        # Pre-checkpoint audit: first attempt has no prior size / growth.
        self.assertIsNone(first.get("last_retrain_adaptive_size"))
        self.assertIsNone(first.get("growth_since_last_retrain"))
        self.assertEqual(pipeline.last_retrain_attempt_adaptive_size, 3)

        suppressed = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertTrue(suppressed["drift_detected"])
        self.assertFalse(suppressed["retraining_triggered"])
        self.assertTrue(suppressed["retrain_suppressed_by_growth_gate"])
        self.assertFalse(suppressed["candidate_created"])
        self.assertEqual(retrain.calls, 1)
        self.assertEqual(drift.calls, 2)
        self.assertTrue(suppressed["gate_checked"])
        self.assertFalse(suppressed["retrain_allowed"])
        self.assertTrue(suppressed["retrain_suppressed_by_growth_gate"])
        self.assertIn("adaptive_growth_below_threshold", str(suppressed["suppression_reason"]))
        self.assertEqual(
            suppressed["drift_reason"], "Adaptive retraining recommended"
        )

        # Grow adaptive dataset by >= G without requiring window refill.
        start = pipeline.adaptive_dataset.size()
        for index in range(2000):
            record = pipeline.process_prediction(
                url=f"https://example.test/magg/{index}",
                features={"feat_a": float(index), "feat_b": float(index % 2)},
                prediction=index % 2,
                probability=0.8 if index % 2 else 0.2,
                model_version="v0",
            )
            pipeline.verify_prediction(record, true_label=index % 2)
        self.assertGreaterEqual(pipeline.adaptive_dataset.size() - start, 2000)

        allowed = pipeline.evaluate_adaptive_cycle(
            self.original,
            self.validation,
            baseline_metrics={"f1_score": 0.90},
        )
        self.assertTrue(allowed["drift_detected"])
        self.assertTrue(allowed["retraining_triggered"])
        self.assertFalse(allowed["retrain_suppressed_by_growth_gate"])
        self.assertEqual(retrain.calls, 2)
        self.assertEqual(
            pipeline.last_retrain_attempt_adaptive_size,
            pipeline.adaptive_dataset.size(),
        )
        # Logged growth is the pre-checkpoint value that authorised the retrain.
        self.assertGreaterEqual(int(allowed["growth_since_last_retrain"]), 2000)
        self.assertEqual(allowed.get("last_retrain_adaptive_size"), 3)
        self.assertIsNotNone(allowed.get("retraining_duration"))
        self.assertGreater(float(allowed["retraining_duration"]), 0.0)
        self.assertEqual(allowed.get("candidate_training_size"), 10)
        self.assertIn("f1_score", allowed.get("candidate_validation_metrics") or {})
        self.assertTrue(allowed["gate_checked"])
        self.assertTrue(allowed["retrain_allowed"])
        self.assertFalse(allowed["retrain_suppressed_by_growth_gate"])
        self.assertIsNone(allowed.get("suppression_reason"))


if __name__ == "__main__":
    unittest.main()
