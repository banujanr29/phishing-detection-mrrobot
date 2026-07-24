"""Unit tests for sliding-window integration."""

from __future__ import annotations

import unittest
from typing import Any

from src.ml.adaptive import (
    AdaptiveDatasetManager,
    AdaptiveLearningPipeline,
    DriftDetector,
    ModelComparator,
    PerformanceMonitor,
    PredictionLogger,
    RetrainingEngine,
    SlidingWindowManager,
    VerificationService,
    VersionManager,
    WINDOW_SIZE,
)
from src.ml.adaptive.models import PredictionRecord


def _verified_sample(
    prediction_id: str,
    *,
    label: int = 1,
) -> dict[str, Any]:
    record = PredictionLogger.create_prediction_record(
        url=f"https://example.test/{prediction_id}",
        features={"url_length": 40.0},
        prediction=label,
        probability=0.9 if label == 1 else 0.1,
        model_version="v1.0",
    )
    verified = VerificationService().verify(record, true_label=label)
    return {
        "prediction_id": prediction_id,
        "url": verified.url,
        "features": dict(verified.features),
        "verified_label": int(verified.verified_label or label),
        "timestamp": verified.timestamp,
        "prediction": verified.prediction,
        "probability": verified.probability,
        "model_version": verified.model_version,
    }


def _build_pipeline(*, window_size: int) -> AdaptiveLearningPipeline:
    return AdaptiveLearningPipeline(
        prediction_logger=PredictionLogger(),
        verification_service=VerificationService(),
        adaptive_dataset=AdaptiveDatasetManager(),
        sliding_window=SlidingWindowManager(window_size=window_size),
        drift_detector=DriftDetector(),
        performance_monitor=PerformanceMonitor(),
        retraining_engine=RetrainingEngine(enable_ppaw=False),
        model_comparator=ModelComparator(),
        version_manager=VersionManager(),
        persist_experiment_artefacts=False,
        feature_columns=["url_length"],
    )


class SlidingWindowManagerTests(unittest.TestCase):
    """Tests for ``SlidingWindowManager`` behaviour."""

    def setUp(self) -> None:
        self.window = SlidingWindowManager(window_size=3)

    def test_add_sample(self) -> None:
        sample = _verified_sample("p1")
        self.assertTrue(self.window.add_sample(sample))
        self.assertEqual(self.window.size(), 1)
        self.assertEqual(self.window.get_window()[0]["prediction_id"], "p1")

    def test_latest(self) -> None:
        self.assertIsNone(self.window.latest())
        self.window.add_sample(_verified_sample("p1"))
        self.window.add_sample(_verified_sample("p2"))
        latest = self.window.latest()
        assert latest is not None
        self.assertEqual(latest["prediction_id"], "p2")

    def test_oldest(self) -> None:
        self.assertIsNone(self.window.oldest())
        self.window.add_sample(_verified_sample("p1"))
        self.window.add_sample(_verified_sample("p2"))
        oldest = self.window.oldest()
        assert oldest is not None
        self.assertEqual(oldest["prediction_id"], "p1")

    def test_clear(self) -> None:
        self.window.add_sample(_verified_sample("p1"))
        self.window.clear()
        self.assertEqual(self.window.size(), 0)
        self.assertIsNone(self.window.latest())
        self.assertIsNone(self.window.oldest())
        self.assertEqual(self.window.get_window(), [])
        self.assertFalse(self.window.is_full())

    def test_automatic_eviction_when_capacity_exceeded(self) -> None:
        self.window.add_sample(_verified_sample("p1"))
        self.window.add_sample(_verified_sample("p2"))
        self.window.add_sample(_verified_sample("p3"))
        self.assertTrue(self.window.is_full())
        self.window.add_sample(_verified_sample("p4"))

        ids = [sample["prediction_id"] for sample in self.window.get_window()]
        self.assertEqual(ids, ["p2", "p3", "p4"])
        self.assertEqual(self.window.size(), 3)
        oldest = self.window.oldest()
        latest = self.window.latest()
        assert oldest is not None and latest is not None
        self.assertEqual(oldest["prediction_id"], "p2")
        self.assertEqual(latest["prediction_id"], "p4")

    def test_no_duplicate_insertion(self) -> None:
        sample = _verified_sample("p1")
        self.assertTrue(self.window.add_sample(sample))
        self.assertFalse(self.window.add_sample(sample))
        self.assertEqual(self.window.size(), 1)

    def test_duplicate_after_eviction_can_reinsert(self) -> None:
        self.window.add_sample(_verified_sample("p1"))
        self.window.add_sample(_verified_sample("p2"))
        self.window.add_sample(_verified_sample("p3"))
        self.window.add_sample(_verified_sample("p4"))  # evicts p1
        self.assertTrue(self.window.add_sample(_verified_sample("p1")))
        ids = [sample["prediction_id"] for sample in self.window.get_window()]
        self.assertEqual(ids, ["p3", "p4", "p1"])


class AdaptivePipelineSlidingWindowTests(unittest.TestCase):
    """Tests for pipeline sliding-window integration."""

    def _process_and_verify(
        self,
        pipeline: AdaptiveLearningPipeline,
        *,
        url_suffix: str,
        true_label: int = 1,
    ) -> PredictionRecord:
        record = pipeline.process_prediction(
            url=f"https://example.test/{url_suffix}",
            features={"url_length": 40.0},
            prediction=true_label,
            probability=0.93 if true_label == 1 else 0.07,
            model_version="v1.0",
        )
        return pipeline.verify_prediction(record, true_label=true_label)

    def test_pipeline_integration_helpers(self) -> None:
        pipeline = _build_pipeline(window_size=WINDOW_SIZE)
        self.assertEqual(pipeline.window_size(), WINDOW_SIZE)
        self.assertEqual(pipeline.get_recent_verified_samples(), [])

    def test_verify_prediction_updates_dataset_and_window(self) -> None:
        pipeline = _build_pipeline(window_size=5)
        verified = self._process_and_verify(pipeline, url_suffix="a")

        self.assertEqual(pipeline.adaptive_dataset.size(), 1)
        self.assertEqual(pipeline.sliding_window.size(), 1)
        recent = pipeline.get_recent_verified_samples()
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["prediction_id"], verified.prediction_id)
        self.assertEqual(recent[0]["verified_label"], 1)

    def test_duplicate_verify_does_not_duplicate_window(self) -> None:
        pipeline = _build_pipeline(window_size=WINDOW_SIZE)
        record = pipeline.process_prediction(
            url="https://example.test/dup",
            features={"url_length": 40.0},
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        pipeline.verify_prediction(record, true_label=1)
        pipeline.verify_prediction(record, true_label=1)
        self.assertEqual(pipeline.adaptive_dataset.size(), 1)
        self.assertEqual(pipeline.sliding_window.size(), 1)
        self.assertEqual(len(pipeline.get_recent_verified_samples()), 1)

    def test_window_eviction_through_pipeline(self) -> None:
        pipeline = _build_pipeline(window_size=2)
        first = self._process_and_verify(pipeline, url_suffix="1")
        second = self._process_and_verify(pipeline, url_suffix="2")
        third = self._process_and_verify(pipeline, url_suffix="3")

        self.assertEqual(pipeline.adaptive_dataset.size(), 3)
        self.assertEqual(pipeline.sliding_window.size(), 2)
        recent_ids = [
            sample["prediction_id"] for sample in pipeline.get_recent_verified_samples()
        ]
        self.assertEqual(recent_ids, [second.prediction_id, third.prediction_id])
        self.assertNotIn(first.prediction_id, recent_ids)


if __name__ == "__main__":
    unittest.main()
