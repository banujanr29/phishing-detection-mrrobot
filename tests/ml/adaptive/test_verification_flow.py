"""Unit tests for verification and adaptive dataset integration."""

from __future__ import annotations

import unittest

from src.ml.adaptive import (
    AdaptiveDatasetManager,
    AdaptiveLearningPipeline,
    PredictionLogger,
    VerificationService,
)
from src.ml.adaptive.models import PredictionRecord


def _make_record(
    *,
    prediction_id: str = "pred-001",
    prediction: int = 1,
    probability: float = 0.93,
) -> PredictionRecord:
    return PredictionLogger.create_prediction_record(
        url="https://example.test/login",
        features={"url_length": 40.0, "has_https": 1.0},
        prediction=prediction,
        probability=probability,
        model_version="v1.0",
    )


class VerificationServiceTests(unittest.TestCase):
    """Tests for ``VerificationService.verify``."""

    def setUp(self) -> None:
        self.service = VerificationService()

    def test_successful_verification(self) -> None:
        record = _make_record()
        verified = self.service.verify(record, true_label=1)
        self.assertIs(verified, record)
        self.assertEqual(verified.verification_status, "VERIFIED")
        self.assertEqual(verified.verified_label, 1)

    def test_verification_status_updated(self) -> None:
        record = _make_record()
        self.assertEqual(record.verification_status, "PENDING")
        self.service.verify(record, true_label=0)
        self.assertEqual(record.verification_status, "VERIFIED")

    def test_verified_label_stored_correctly(self) -> None:
        record = _make_record(prediction=0, probability=0.12)
        self.service.verify(record, true_label=0)
        self.assertEqual(record.verified_label, 0)

        other = _make_record(prediction=1, probability=0.88)
        self.service.verify(other, true_label=1)
        self.assertEqual(other.verified_label, 1)

    def test_invalid_label_raises_value_error(self) -> None:
        record = _make_record()
        with self.assertRaises(ValueError):
            self.service.verify(record, true_label=2)
        with self.assertRaises(ValueError):
            self.service.verify(record, true_label=-1)
        self.assertEqual(record.verification_status, "PENDING")
        self.assertIsNone(record.verified_label)


class AdaptiveDatasetManagerTests(unittest.TestCase):
    """Tests for ``AdaptiveDatasetManager`` storage behaviour."""

    def setUp(self) -> None:
        self.dataset = AdaptiveDatasetManager()
        self.service = VerificationService()

    def _verified_record(self, true_label: int = 1) -> PredictionRecord:
        record = _make_record()
        return self.service.verify(record, true_label=true_label)

    def test_adaptive_dataset_increases(self) -> None:
        self.assertEqual(self.dataset.size(), 0)
        appended = self.dataset.append_verified_sample(self._verified_record())
        self.assertTrue(appended)
        self.assertEqual(self.dataset.size(), 1)

    def test_verified_fields_stored(self) -> None:
        record = self._verified_record(true_label=1)
        self.dataset.append_verified_sample(record)
        sample = self.dataset.latest()
        assert sample is not None
        self.assertEqual(sample["url"], record.url)
        self.assertEqual(sample["features"], record.features)
        self.assertEqual(sample["verified_label"], 1)
        self.assertEqual(sample["timestamp"], record.timestamp)
        self.assertEqual(sample["prediction"], record.prediction)
        self.assertEqual(sample["probability"], record.probability)
        self.assertEqual(sample["model_version"], record.model_version)
        self.assertEqual(sample["prediction_id"], record.prediction_id)

    def test_duplicate_prevention(self) -> None:
        record = self._verified_record(true_label=1)
        self.assertTrue(self.dataset.append_verified_sample(record))
        self.assertFalse(self.dataset.append_verified_sample(record))
        self.assertEqual(self.dataset.size(), 1)
        self.assertEqual(len(self.dataset.get_verified_dataset()), 1)

    def test_latest_returns_most_recent(self) -> None:
        self.assertIsNone(self.dataset.latest())
        first = self._verified_record(true_label=0)
        second = self._verified_record(true_label=1)
        self.dataset.append_verified_sample(first)
        self.dataset.append_verified_sample(second)
        latest = self.dataset.latest()
        assert latest is not None
        self.assertEqual(latest["prediction_id"], second.prediction_id)
        self.assertEqual(latest["verified_label"], 1)

    def test_clear_empties_store(self) -> None:
        self.dataset.append_verified_sample(self._verified_record())
        self.dataset.clear()
        self.assertEqual(self.dataset.size(), 0)
        self.assertIsNone(self.dataset.latest())
        self.assertEqual(self.dataset.get_verified_dataset(), [])

    def test_reject_unverified_record(self) -> None:
        pending = _make_record()
        with self.assertRaises(ValueError):
            self.dataset.append_verified_sample(pending)


class AdaptivePipelineVerificationFlowTests(unittest.TestCase):
    """Tests for ``AdaptiveLearningPipeline.verify_prediction``."""

    def _pipeline(self) -> AdaptiveLearningPipeline:
        return AdaptiveLearningPipeline(
            feature_columns=["url_length"],
            persist_experiment_artefacts=False,
        )

    def test_end_to_end_verify_prediction(self) -> None:
        pipeline = self._pipeline()
        record = pipeline.process_prediction(
            url="https://example.test/login",
            features={"url_length": 40.0},
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        verified = pipeline.verify_prediction(record, true_label=1)

        self.assertEqual(verified.verification_status, "VERIFIED")
        self.assertEqual(verified.verified_label, 1)
        self.assertEqual(pipeline.adaptive_dataset.size(), 1)

    def test_duplicate_verify_prediction_does_not_increase_size(self) -> None:
        pipeline = self._pipeline()
        record = pipeline.process_prediction(
            url="https://example.test/login",
            features={"url_length": 40.0},
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        pipeline.verify_prediction(record, true_label=1)
        pipeline.verify_prediction(record, true_label=1)
        self.assertEqual(pipeline.adaptive_dataset.size(), 1)

    def test_invalid_label_raises_and_dataset_unchanged(self) -> None:
        pipeline = self._pipeline()
        record = pipeline.process_prediction(
            url="https://example.test/login",
            features={"url_length": 40.0},
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        with self.assertRaises(ValueError):
            pipeline.verify_prediction(record, true_label=5)
        self.assertEqual(record.verification_status, "PENDING")
        self.assertEqual(pipeline.adaptive_dataset.size(), 0)


if __name__ == "__main__":
    unittest.main()
