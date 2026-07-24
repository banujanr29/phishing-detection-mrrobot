"""Unit tests for adaptive prediction logging."""

from __future__ import annotations

import unittest
import uuid
from datetime import datetime, timezone

from src.ml.adaptive import AdaptiveLearningPipeline, PredictionLogger
from src.ml.adaptive.models import PredictionRecord


class PredictionRecordCreationTests(unittest.TestCase):
    """Tests for ``PredictionLogger.create_prediction_record``."""

    def setUp(self) -> None:
        self.features = {"url_length": 42.0, "has_https": 1.0}

    def test_record_creation_fields(self) -> None:
        record = PredictionLogger.create_prediction_record(
            url="https://example.test/login",
            features=self.features,
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        self.assertIsInstance(record, PredictionRecord)
        self.assertEqual(record.url, "https://example.test/login")
        self.assertEqual(record.features, self.features)
        self.assertEqual(record.prediction, 1)
        self.assertEqual(record.probability, 0.93)
        self.assertEqual(record.model_version, "v1.0")

    def test_uuid_generated(self) -> None:
        record = PredictionLogger.create_prediction_record(
            url="https://example.test/a",
            features=self.features,
            prediction=0,
            probability=0.12,
            model_version="v1.0",
        )
        parsed = uuid.UUID(record.prediction_id)
        self.assertEqual(str(parsed), record.prediction_id)

    def test_uuid_unique_across_records(self) -> None:
        first = PredictionLogger.create_prediction_record(
            url="https://example.test/a",
            features=self.features,
            prediction=0,
            probability=0.10,
            model_version="v1.0",
        )
        second = PredictionLogger.create_prediction_record(
            url="https://example.test/b",
            features=self.features,
            prediction=1,
            probability=0.90,
            model_version="v1.0",
        )
        self.assertNotEqual(first.prediction_id, second.prediction_id)

    def test_timestamp_exists_and_is_utc(self) -> None:
        before = datetime.now(timezone.utc)
        record = PredictionLogger.create_prediction_record(
            url="https://example.test/a",
            features=self.features,
            prediction=1,
            probability=0.80,
            model_version="v1.0",
        )
        after = datetime.now(timezone.utc)
        self.assertIsInstance(record.timestamp, datetime)
        self.assertEqual(record.timestamp.tzinfo, timezone.utc)
        self.assertLessEqual(before, record.timestamp)
        self.assertLessEqual(record.timestamp, after)

    def test_confidence_calculation_high_probability(self) -> None:
        record = PredictionLogger.create_prediction_record(
            url="https://example.test/a",
            features=self.features,
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        self.assertAlmostEqual(record.confidence, 0.93)

    def test_confidence_calculation_low_probability(self) -> None:
        record = PredictionLogger.create_prediction_record(
            url="https://example.test/a",
            features=self.features,
            prediction=0,
            probability=0.07,
            model_version="v1.0",
        )
        self.assertAlmostEqual(record.confidence, 0.93)

    def test_pending_verification_defaults(self) -> None:
        record = PredictionLogger.create_prediction_record(
            url="https://example.test/a",
            features=self.features,
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        self.assertEqual(record.verification_status, "PENDING")
        self.assertIsNone(record.verified_label)


class PredictionLoggerBehaviourTests(unittest.TestCase):
    """Tests for in-memory ``PredictionLogger`` storage behaviour."""

    def setUp(self) -> None:
        self.logger = PredictionLogger()
        self.features = {"url_length": 42.0}

    def test_logger_count_and_insertion_order(self) -> None:
        first = self.logger.log_prediction(
            url="https://example.test/a",
            features=self.features,
            prediction=0,
            probability=0.20,
            model_version="v1.0",
        )
        second = self.logger.log_prediction(
            url="https://example.test/b",
            features=self.features,
            prediction=1,
            probability=0.95,
            model_version="v1.0",
        )
        self.assertEqual(self.logger.count(), 2)
        all_records = self.logger.get_all_predictions()
        self.assertEqual(all_records[0].prediction_id, first.prediction_id)
        self.assertEqual(all_records[1].prediction_id, second.prediction_id)

    def test_latest_returns_most_recent(self) -> None:
        self.assertIsNone(self.logger.latest())
        self.logger.log_prediction(
            url="https://example.test/a",
            features=self.features,
            prediction=0,
            probability=0.20,
            model_version="v1.0",
        )
        latest = self.logger.log_prediction(
            url="https://example.test/b",
            features=self.features,
            prediction=1,
            probability=0.95,
            model_version="v1.0",
        )
        self.assertIs(self.logger.latest(), latest)

    def test_get_unverified_predictions_pending_only(self) -> None:
        pending = self.logger.log_prediction(
            url="https://example.test/a",
            features=self.features,
            prediction=1,
            probability=0.90,
            model_version="v1.0",
        )
        verified = self.logger.log_prediction(
            url="https://example.test/b",
            features=self.features,
            prediction=0,
            probability=0.10,
            model_version="v1.0",
        )
        verified.verification_status = "VERIFIED"
        verified.verified_label = 0

        unverified = self.logger.get_unverified_predictions()
        self.assertEqual(len(unverified), 1)
        self.assertEqual(unverified[0].prediction_id, pending.prediction_id)
        self.assertEqual(unverified[0].verification_status, "PENDING")

    def test_clear_empties_buffer(self) -> None:
        self.logger.log_prediction(
            url="https://example.test/a",
            features=self.features,
            prediction=1,
            probability=0.90,
            model_version="v1.0",
        )
        self.logger.clear()
        self.assertEqual(self.logger.count(), 0)
        self.assertIsNone(self.logger.latest())
        self.assertEqual(self.logger.get_all_predictions(), [])


class AdaptivePipelinePredictionFlowTests(unittest.TestCase):
    """Tests for ``AdaptiveLearningPipeline.process_prediction``."""

    def test_process_prediction_stores_record(self) -> None:
        pipeline = AdaptiveLearningPipeline(
            feature_columns=["url_length"],
            persist_experiment_artefacts=False,
        )
        record = pipeline.process_prediction(
            url="https://example.test/login",
            features={"url_length": 40.0},
            prediction=1,
            probability=0.93,
            model_version="v1.0",
        )
        self.assertEqual(pipeline.prediction_logger.count(), 1)
        self.assertIs(pipeline.prediction_logger.latest(), record)
        self.assertEqual(record.verification_status, "PENDING")
        self.assertIsNone(record.verified_label)
        self.assertAlmostEqual(record.confidence, 0.93)


if __name__ == "__main__":
    unittest.main()
