"""In-memory prediction event logging for adaptive learning."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Mapping, Sequence

from src.ml.adaptive.models import PredictionRecord

logger = logging.getLogger(__name__)


class PredictionLogger:
    """Store inference events prior to verification and adaptation.

    Persistence is intentionally deferred. The current implementation keeps
    records in memory so Notebook 09 and FastAPI can share the same API
    surface before a durable store is introduced.
    """

    def __init__(self) -> None:
        """Initialise an empty in-memory prediction buffer."""
        self._records: list[PredictionRecord] = []

    @staticmethod
    def create_prediction_record(
        url: str,
        features: Mapping[str, float],
        prediction: int,
        probability: float,
        model_version: str,
    ) -> PredictionRecord:
        """Build a fully populated ``PredictionRecord`` for a new inference.

        Args:
            url: Raw URL string associated with the request.
            features: Feature mapping used at inference time.
            prediction: Hard class label (``0`` legitimate, ``1`` phishing).
            probability: Positive-class (phishing) probability in ``[0, 1]``.
            model_version: Version string of the serving model.

        Returns:
            A ``PredictionRecord`` with a new UUID, UTC timestamp, derived
            confidence, ``PENDING`` verification status, and no verified label.

        Raises:
            ValueError: If ``prediction`` is not binary or ``probability`` is
                outside ``[0, 1]``.
        """
        if prediction not in (0, 1):
            raise ValueError(f"prediction must be 0 or 1; received {prediction!r}.")
        if not 0.0 <= float(probability) <= 1.0:
            raise ValueError(
                f"probability must be in [0, 1]; received {probability!r}."
            )

        prob = float(probability)
        return PredictionRecord(
            prediction_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc),
            url=url,
            features=dict(features),
            prediction=int(prediction),
            probability=prob,
            confidence=max(prob, 1.0 - prob),
            model_version=model_version,
            verification_status="PENDING",
            verified_label=None,
        )

    def add_prediction(self, record: PredictionRecord) -> None:
        """Append a prediction record to the buffer.

        Args:
            record: Fully populated ``PredictionRecord`` instance.
        """
        self._records.append(record)
        logger.debug(
            "Logged prediction_id=%s version=%s status=%s",
            record.prediction_id,
            record.model_version,
            record.verification_status,
        )

    def log_prediction(
        self,
        url: str,
        features: Mapping[str, float],
        prediction: int,
        probability: float,
        model_version: str,
    ) -> PredictionRecord:
        """Create a prediction record, store it, and return it.

        Args:
            url: Raw URL string associated with the request.
            features: Feature mapping used at inference time.
            prediction: Hard class label (``0`` legitimate, ``1`` phishing).
            probability: Positive-class (phishing) probability in ``[0, 1]``.
            model_version: Version string of the serving model.

        Returns:
            The stored ``PredictionRecord``.
        """
        record = self.create_prediction_record(
            url=url,
            features=features,
            prediction=prediction,
            probability=probability,
            model_version=model_version,
        )
        self.add_prediction(record)
        return record

    def get_all_predictions(self) -> list[PredictionRecord]:
        """Return a shallow copy of all logged predictions in insertion order."""
        return list(self._records)

    def get_unverified_predictions(self) -> list[PredictionRecord]:
        """Return predictions that still require verification."""
        return [
            record
            for record in self._records
            if record.verification_status == "PENDING"
        ]

    def count(self) -> int:
        """Return the number of stored prediction records."""
        return len(self._records)

    def clear(self) -> None:
        """Remove all stored prediction records."""
        self._records.clear()

    def latest(self) -> PredictionRecord | None:
        """Return the most recently inserted prediction, or ``None`` if empty."""
        if not self._records:
            return None
        return self._records[-1]

    def extend(self, records: Sequence[PredictionRecord]) -> None:
        """Append multiple prediction records in order.

        Args:
            records: Sequence of ``PredictionRecord`` instances.
        """
        for record in records:
            self.add_prediction(record)


__all__ = ["PredictionLogger"]
