"""Verified-sample accumulation for adaptive dataset construction."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, TypedDict

from src.ml.adaptive.models import PredictionRecord

logger = logging.getLogger(__name__)


class VerifiedSample(TypedDict):
    """One verified adaptive-learning sample stored in memory."""

    prediction_id: str
    url: str
    features: dict[str, float]
    verified_label: int
    timestamp: datetime
    prediction: int
    probability: float
    model_version: str


class AdaptiveDatasetManager:
    """Accumulate verified URL samples for later adaptive retraining.

    Samples are keyed by ``prediction_id`` so the same verified prediction
    cannot be inserted twice. Persistence is deferred to a later milestone.
    """

    def __init__(self) -> None:
        """Initialise an empty verified-sample store."""
        self._samples: list[VerifiedSample] = []
        self._prediction_ids: set[str] = set()

    def append_verified_sample(
        self,
        prediction_record: PredictionRecord,
    ) -> bool:
        """Append a verified prediction if it has not already been stored.

        Args:
            prediction_record: Prediction that already carries a verified label.

        Returns:
            ``True`` if the sample was appended, ``False`` if a sample with the
            same ``prediction_id`` was already present.

        Raises:
            ValueError: If the record is not verified or lacks a verified label.
        """
        if (
            prediction_record.verification_status != "VERIFIED"
            or prediction_record.verified_label is None
        ):
            raise ValueError(
                "Only VERIFIED PredictionRecord instances with verified_label "
                "can be appended to the adaptive dataset."
            )

        if prediction_record.prediction_id in self._prediction_ids:
            logger.debug(
                "Skipped duplicate adaptive sample | prediction_id=%s",
                prediction_record.prediction_id,
            )
            return False

        sample: VerifiedSample = {
            "prediction_id": prediction_record.prediction_id,
            "url": prediction_record.url,
            "features": dict(prediction_record.features),
            "verified_label": int(prediction_record.verified_label),
            "timestamp": prediction_record.timestamp,
            "prediction": int(prediction_record.prediction),
            "probability": float(prediction_record.probability),
            "model_version": prediction_record.model_version,
        }
        self._samples.append(sample)
        self._prediction_ids.add(prediction_record.prediction_id)
        logger.debug(
            "Appended verified sample | prediction_id=%s | label=%s | size=%d",
            prediction_record.prediction_id,
            prediction_record.verified_label,
            len(self._samples),
        )
        return True

    def get_verified_dataset(self) -> list[dict[str, Any]]:
        """Return a shallow copy of all verified samples in insertion order.

        Returns:
            List of sample dictionaries containing ``url``, ``features``,
            ``verified_label``, ``timestamp``, ``prediction``, ``probability``,
            ``model_version``, and ``prediction_id``.
        """
        return [dict(sample) for sample in self._samples]

    def size(self) -> int:
        """Return the number of verified samples currently stored."""
        return len(self._samples)

    def clear(self) -> None:
        """Remove all verified samples from the store."""
        self._samples.clear()
        self._prediction_ids.clear()

    def latest(self) -> dict[str, Any] | None:
        """Return the most recently appended sample, or ``None`` if empty."""
        if not self._samples:
            return None
        return dict(self._samples[-1])


__all__ = ["AdaptiveDatasetManager", "VerifiedSample"]
