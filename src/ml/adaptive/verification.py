"""Verification helpers for adaptive learning simulations.

In production, verification would be provided by analysts or trusted feeds.
For Notebook 09 research simulations, ground-truth labels are supplied
explicitly so the adaptive loop can be studied under controlled conditions.
"""

from __future__ import annotations

import logging

from src.ml.adaptive.models import PredictionRecord

logger = logging.getLogger(__name__)


class VerificationService:
    """Attach ground-truth labels to logged predictions.

    This service does not contact external reputation systems. It only
    simulates verification so the adaptive pipeline can be exercised
    reproducibly against known labels.
    """

    def verify(
        self,
        prediction_record: PredictionRecord,
        true_label: int,
    ) -> PredictionRecord:
        """Verify a prediction using an externally provided true label.

        Args:
            prediction_record: Prediction event to update in-place.
            true_label: Ground-truth class label (``0`` or ``1``).

        Returns:
            The updated ``PredictionRecord`` with verification fields set.

        Raises:
            ValueError: If ``true_label`` is not a binary class id.
        """
        if true_label not in (0, 1):
            raise ValueError(f"true_label must be 0 or 1; received {true_label!r}.")

        prediction_record.verified_label = int(true_label)
        prediction_record.verification_status = "VERIFIED"
        logger.debug(
            "Verified prediction_id=%s | pred=%s | true=%s",
            prediction_record.prediction_id,
            prediction_record.prediction,
            true_label,
        )
        return prediction_record


__all__ = ["VerificationService"]
