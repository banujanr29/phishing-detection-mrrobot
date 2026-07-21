"""Shared data models for the adaptive learning subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

VerificationStatus = Literal["PENDING", "VERIFIED", "REJECTED"]


@dataclass(slots=True)
class PredictionRecord:
    """One logged inference event awaiting or holding verification.

    Attributes:
        prediction_id: Stable unique identifier for the prediction event.
        timestamp: UTC time when the prediction was produced.
        url: Raw URL string associated with the request.
        features: Ordered feature mapping used at inference time.
        prediction: Hard class label (``0`` legitimate, ``1`` phishing).
        probability: Positive-class (phishing) probability in ``[0, 1]``.
        confidence: Confidence score derived from the probability.
        model_version: Version string of the serving model.
        verification_status: Verification lifecycle state.
        verified_label: Ground-truth label once verified, else ``None``.
    """

    prediction_id: str
    timestamp: datetime
    url: str
    features: dict[str, float]
    prediction: int
    probability: float
    confidence: float
    model_version: str
    verification_status: VerificationStatus = "PENDING"
    verified_label: int | None = None


@dataclass(slots=True)
class VersionMetadata:
    """Provenance and quality metadata for one adaptive model version.

    Attributes:
        version: Human-readable version identifier (e.g. ``v1``).
        timestamp: UTC time when the version was registered.
        training_samples: Number of base/static training rows used.
        adaptive_samples: Number of verified adaptive rows incorporated.
        psi_score: Population Stability Index observed at promotion time.
        ks_pvalue: Kolmogorov–Smirnov p-value observed at promotion time.
        accuracy: Held-out or window accuracy for the version.
        precision: Positive-class precision.
        recall: Positive-class recall.
        f1: Positive-class F1-score.
        roc_auc: ROC-AUC for the version.
        model_path: Filesystem path to the persisted model bundle.
        extra: Optional free-form provenance fields.
    """

    version: str
    timestamp: datetime
    training_samples: int
    adaptive_samples: int
    psi_score: float | None
    ks_pvalue: float | None
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    roc_auc: float | None
    model_path: Path
    extra: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "PredictionRecord",
    "VerificationStatus",
    "VersionMetadata",
]
