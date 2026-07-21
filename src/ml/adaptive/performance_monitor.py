"""Classification performance monitoring for verified adaptive samples.

This module is intentionally independent of the adaptive pipeline. It
computes standard binary-classification metrics from verified prediction
outcomes so later drift / promotion logic can consume a stable API.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence, TypedDict

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.ml.adaptive.config import PERFORMANCE_DROP_THRESHOLD


class PerformanceMetrics(TypedDict):
    """Binary classification metrics over verified samples."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    sample_count: int


class PerformanceMonitor:
    """Compute and compare classification quality on verified samples.

    Metrics are positive-class oriented (phishing = ``1``) and use
    ``zero_division=0`` so empty positive / predicted-positive sets remain
    numerically well-defined.
    """

    def __init__(
        self,
        *,
        drop_threshold: float = PERFORMANCE_DROP_THRESHOLD,
    ) -> None:
        """Initialise performance monitoring parameters.

        Args:
            drop_threshold: Minimum F1 drop (baseline - current) that counts
                as performance degradation.
        """
        if drop_threshold < 0.0:
            raise ValueError(
                f"drop_threshold must be non-negative; received {drop_threshold}."
            )
        self.drop_threshold = float(drop_threshold)

    def calculate_metrics(
        self,
        verified_samples: Sequence[Mapping[str, object]],
    ) -> PerformanceMetrics:
        """Calculate accuracy, precision, recall, and F1 from verified samples.

        Args:
            verified_samples: Sequence of mappings that each contain
                ``prediction`` and ``verified_label`` integer fields.

        Returns:
            Metric dictionary including ``sample_count``. An empty input
            yields zeroed metrics with ``sample_count=0``.

        Raises:
            KeyError: If a sample is missing ``prediction`` or
                ``verified_label``.
            ValueError: If labels are not binary ``0`` / ``1``.
        """
        if not verified_samples:
            return {
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "sample_count": 0,
            }

        y_true: list[int] = []
        y_pred: list[int] = []
        for index, sample in enumerate(verified_samples):
            if "prediction" not in sample or "verified_label" not in sample:
                raise KeyError(
                    "Each verified sample must contain 'prediction' and "
                    f"'verified_label' (index={index})."
                )
            truth = int(sample["verified_label"])  # type: ignore[arg-type]
            pred = int(sample["prediction"])  # type: ignore[arg-type]
            if truth not in (0, 1) or pred not in (0, 1):
                raise ValueError(
                    "prediction and verified_label must be binary 0/1; "
                    f"received prediction={pred}, verified_label={truth} "
                    f"(index={index})."
                )
            y_true.append(truth)
            y_pred.append(pred)

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(
                precision_score(y_true, y_pred, zero_division=0)
            ),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "sample_count": len(verified_samples),
        }

    def has_performance_degraded(
        self,
        baseline_metrics: Mapping[str, float | int],
        current_metrics: Mapping[str, float | int],
    ) -> bool:
        """Detect whether current F1 has dropped beyond the configured threshold.

        Degradation is defined as:

            ``baseline_f1 - current_f1 >= drop_threshold``

        Args:
            baseline_metrics: Reference metric mapping containing ``f1_score``.
            current_metrics: Latest metric mapping containing ``f1_score``.

        Returns:
            ``True`` when the F1 drop meets or exceeds ``drop_threshold``.

        Raises:
            KeyError: If either mapping lacks ``f1_score``.
        """
        if "f1_score" not in baseline_metrics:
            raise KeyError("baseline_metrics must contain 'f1_score'.")
        if "f1_score" not in current_metrics:
            raise KeyError("current_metrics must contain 'f1_score'.")

        baseline_f1 = float(baseline_metrics["f1_score"])
        current_f1 = float(current_metrics["f1_score"])
        drop = baseline_f1 - current_f1
        return drop > self.drop_threshold or math.isclose(
            drop,
            self.drop_threshold,
            rel_tol=0.0,
            abs_tol=1e-12,
        )


__all__ = ["PerformanceMetrics", "PerformanceMonitor"]
