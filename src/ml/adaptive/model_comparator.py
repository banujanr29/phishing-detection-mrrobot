"""Compare deployed and candidate model metrics before adaptive promotion.

This module performs metric comparison only. It does not train, deploy,
persist, or version models.

Frozen promotion rule (Notebook 09)
-----------------------------------
Promotion is determined solely by validation / reference F1-score:
``candidate_f1 > current_f1``. Accuracy, precision, recall, and ROC-AUC are
reported for transparency only.
"""

from __future__ import annotations

from typing import Any, Mapping, TypedDict


class ModelComparisonResult(TypedDict):
    """Structured comparison outcome for adaptive promotion decisions."""

    candidate_is_better: bool
    current_f1: float
    candidate_f1: float
    improvement: float
    reason: str
    current_accuracy: float | None
    candidate_accuracy: float | None
    current_precision: float | None
    candidate_precision: float | None
    current_recall: float | None
    candidate_recall: float | None
    current_roc_auc: float | None
    candidate_roc_auc: float | None


class ModelComparator:
    """Decide whether a candidate model outperforms the deployed model.

    Promotion is determined solely by F1-score. Accuracy, precision, recall,
    and ROC-AUC are included for reporting only.
    """

    _F1_KEYS: tuple[str, ...] = ("f1_score", "f1")
    _SECONDARY_KEYS: tuple[str, ...] = (
        "accuracy",
        "precision",
        "recall",
        "roc_auc",
    )

    def compare_models(
        self,
        current_model_metrics: Mapping[str, Any],
        candidate_model_metrics: Mapping[str, Any],
    ) -> ModelComparisonResult:
        """Compare current and candidate metrics using F1 as the primary rule.

        Args:
            current_model_metrics: Metrics for the deployed model. Must include
                ``f1_score`` (or ``f1``).
            candidate_model_metrics: Metrics for the candidate model. Must
                include ``f1_score`` (or ``f1``).

        Returns:
            Comparison payload with ``candidate_is_better``, F1 values,
            improvement delta, reason string, and optional secondary metrics.

        Raises:
            KeyError: If either mapping is missing an F1 metric.
            TypeError: If an F1 value cannot be interpreted as a float.
        """
        current_f1 = self._require_f1(current_model_metrics, name="current_model_metrics")
        candidate_f1 = self._require_f1(
            candidate_model_metrics,
            name="candidate_model_metrics",
        )

        candidate_is_better = candidate_f1 > current_f1
        improvement = candidate_f1 - current_f1
        reason = (
            "Candidate model improves performance"
            if candidate_is_better
            else "Current model retained"
        )

        return {
            "candidate_is_better": candidate_is_better,
            "current_f1": current_f1,
            "candidate_f1": candidate_f1,
            "improvement": improvement,
            "reason": reason,
            "current_accuracy": self._optional_float(
                current_model_metrics, "accuracy"
            ),
            "candidate_accuracy": self._optional_float(
                candidate_model_metrics, "accuracy"
            ),
            "current_precision": self._optional_float(
                current_model_metrics, "precision"
            ),
            "candidate_precision": self._optional_float(
                candidate_model_metrics, "precision"
            ),
            "current_recall": self._optional_float(current_model_metrics, "recall"),
            "candidate_recall": self._optional_float(
                candidate_model_metrics, "recall"
            ),
            "current_roc_auc": self._optional_float(current_model_metrics, "roc_auc"),
            "candidate_roc_auc": self._optional_float(
                candidate_model_metrics, "roc_auc"
            ),
        }

    def _require_f1(self, metrics: Mapping[str, Any], *, name: str) -> float:
        """Extract a required F1 score from a metrics mapping."""
        for key in self._F1_KEYS:
            if key in metrics:
                value = metrics[key]
                try:
                    return float(value)
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        f"{name}['{key}'] must be numeric; received {value!r}."
                    ) from exc
        raise KeyError(
            f"{name} must contain one of {self._F1_KEYS}; "
            f"received keys={sorted(metrics)}."
        )

    @staticmethod
    def _optional_float(metrics: Mapping[str, Any], key: str) -> float | None:
        """Return a secondary metric as float, or ``None`` when absent/invalid."""
        if key not in metrics or metrics[key] is None:
            return None
        try:
            return float(metrics[key])
        except (TypeError, ValueError):
            return None


__all__ = ["ModelComparator", "ModelComparisonResult"]
