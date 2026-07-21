"""Binary classification metrics for phishing detection evaluation.

Purpose
    Centralise all metric computation used by Notebooks 06–09 and future
    FastAPI evaluation endpoints. This module never trains models, scales
    features, plots figures, or writes files.

Public API
    ``evaluate_binary_classification(y_true, y_pred, y_prob=None)``
    returns an ``EvaluationResult`` dataclass.

Probability-based metrics (ROC-AUC, PR-AUC) are computed only when
``y_prob`` is provided; otherwise they are set to ``None``.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ml.constants import POSITIVE_LABEL

logger = logging.getLogger(__name__)

_BINARY_LABELS: tuple[int, int] = (0, 1)
_TARGET_NAMES: tuple[str, str] = ("legitimate", "phishing")


class MetricsError(ValueError):
    """Raised when metric inputs fail validation."""


@dataclass
class EvaluationResult:
    """Structured binary-classification evaluation payload.

    Attributes:
        accuracy: Overall accuracy.
        precision: Precision for the positive (phishing) class.
        recall: Recall for the positive class.
        f1: F1-score for the positive class.
        roc_auc: ROC-AUC, or ``None`` when probabilities are unavailable.
        pr_auc: Average precision (PR-AUC), or ``None`` when unavailable.
        confusion_matrix: ``2 x 2`` NumPy array with label order ``[0, 1]``.
        classification_report: sklearn report dictionary (``output_dict=True``).
        n_samples: Number of evaluated samples.
        positive_label: Positive class id used for scalar metrics.
        threshold: Optional decision threshold associated with ``y_pred``.
    """

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    pr_auc: float | None
    confusion_matrix: np.ndarray
    classification_report: dict[str, Any]
    n_samples: int = 0
    positive_label: int = POSITIVE_LABEL
    threshold: float | None = None
    true_negative: int = 0
    false_positive: int = 0
    false_negative: int = 0
    true_positive: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary.

        The confusion matrix is converted to a nested list. NumPy scalars
        are cast to Python floats/ints.
        """
        payload = asdict(self)
        payload["confusion_matrix"] = self.confusion_matrix.tolist()
        payload["roc_auc"] = (
            None if self.roc_auc is None else float(self.roc_auc)
        )
        payload["pr_auc"] = None if self.pr_auc is None else float(self.pr_auc)
        return payload

    def to_flat_dict(
        self,
        *,
        model_name: str | None = None,
        split_name: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Flatten scalars into a CSV-friendly row.

        Args:
            model_name: Optional model identifier column.
            split_name: Optional split identifier column.
            extra: Optional additional columns.

        Returns:
            Flat dictionary of scalar metrics and confusion counts.
        """
        row: dict[str, Any] = {
            "n_samples": self.n_samples,
            "threshold": self.threshold,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "true_negative": self.true_negative,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "true_positive": self.true_positive,
        }
        if model_name is not None:
            row["model"] = model_name
        if split_name is not None:
            row["split"] = split_name
        if extra:
            row.update(dict(extra))
        return row


def _as_1d_array(values: ArrayLike | pd.Series, *, name: str) -> np.ndarray:
    """Convert array-like / Series input to a 1-D NumPy array."""
    if isinstance(values, pd.Series):
        array = values.to_numpy()
    else:
        array = np.asarray(values)
    if array.ndim == 0:
        raise MetricsError(f"'{name}' must be a 1-D sequence, got a scalar.")
    if array.ndim != 1:
        array = array.ravel()
    if array.size == 0:
        raise MetricsError(f"'{name}' is empty.")
    return array


def _validate_binary_labels(y: np.ndarray, *, name: str) -> None:
    """Ensure labels are a subset of ``{0, 1}``."""
    unique = set(np.unique(y).tolist())
    if not unique.issubset({0, 1}):
        raise MetricsError(
            f"'{name}' must contain only labels {{0, 1}}; got {sorted(unique)}"
        )


def _validate_inputs(
    y_true: ArrayLike | pd.Series,
    y_pred: ArrayLike | pd.Series,
    y_prob: ArrayLike | pd.Series | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Validate and normalise evaluation inputs.

    Returns:
        Tuple of ``(y_true, y_pred, y_prob_or_none)`` as 1-D arrays.

    Raises:
        MetricsError: On shape, emptiness, or label errors.
    """
    yt = _as_1d_array(y_true, name="y_true")
    yp = _as_1d_array(y_pred, name="y_pred")
    if yt.shape != yp.shape:
        raise MetricsError(
            f"y_true and y_pred length mismatch: {yt.shape[0]} vs {yp.shape[0]}"
        )

    _validate_binary_labels(yt, name="y_true")
    _validate_binary_labels(yp, name="y_pred")

    if y_prob is None:
        return yt, yp, None

    proba = _as_1d_array(y_prob, name="y_prob")
    if proba.shape != yt.shape:
        raise MetricsError(
            f"y_true and y_prob length mismatch: {yt.shape[0]} vs {proba.shape[0]}"
        )
    if not np.issubdtype(proba.dtype, np.number):
        raise MetricsError("y_prob must be numeric.")
    if np.any(np.isnan(proba)):
        raise MetricsError("y_prob contains NaN values.")
    return yt, yp, proba


def _compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return a ``2 x 2`` confusion matrix for labels ``[0, 1]``."""
    return confusion_matrix(y_true, y_pred, labels=list(_BINARY_LABELS))


def _compute_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Return sklearn classification report as a dictionary."""
    return classification_report(
        y_true,
        y_pred,
        labels=list(_BINARY_LABELS),
        target_names=list(_TARGET_NAMES),
        output_dict=True,
        zero_division=0,
    )


def _compute_probability_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    positive_label: int,
) -> tuple[float | None, float | None]:
    """Compute ROC-AUC and PR-AUC when both classes are present."""
    if len(np.unique(y_true)) < 2:
        logger.warning(
            "Only one class present in y_true; roc_auc and pr_auc set to None."
        )
        return None, None

    roc = float(roc_auc_score(y_true, y_prob))
    pr = float(average_precision_score(y_true, y_prob, pos_label=positive_label))
    return roc, pr


def evaluate_binary_classification(
    y_true: ArrayLike | pd.Series,
    y_pred: ArrayLike | pd.Series,
    y_prob: ArrayLike | pd.Series | None = None,
    *,
    y_proba: ArrayLike | pd.Series | None = None,
    positive_label: int = POSITIVE_LABEL,
    threshold: float | None = 0.5,
) -> EvaluationResult:
    """Evaluate a binary phishing classifier.

    Args:
        y_true: Ground-truth labels (``0`` / ``1``).
        y_pred: Predicted labels (``0`` / ``1``).
        y_prob: Optional positive-class probability scores.
        y_proba: Alias for ``y_prob`` (backward compatibility).
        positive_label: Positive class id (default ``1`` = phishing).
        threshold: Optional decision threshold recorded on the result
            (does not re-threshold ``y_pred``).

    Returns:
        ``EvaluationResult`` with scalar metrics, confusion matrix,
        and classification report. ``roc_auc`` / ``pr_auc`` are ``None``
        when probabilities are not provided.

    Raises:
        MetricsError: If inputs are empty, mis-shaped, or invalid.
        ValueError: If both ``y_prob`` and ``y_proba`` are provided and differ.
    """
    if y_prob is not None and y_proba is not None:
        # Allow identical aliases; reject conflicting values.
        p1 = _as_1d_array(y_prob, name="y_prob")
        p2 = _as_1d_array(y_proba, name="y_proba")
        if p1.shape != p2.shape or not np.allclose(p1, p2, equal_nan=True):
            raise ValueError("y_prob and y_proba were both provided but differ.")
        prob_input: ArrayLike | pd.Series | None = y_prob
    elif y_proba is not None:
        prob_input = y_proba
    else:
        prob_input = y_prob

    yt, yp, proba = _validate_inputs(y_true, y_pred, prob_input)

    cm = _compute_confusion_matrix(yt, yp)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    accuracy = float(accuracy_score(yt, yp))
    precision = float(
        precision_score(yt, yp, pos_label=positive_label, zero_division=0)
    )
    recall = float(recall_score(yt, yp, pos_label=positive_label, zero_division=0))
    f1 = float(f1_score(yt, yp, pos_label=positive_label, zero_division=0))
    report = _compute_classification_report(yt, yp)

    if proba is None:
        roc_auc: float | None = None
        pr_auc: float | None = None
    else:
        roc_auc, pr_auc = _compute_probability_metrics(
            yt, proba, positive_label=positive_label
        )

    result = EvaluationResult(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=cm,
        classification_report=report,
        n_samples=int(yt.size),
        positive_label=int(positive_label),
        threshold=None if threshold is None else float(threshold),
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
        true_positive=tp,
    )

    logger.debug(
        "Evaluated %d samples | acc=%.4f f1=%.4f roc_auc=%s pr_auc=%s",
        result.n_samples,
        result.accuracy,
        result.f1,
        result.roc_auc,
        result.pr_auc,
    )
    return result


def metrics_to_flat_row(
    metrics: EvaluationResult | Mapping[str, Any],
    *,
    model_name: str,
    split_name: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten an ``EvaluationResult`` (or legacy dict) into a CSV row.

    Args:
        metrics: ``EvaluationResult`` or mapping from ``to_dict()``.
        model_name: Model identifier.
        split_name: Split identifier.
        extra: Optional additional columns.

    Returns:
        Flat dictionary suitable for ``pandas.DataFrame`` construction.
    """
    if isinstance(metrics, EvaluationResult):
        return metrics.to_flat_dict(
            model_name=model_name,
            split_name=split_name,
            extra=extra,
        )

    # Legacy dict support (e.g. persisted JSON round-trips).
    cm = metrics.get("confusion_matrix")
    if isinstance(cm, dict):
        tn = cm.get("true_negative")
        fp = cm.get("false_positive")
        fn = cm.get("false_negative")
        tp = cm.get("true_positive")
    else:
        tn = metrics.get("true_negative")
        fp = metrics.get("false_positive")
        fn = metrics.get("false_negative")
        tp = metrics.get("true_positive")

    row: dict[str, Any] = {
        "model": model_name,
        "split": split_name,
        "n_samples": metrics.get("n_samples"),
        "threshold": metrics.get("threshold"),
        "accuracy": metrics.get("accuracy"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
    }
    if extra:
        row.update(dict(extra))
    return row


__all__ = [
    "EvaluationResult",
    "MetricsError",
    "evaluate_binary_classification",
    "metrics_to_flat_row",
]
