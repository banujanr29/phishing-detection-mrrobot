"""Reusable evaluation visualizations for the phishing ML pipeline.

Purpose
    Produce dissertation-quality Matplotlib figures for Notebooks 06–08
    and future reporting endpoints. This module never trains models,
    never computes metric tables (beyond labels needed for plot
    annotations), and never saves or displays figures.

Public functions return ``matplotlib.figure.Figure`` objects. Callers
must use ``io.save_figure`` or notebook display utilities.

Supported plots
    * ROC curve (single + multi-model comparison)
    * Precision–Recall curve (single + multi-model comparison)
    * Confusion matrix
"""

from __future__ import annotations

import logging
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    roc_auc_score,
)

from src.ml.constants import POSITIVE_LABEL

logger = logging.getLogger(__name__)

# Dissertation-oriented defaults (readable labels, not cramped).
_DEFAULT_FIGSIZE_CURVE: tuple[float, float] = (8.0, 6.5)
_DEFAULT_FIGSIZE_CM: tuple[float, float] = (7.0, 6.0)
_CLASS_NAMES: tuple[str, str] = ("Legitimate", "Phishing")


class VisualizationError(ValueError):
    """Raised when plot inputs fail validation."""


def _as_1d_array(values: ArrayLike | pd.Series, *, name: str) -> np.ndarray:
    """Convert array-like input to a 1-D NumPy array."""
    if isinstance(values, pd.Series):
        array = values.to_numpy()
    else:
        array = np.asarray(values)
    if array.ndim == 0:
        raise VisualizationError(f"'{name}' must be a 1-D sequence, got a scalar.")
    if array.ndim != 1:
        array = array.ravel()
    if array.size == 0:
        raise VisualizationError(f"'{name}' is empty.")
    return array


def _validate_labels_and_scores(
    y_true: ArrayLike | pd.Series,
    y_prob: ArrayLike | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate ground-truth labels and probability scores."""
    yt = _as_1d_array(y_true, name="y_true")
    yp = _as_1d_array(y_prob, name="y_prob")
    if yt.shape != yp.shape:
        raise VisualizationError(
            f"y_true and y_prob length mismatch: {yt.shape[0]} vs {yp.shape[0]}"
        )
    unique = set(np.unique(yt).tolist())
    if not unique.issubset({0, 1}):
        raise VisualizationError(
            f"y_true must contain only labels {{0, 1}}; got {sorted(unique)}"
        )
    if not np.issubdtype(yp.dtype, np.number):
        raise VisualizationError("y_prob must be numeric.")
    if np.any(np.isnan(yp)):
        raise VisualizationError("y_prob contains NaN values.")
    if len(unique) < 2:
        raise VisualizationError(
            "y_true contains only one class; ROC/PR curves require both classes."
        )
    return yt, yp


def _validate_labels_and_predictions(
    y_true: ArrayLike | pd.Series,
    y_pred: ArrayLike | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate ground-truth and predicted labels."""
    yt = _as_1d_array(y_true, name="y_true")
    yp = _as_1d_array(y_pred, name="y_pred")
    if yt.shape != yp.shape:
        raise VisualizationError(
            f"y_true and y_pred length mismatch: {yt.shape[0]} vs {yp.shape[0]}"
        )
    for name, arr in (("y_true", yt), ("y_pred", yp)):
        unique = set(np.unique(arr).tolist())
        if not unique.issubset({0, 1}):
            raise VisualizationError(
                f"{name} must contain only labels {{0, 1}}; got {sorted(unique)}"
            )
    return yt, yp


def _resolve_prob_argument(
    y_prob: ArrayLike | pd.Series | None,
    y_proba: ArrayLike | pd.Series | None,
) -> ArrayLike | pd.Series:
    """Accept ``y_prob`` or legacy ``y_proba`` alias."""
    if y_prob is not None and y_proba is not None:
        p1 = _as_1d_array(y_prob, name="y_prob")
        p2 = _as_1d_array(y_proba, name="y_proba")
        if p1.shape != p2.shape or not np.allclose(p1, p2, equal_nan=True):
            raise VisualizationError("y_prob and y_proba were both provided but differ.")
        return y_prob
    if y_prob is not None:
        return y_prob
    if y_proba is not None:
        return y_proba
    raise VisualizationError("Probability scores are required (pass y_prob).")


def _style_axes(ax: Axes, *, title: str, xlabel: str, ylabel: str) -> None:
    """Apply shared dissertation-oriented axis styling."""
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)


def _new_figure(figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    """Create a figure/axes pair without displaying it."""
    return plt.subplots(figsize=figsize)


def plot_roc_curve(
    y_true: ArrayLike | pd.Series,
    y_prob: ArrayLike | pd.Series | None = None,
    model_name: str = "model",
    *,
    y_proba: ArrayLike | pd.Series | None = None,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE_CURVE,
) -> Figure:
    """Plot a ROC curve with AUC annotation and chance baseline.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Positive-class probability scores.
        model_name: Model label used in the title and legend.
        y_proba: Alias for ``y_prob`` (backward compatibility).
        figsize: Figure size in inches.

    Returns:
        Matplotlib ``Figure`` (not shown, not saved).

    Raises:
        VisualizationError: If inputs are invalid.
    """
    scores = _resolve_prob_argument(y_prob, y_proba)
    yt, yp = _validate_labels_and_scores(y_true, scores)
    auc = float(roc_auc_score(yt, yp))

    fig, ax = _new_figure(figsize)
    RocCurveDisplay.from_predictions(
        yt,
        yp,
        name=f"{model_name} (AUC = {auc:.4f})",
        ax=ax,
    )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#666666",
        linewidth=1.2,
        label="Chance",
    )
    _style_axes(
        ax,
        title=f"ROC Curve — {model_name}",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
    )
    ax.legend(loc="lower right", fontsize=10, frameon=True)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    logger.debug("Created ROC figure for '%s' (AUC=%.4f)", model_name, auc)
    return fig


def plot_precision_recall_curve(
    y_true: ArrayLike | pd.Series,
    y_prob: ArrayLike | pd.Series | None = None,
    model_name: str = "model",
    *,
    y_proba: ArrayLike | pd.Series | None = None,
    positive_label: int = POSITIVE_LABEL,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE_CURVE,
) -> Figure:
    """Plot a precision–recall curve with Average Precision annotation.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Positive-class probability scores.
        model_name: Model label used in the title and legend.
        y_proba: Alias for ``y_prob`` (backward compatibility).
        positive_label: Positive class id for Average Precision.
        figsize: Figure size in inches.

    Returns:
        Matplotlib ``Figure`` (not shown, not saved).

    Raises:
        VisualizationError: If inputs are invalid.
    """
    scores = _resolve_prob_argument(y_prob, y_proba)
    yt, yp = _validate_labels_and_scores(y_true, scores)
    ap = float(average_precision_score(yt, yp, pos_label=positive_label))
    prevalence = float(np.mean(yt == positive_label))

    fig, ax = _new_figure(figsize)
    PrecisionRecallDisplay.from_predictions(
        yt,
        yp,
        name=f"{model_name} (AP = {ap:.4f})",
        ax=ax,
        pos_label=positive_label,
    )
    ax.axhline(
        prevalence,
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        label=f"Prevalence ({prevalence:.3f})",
    )
    _style_axes(
        ax,
        title=f"Precision–Recall Curve — {model_name}",
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.legend(loc="best", fontsize=10, frameon=True)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    logger.debug("Created PR figure for '%s' (AP=%.4f)", model_name, ap)
    return fig


def plot_confusion_matrix(
    y_true: ArrayLike | pd.Series,
    y_pred: ArrayLike | pd.Series,
    model_name: str = "model",
    *,
    class_names: Sequence[str] = _CLASS_NAMES,
    normalize: str | None = None,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE_CM,
) -> Figure:
    """Plot a readable confusion matrix with class axis labels.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        model_name: Model label used in the title.
        class_names: Display labels for classes ``0`` and ``1``.
        normalize: Optional sklearn normalisation (``true``/``pred``/``all``).
        figsize: Figure size in inches.

    Returns:
        Matplotlib ``Figure`` (not shown, not saved).

    Raises:
        VisualizationError: If inputs are invalid.
    """
    if len(class_names) != 2:
        raise VisualizationError("class_names must contain exactly two labels.")
    if normalize is not None and normalize not in {"true", "pred", "all"}:
        raise VisualizationError(
            "normalize must be one of {'true', 'pred', 'all'} or None."
        )

    yt, yp = _validate_labels_and_predictions(y_true, y_pred)

    fig, ax = _new_figure(figsize)
    ConfusionMatrixDisplay.from_predictions(
        yt,
        yp,
        labels=[0, 1],
        display_labels=list(class_names),
        normalize=normalize,
        cmap="Blues",
        ax=ax,
        colorbar=True,
        values_format=".2f" if normalize else "d",
    )
    title = f"Confusion Matrix — {model_name}"
    if normalize:
        title = f"{title} (normalize={normalize})"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    fig.tight_layout()
    logger.debug("Created confusion-matrix figure for '%s'", model_name)
    return fig


def plot_roc_curves_comparison(
    curves: Sequence[tuple[str, ArrayLike | pd.Series, ArrayLike | pd.Series]],
    *,
    title: str = "ROC Curve Comparison",
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE_CURVE,
) -> Figure:
    """Overlay ROC curves for multiple models on one figure.

    Args:
        curves: Sequence of ``(model_name, y_true, y_prob)`` tuples.
        title: Figure title.
        figsize: Figure size in inches.

    Returns:
        Matplotlib ``Figure`` (not shown, not saved).

    Raises:
        VisualizationError: If ``curves`` is empty or any series is invalid.
    """
    if not curves:
        raise VisualizationError("curves must contain at least one (name, y_true, y_prob).")

    fig, ax = _new_figure(figsize)
    for name, y_true, y_prob in curves:
        yt, yp = _validate_labels_and_scores(y_true, y_prob)
        auc = float(roc_auc_score(yt, yp))
        RocCurveDisplay.from_predictions(
            yt,
            yp,
            name=f"{name} (AUC = {auc:.4f})",
            ax=ax,
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#666666",
        linewidth=1.2,
        label="Chance",
    )
    _style_axes(
        ax,
        title=title,
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
    )
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    logger.debug("Created ROC comparison figure with %d curves", len(curves))
    return fig


def plot_pr_curves_comparison(
    curves: Sequence[tuple[str, ArrayLike | pd.Series, ArrayLike | pd.Series]],
    *,
    title: str = "Precision–Recall Curve Comparison",
    positive_label: int = POSITIVE_LABEL,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE_CURVE,
) -> Figure:
    """Overlay precision–recall curves for multiple models on one figure.

    Args:
        curves: Sequence of ``(model_name, y_true, y_prob)`` tuples.
        title: Figure title.
        positive_label: Positive class id for Average Precision.
        figsize: Figure size in inches.

    Returns:
        Matplotlib ``Figure`` (not shown, not saved).

    Raises:
        VisualizationError: If ``curves`` is empty or any series is invalid.
    """
    if not curves:
        raise VisualizationError("curves must contain at least one (name, y_true, y_prob).")

    fig, ax = _new_figure(figsize)
    for name, y_true, y_prob in curves:
        yt, yp = _validate_labels_and_scores(y_true, y_prob)
        ap = float(average_precision_score(yt, yp, pos_label=positive_label))
        PrecisionRecallDisplay.from_predictions(
            yt,
            yp,
            name=f"{name} (AP = {ap:.4f})",
            ax=ax,
            pos_label=positive_label,
        )

    _style_axes(
        ax,
        title=title,
        xlabel="Recall",
        ylabel="Precision",
    )
    ax.legend(loc="best", fontsize=9, frameon=True)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    fig.tight_layout()
    logger.debug("Created PR comparison figure with %d curves", len(curves))
    return fig


__all__ = [
    "VisualizationError",
    "plot_confusion_matrix",
    "plot_pr_curves_comparison",
    "plot_precision_recall_curve",
    "plot_roc_curve",
    "plot_roc_curves_comparison",
]
