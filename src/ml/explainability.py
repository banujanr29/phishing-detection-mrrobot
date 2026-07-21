"""SHAP explainability helpers for Notebook 08.

Purpose
    Produce dissertation-quality SHAP figures for a frozen Tree / boosting
    champion (LightGBM). This module never trains models and never evaluates
    hold-out metrics.

Notes
    Full-test SHAP on ~100k rows is unnecessarily expensive. Callers should
    pass a stratified background/explanation sample (e.g. 1–2k rows).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.ml.constants import RANDOM_STATE
from src.ml.io import ModelBundle

logger = logging.getLogger(__name__)


class ExplainabilityError(RuntimeError):
    """Raised when SHAP explanation generation fails."""


@dataclass
class ShapExplanationArtefacts:
    """Container for SHAP values and generated figures."""

    feature_names: list[str]
    shap_values: np.ndarray
    X_explain: pd.DataFrame
    expected_value: float
    figures: dict[str, Figure]
    mean_abs_importance: pd.DataFrame


def _require_shap():
    try:
        import shap  # noqa: F401
    except ImportError as exc:  # pragma: no cover - env dependent
        raise ExplainabilityError(
            "Missing dependency 'shap'. Install with: pip install shap"
        ) from exc
    import shap

    return shap


def sample_frame_for_shap(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    n_samples: int = 1500,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Draw a stratified sample for SHAP and return aligned row indices.

    Returns:
        ``(X_sample, row_indices)`` where ``row_indices`` indexes the original
        ``X`` / prediction arrays (0-based positions after reset indexing).
    """
    if len(X) == 0:
        raise ExplainabilityError("Cannot sample an empty frame for SHAP.")

    work = X.copy()
    work["__label__"] = np.asarray(y).ravel()
    work["__row__"] = np.arange(len(work))

    if len(work) <= n_samples:
        rows = work["__row__"].to_numpy()
        return work.drop(columns=["__label__", "__row__"]).reset_index(drop=True), rows

    parts: list[pd.DataFrame] = []
    for _, group in work.groupby("__label__", sort=True):
        n_take = max(1, int(round(n_samples * (len(group) / len(work)))))
        n_take = min(n_take, len(group))
        parts.append(group.sample(n=n_take, random_state=random_state))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) > n_samples:
        sampled = sampled.sample(n=n_samples, random_state=random_state)
    rows = sampled["__row__"].to_numpy()
    X_sample = sampled.drop(columns=["__label__", "__row__"]).reset_index(drop=True)
    return X_sample, rows


def compute_tree_shap(
    bundle: ModelBundle,
    X_explain: pd.DataFrame,
) -> tuple[np.ndarray, float, list[str]]:
    """Compute TreeSHAP values for a tree/boosting model bundle.

    Returns:
        (shap_values_positive_class, expected_value, feature_names)
    """
    shap = _require_shap()
    feature_names = list(bundle.feature_columns)
    missing = [c for c in feature_names if c not in X_explain.columns]
    if missing:
        raise ExplainabilityError(f"SHAP input missing features: {missing}")

    X = X_explain.loc[:, feature_names]
    X_model = bundle.transform(X)

    try:
        explainer = shap.TreeExplainer(bundle.model)
        raw = explainer.shap_values(X_model)
        expected = explainer.expected_value
    except Exception as exc:  # noqa: BLE001
        raise ExplainabilityError(f"TreeExplainer failed: {exc}") from exc

    # LightGBM / sklearn may return list [class0, class1] or 2D array.
    if isinstance(raw, list):
        if len(raw) < 2:
            raise ExplainabilityError("Unexpected SHAP list payload for binary model.")
        shap_pos = np.asarray(raw[1], dtype=float)
        if isinstance(expected, (list, tuple, np.ndarray)):
            expected_value = float(np.asarray(expected).ravel()[-1])
        else:
            expected_value = float(expected)
    else:
        arr = np.asarray(raw, dtype=float)
        if arr.ndim == 3:
            # (n_samples, n_features, n_classes)
            shap_pos = arr[:, :, -1]
            expected_value = float(np.asarray(expected).ravel()[-1])
        elif arr.ndim == 2:
            shap_pos = arr
            expected_value = float(np.asarray(expected).ravel()[-1])
        else:
            raise ExplainabilityError(f"Unexpected SHAP array shape: {arr.shape}")

    if shap_pos.shape != (len(X), len(feature_names)):
        raise ExplainabilityError(
            f"SHAP shape {shap_pos.shape} incompatible with "
            f"({len(X)}, {len(feature_names)})."
        )
    logger.info(
        "Computed TreeSHAP | model=%s | n=%d | features=%d",
        bundle.model_name,
        len(X),
        len(feature_names),
    )
    return shap_pos, expected_value, feature_names


def _importance_frame(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    frame = pd.DataFrame(
        {
            "feature": list(feature_names),
            "mean_abs_shap": mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False, kind="mergesort")
    return frame.reset_index(drop=True)


def plot_shap_summary(
    shap_values: np.ndarray,
    X_explain: pd.DataFrame,
    feature_names: Sequence[str],
    *,
    title: str = "SHAP Summary (Test Sample)",
) -> Figure:
    """Beeswarm-style SHAP summary plot."""
    shap = _require_shap()
    fig = plt.figure(figsize=(10.0, 7.5))
    shap.summary_plot(
        shap_values,
        X_explain.loc[:, list(feature_names)],
        feature_names=list(feature_names),
        show=False,
        max_display=min(18, len(feature_names)),
    )
    plt.title(title, fontsize=14, pad=12)
    plt.tight_layout()
    return fig


def plot_shap_bar(
    shap_values: np.ndarray,
    feature_names: Sequence[str],
    *,
    title: str = "SHAP Mean |Impact| (Feature Importance)",
) -> Figure:
    """Bar plot of mean absolute SHAP values."""
    shap = _require_shap()
    fig = plt.figure(figsize=(10.0, 7.0))
    shap.summary_plot(
        shap_values,
        feature_names=list(feature_names),
        plot_type="bar",
        show=False,
        max_display=min(18, len(feature_names)),
    )
    plt.title(title, fontsize=14, pad=12)
    plt.tight_layout()
    return fig


def plot_shap_waterfall(
    shap_values_row: np.ndarray,
    expected_value: float,
    feature_names: Sequence[str],
    feature_values: Sequence[Any],
    *,
    title: str,
) -> Figure:
    """Single-instance waterfall plot."""
    shap = _require_shap()
    explanation = shap.Explanation(
        values=np.asarray(shap_values_row, dtype=float),
        base_values=float(expected_value),
        data=np.asarray(feature_values),
        feature_names=list(feature_names),
    )
    fig = plt.figure(figsize=(10.0, 7.0))
    shap.plots.waterfall(explanation, max_display=min(14, len(feature_names)), show=False)
    plt.title(title, fontsize=13, pad=10)
    plt.tight_layout()
    return fig


def plot_shap_dependence(
    shap_values: np.ndarray,
    X_explain: pd.DataFrame,
    feature_names: Sequence[str],
    feature: str,
    *,
    title: str | None = None,
) -> Figure:
    """Dependence plot for one influential feature."""
    shap = _require_shap()
    if feature not in feature_names:
        raise ExplainabilityError(f"Unknown feature for dependence plot: {feature}")
    fig = plt.figure(figsize=(8.5, 6.0))
    shap.dependence_plot(
        feature,
        shap_values,
        X_explain.loc[:, list(feature_names)],
        feature_names=list(feature_names),
        show=False,
    )
    plt.title(title or f"SHAP Dependence — {feature}", fontsize=13, pad=10)
    plt.tight_layout()
    return fig


def build_shap_artefacts(
    bundle: ModelBundle,
    X_explain: pd.DataFrame,
    *,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    top_dependence_features: int = 2,
) -> ShapExplanationArtefacts:
    """Compute SHAP and build the standard Notebook 08 figure set.

    Representative waterfall indices are chosen from *this* explanation
    sample (correct high-confidence phishing / legitimate predictions).
    """
    shap_values, expected_value, feature_names = compute_tree_shap(bundle, X_explain)
    X_ordered = X_explain.loc[:, feature_names].reset_index(drop=True)
    importance = _importance_frame(shap_values, feature_names)

    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    pr = np.asarray(y_prob).ravel()
    if not (len(yt) == len(yp) == len(pr) == len(X_ordered)):
        raise ExplainabilityError(
            "y_true/y_pred/y_prob must align with X_explain for waterfall selection."
        )

    phishing = np.where((yt == 1) & (yp == 1))[0]
    legitimate = np.where((yt == 0) & (yp == 0))[0]
    if len(phishing) == 0 or len(legitimate) == 0:
        raise ExplainabilityError(
            "SHAP sample lacks correct phishing/legitimate predictions for waterfalls."
        )
    phishing_index = int(phishing[np.argmax(pr[phishing])])
    legitimate_index = int(legitimate[np.argmin(pr[legitimate])])

    figures: dict[str, Figure] = {
        "shap_summary": plot_shap_summary(shap_values, X_ordered, feature_names),
        "shap_bar": plot_shap_bar(shap_values, feature_names),
        "shap_waterfall_phishing": plot_shap_waterfall(
            shap_values[phishing_index],
            expected_value,
            feature_names,
            X_ordered.iloc[phishing_index].to_numpy(),
            title="SHAP Waterfall — representative phishing URL",
        ),
        "shap_waterfall_legitimate": plot_shap_waterfall(
            shap_values[legitimate_index],
            expected_value,
            feature_names,
            X_ordered.iloc[legitimate_index].to_numpy(),
            title="SHAP Waterfall — representative legitimate URL",
        ),
    }

    for feature in importance["feature"].head(top_dependence_features).tolist():
        key = f"shap_dependence_{feature}"
        figures[key] = plot_shap_dependence(
            shap_values,
            X_ordered,
            feature_names,
            feature,
        )

    return ShapExplanationArtefacts(
        feature_names=feature_names,
        shap_values=shap_values,
        X_explain=X_ordered,
        expected_value=expected_value,
        figures=figures,
        mean_abs_importance=importance,
    )


__all__ = [
    "ExplainabilityError",
    "ShapExplanationArtefacts",
    "build_shap_artefacts",
    "compute_tree_shap",
    "plot_shap_bar",
    "plot_shap_dependence",
    "plot_shap_summary",
    "plot_shap_waterfall",
    "sample_frame_for_shap",
]
