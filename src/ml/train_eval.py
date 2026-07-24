"""Train models and coordinate evaluation for the URL ML pipeline.

Purpose
    Provide a reusable train → predict → evaluate loop for Notebooks
    06–09 and for FastAPI model packaging. Metric *definitions* live in
    ``metrics.py``; this module only calls them.

Scaling policy
    * Logistic Regression and MLP: fit ``StandardScaler`` on training
      features only, then transform validation and test copies.
    * Tree / boosting models: never scaled (``scaler is None``).
    * Original dataset DataFrames are never mutated.
    * The fitted scaler is stored on ``ModelRunResult.scaler`` (not as a
      sklearn ``Pipeline``) so FastAPI can persist model and scaler together.

Evaluation policy
    * ``run_model`` evaluates the **validation** split by default.
    * The test split is scored only when explicitly requested
      (reserved for Notebook 08 final evaluation).

Public entry point
    ``run_model(model_name, model, dataset) -> ModelRunResult``
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.preprocessing import StandardScaler

from src.ml.baselines import requires_scaling
from src.ml.constants import POSITIVE_LABEL
from src.ml.data import MlDatasetBundle
from src.ml.metrics import EvaluationResult, evaluate_binary_classification, metrics_to_flat_row

logger = logging.getLogger(__name__)

SplitName = Literal["validation", "test"]


class TrainEvalError(RuntimeError):
    """Raised when training, scaling, or prediction fails."""


@dataclass
class ModelRunResult:
    """Artefact produced by a single train-and-evaluate run.

    Attributes:
        model_name: Human-readable model name (registry display name).
        trained_model: Fitted estimator (never includes the scaler).
        scaler: Fitted ``StandardScaler`` or ``None`` when unused.
        training_time: Wall-clock training seconds.
        prediction_time: Per-split prediction seconds (``validation``, ``test``).
        metrics: Per-split ``EvaluationResult`` objects from ``metrics.py``.
        predictions: Per-split predicted labels.
        probabilities: Per-split positive-class probabilities (or ``None``).
        evaluate_splits: Splits that were actually scored for this run.
        feature_columns: Ordered feature names used for training.
        development_mode: Whether the dataset bundle used train subsampling.
        random_state: Dataset / experiment seed recorded for provenance.
        n_train_samples: Number of training rows used to fit the model.
    """

    model_name: str
    trained_model: BaseEstimator
    scaler: StandardScaler | None
    training_time: float
    prediction_time: dict[str, float] = field(default_factory=dict)
    metrics: dict[str, EvaluationResult] = field(default_factory=dict)
    predictions: dict[str, np.ndarray] = field(default_factory=dict)
    probabilities: dict[str, np.ndarray | None] = field(default_factory=dict)
    evaluate_splits: tuple[str, ...] = field(default_factory=tuple)
    feature_columns: tuple[str, ...] = field(default_factory=tuple)
    development_mode: bool = False
    random_state: int | None = None
    n_train_samples: int = 0

    @property
    def uses_scaling(self) -> bool:
        """Return ``True`` when a fitted scaler is attached."""
        return self.scaler is not None

    def metrics_rows(self) -> list[dict[str, Any]]:
        """Flatten per-split metrics into CSV-friendly rows."""
        rows: list[dict[str, Any]] = []
        for split_name, split_metrics in self.metrics.items():
            rows.append(
                metrics_to_flat_row(
                    split_metrics,
                    model_name=self.model_name,
                    split_name=split_name,
                    extra={
                        "uses_scaling": self.uses_scaling,
                        "training_time": self.training_time,
                        "prediction_time": self.prediction_time.get(split_name),
                    },
                )
            )
        return rows

    def to_summary_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary (excludes large prediction arrays)."""
        return {
            "model_name": self.model_name,
            "uses_scaling": self.uses_scaling,
            "training_time": self.training_time,
            "prediction_time": dict(self.prediction_time),
            "evaluate_splits": list(self.evaluate_splits),
            "feature_columns": list(self.feature_columns),
            "development_mode": self.development_mode,
            "random_state": self.random_state,
            "n_train_samples": self.n_train_samples,
            "n_features": len(self.feature_columns),
            "metrics": {
                name: result.to_dict() for name, result in self.metrics.items()
            },
        }

    def transform_features(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Apply the fitted scaler when present (FastAPI / inference helper).

        Args:
            X: Feature matrix with the same columns as training.

        Returns:
            NumPy array ready for ``trained_model.predict``.

        Raises:
            TrainEvalError: If a scaler is required but missing/unfitted.
        """
        values = _as_feature_array(X)
        if self.scaler is None:
            return values
        try:
            return self.scaler.transform(values)
        except Exception as exc:  # noqa: BLE001
            raise TrainEvalError(
                f"Failed to transform features with scaler for '{self.model_name}': {exc}"
            ) from exc


def _as_feature_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Convert a feature matrix to a float NumPy array without mutating input."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=float, copy=True)
    return np.asarray(X, dtype=float).copy()


def _fit_scaler(
    X_train: pd.DataFrame | np.ndarray,
) -> tuple[StandardScaler, np.ndarray]:
    """Fit a ``StandardScaler`` on training features only.

    Args:
        X_train: Training feature matrix.

    Returns:
        Fitted scaler and the scaled training matrix.
    """
    scaler = StandardScaler()
    X_train_arr = _as_feature_array(X_train)
    X_train_scaled = scaler.fit_transform(X_train_arr)
    logger.info(
        "Fitted StandardScaler on training features only (n=%d, d=%d).",
        X_train_scaled.shape[0],
        X_train_scaled.shape[1],
    )
    return scaler, X_train_scaled


def _transform_with_scaler(
    scaler: StandardScaler,
    X: pd.DataFrame | np.ndarray,
    *,
    split_name: str,
) -> np.ndarray:
    """Transform a split with an already-fitted scaler."""
    try:
        transformed = scaler.transform(_as_feature_array(X))
    except Exception as exc:  # noqa: BLE001
        raise TrainEvalError(
            f"Scaler transform failed for split '{split_name}': {exc}"
        ) from exc
    return transformed


def _prepare_feature_matrices(
    model_name: str,
    dataset: MlDatasetBundle,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler | None]:
    """Build train/validation/test matrices according to the scaling policy.

    Original frames on ``dataset`` are never modified.

    Args:
        model_name: Registry display or machine name.
        dataset: Loaded ML bundle.

    Returns:
        ``(X_train, X_validation, X_test, scaler_or_none)``.
    """
    needs_scaling = requires_scaling(model_name)
    if needs_scaling:
        scaler, X_train = _fit_scaler(dataset.X_train)
        X_validation = _transform_with_scaler(
            scaler, dataset.X_validation, split_name="validation"
        )
        X_test = _transform_with_scaler(scaler, dataset.X_test, split_name="test")
        logger.info("Scaling enabled for '%s'.", model_name)
        return X_train, X_validation, X_test, scaler

    logger.info("Scaling disabled for '%s' (tree/boosting path).", model_name)
    return (
        _as_feature_array(dataset.X_train),
        _as_feature_array(dataset.X_validation),
        _as_feature_array(dataset.X_test),
        None,
    )


def train_model(
    model: BaseEstimator,
    X_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    *,
    sample_weight: np.ndarray | pd.Series | None = None,
) -> tuple[BaseEstimator, float]:
    """Fit a cloned estimator and measure training time.

    Args:
        model: Unfitted estimator instance.
        X_train: Training features (already scaled when required).
        y_train: Training labels.
        sample_weight: Optional per-row weights (e.g. Experiment C PPAW).
            When ``None``, behaviour is identical to the unweighted path.

    Returns:
        ``(fitted_model, training_seconds)``.

    Raises:
        TrainEvalError: If fitting fails.
    """
    estimator = clone(model)
    y = np.asarray(y_train).ravel()
    logger.info(
        "Training %s on %d samples × %d features…",
        type(estimator).__name__,
        len(y),
        np.asarray(X_train).shape[1],
    )
    start = time.perf_counter()
    try:
        if sample_weight is None:
            estimator.fit(X_train, y)
        else:
            weights = np.asarray(sample_weight, dtype=float).ravel()
            if weights.shape[0] != y.shape[0]:
                raise TrainEvalError(
                    "sample_weight length "
                    f"{weights.shape[0]} does not match y length {y.shape[0]}."
                )
            estimator.fit(X_train, y, sample_weight=weights)
    except TrainEvalError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TrainEvalError(
            f"Training failed for {type(model).__name__}: {exc}"
        ) from exc
    training_time = time.perf_counter() - start
    logger.info("Training finished in %.4f s.", training_time)
    return estimator, training_time


def predict_model(
    model: BaseEstimator,
    X: pd.DataFrame | np.ndarray,
    *,
    positive_index: int = 1,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Generate labels and optional probabilities with timing.

    Args:
        model: Fitted estimator.
        X: Feature matrix (scaled when the training path used a scaler).
        positive_index: Column of the positive class in ``predict_proba``.

    Returns:
        ``(y_pred, y_proba_or_none, prediction_seconds)``.

    Raises:
        TrainEvalError: If prediction fails or probability shape is invalid.
    """
    start = time.perf_counter()
    try:
        y_pred = np.asarray(model.predict(X)).ravel()
    except Exception as exc:  # noqa: BLE001
        raise TrainEvalError(
            f"predict() failed for {type(model).__name__}: {exc}"
        ) from exc

    y_proba: np.ndarray | None = None
    if hasattr(model, "predict_proba"):
        try:
            proba = np.asarray(model.predict_proba(X))
        except Exception as exc:  # noqa: BLE001
            raise TrainEvalError(
                f"predict_proba() failed for {type(model).__name__}: {exc}"
            ) from exc
        if proba.ndim != 2 or proba.shape[1] <= positive_index:
            raise TrainEvalError(
                f"Unexpected predict_proba shape {proba.shape} for "
                f"positive_index={positive_index}."
            )
        y_proba = proba[:, positive_index]

    prediction_time = time.perf_counter() - start
    return y_pred, y_proba, prediction_time


def evaluate_split(
    model: BaseEstimator,
    X: pd.DataFrame | np.ndarray,
    y_true: pd.Series | np.ndarray,
    *,
    split_name: str,
    threshold: float = 0.5,
    positive_label: int = POSITIVE_LABEL,
) -> tuple[EvaluationResult, np.ndarray, np.ndarray | None, float]:
    """Predict and evaluate one split via ``metrics.py``.

    Args:
        model: Fitted estimator.
        X: Features for the split.
        y_true: Ground-truth labels.
        split_name: ``validation`` or ``test``.
        threshold: Decision threshold applied when probabilities exist.
        positive_label: Positive class id.

    Returns:
        ``(evaluation_result, y_pred, y_proba, prediction_seconds)``.
    """
    y_pred_raw, y_proba, prediction_time = predict_model(model, X)

    if y_proba is not None:
        y_pred = (y_proba >= threshold).astype(int)
    else:
        y_pred = y_pred_raw.astype(int)

    metrics = evaluate_binary_classification(
        y_true,
        y_pred,
        y_prob=y_proba,
        positive_label=positive_label,
        threshold=threshold,
    )
    logger.info(
        "Evaluated '%s' | acc=%.4f f1=%.4f pr_auc=%s (%.4f s)",
        split_name,
        metrics.accuracy,
        metrics.f1,
        metrics.pr_auc,
        prediction_time,
    )
    return metrics, y_pred, y_proba, prediction_time


def run_model(
    model_name: str,
    model: BaseEstimator,
    dataset: MlDatasetBundle,
    *,
    threshold: float = 0.5,
    evaluate_splits: tuple[SplitName, ...] = ("validation",),
) -> ModelRunResult:
    """Train one model and evaluate it (validation by default).

    This is the primary public API for Notebook 06+.

    Args:
        model_name: Display or machine-readable baseline name (used for
            scaling policy lookup via ``baselines.requires_scaling``).
        model: Unfitted model instance from ``baselines.get_baseline_models``
            or a Notebook 07 candidate.
        dataset: Prepared ``MlDatasetBundle`` from ``data.load_ml_datasets``.
        threshold: Probability threshold for positive predictions.
        evaluate_splits: Held-out splits to score. Defaults to
            ``(\"validation\",)`` only. Pass ``(\"validation\", \"test\")``
            or ``(\"test\",)`` when explicitly required (e.g. Notebook 08).

    Returns:
        ``ModelRunResult`` containing the fitted model, optional scaler,
        timings, metrics, predictions, and probabilities.

    Raises:
        TrainEvalError: On training / prediction failures.
        KeyError: If ``model_name`` is not recognised by the baseline registry.
        ValueError: If an unknown split name is requested.
    """
    known_splits: dict[str, tuple[pd.DataFrame, pd.Series]] = {
        "validation": (dataset.X_validation, dataset.y_validation),
        "test": (dataset.X_test, dataset.y_test),
    }
    for split in evaluate_splits:
        if split not in known_splits:
            raise ValueError(
                f"Unsupported evaluate split '{split}'. Expected one of "
                f"{sorted(known_splits)}."
            )

    X_train, X_validation, X_test, scaler = _prepare_feature_matrices(
        model_name, dataset
    )
    prepared = {
        "validation": X_validation,
        "test": X_test,
    }

    trained_model, training_time = train_model(model, X_train, dataset.y_train)

    result = ModelRunResult(
        model_name=model_name,
        trained_model=trained_model,
        scaler=scaler,
        training_time=training_time,
        evaluate_splits=tuple(evaluate_splits),
        feature_columns=tuple(dataset.feature_columns),
        development_mode=dataset.development_mode,
        random_state=dataset.random_state,
        n_train_samples=int(len(dataset.y_train)),
    )

    for split_name in evaluate_splits:
        _, y_true = known_splits[split_name]
        metrics, y_pred, y_proba, pred_time = evaluate_split(
            trained_model,
            prepared[split_name],
            y_true,
            split_name=split_name,
            threshold=threshold,
        )
        result.metrics[split_name] = metrics
        result.predictions[split_name] = y_pred
        result.probabilities[split_name] = y_proba
        result.prediction_time[split_name] = pred_time

    logger.info(
        "run_model complete | model=%s | train=%.4fs | scaling=%s | splits=%s",
        model_name,
        training_time,
        scaler is not None,
        list(evaluate_splits),
    )
    return result


def run_baselines(
    models: Mapping[str, BaseEstimator],
    dataset: MlDatasetBundle,
    *,
    threshold: float = 0.5,
    evaluate_splits: tuple[SplitName, ...] = ("validation",),
) -> list[ModelRunResult]:
    """Run ``run_model`` for every entry in a baseline registry mapping.

    Args:
        models: Mapping from display name → unfitted estimator
            (e.g. ``get_baseline_models()``).
        dataset: Prepared dataset bundle.
        threshold: Shared decision threshold.
        evaluate_splits: Forwarded to ``run_model`` (default validation only).

    Returns:
        List of ``ModelRunResult`` in registry order.
    """
    results: list[ModelRunResult] = []
    for name, model in models.items():
        logger.info("=== Baseline run: %s ===", name)
        results.append(
            run_model(
                name,
                model,
                dataset,
                threshold=threshold,
                evaluate_splits=evaluate_splits,
            )
        )
    return results


def results_to_metrics_frame(results: list[ModelRunResult]) -> pd.DataFrame:
    """Stack flat metric rows from multiple ``ModelRunResult`` objects."""
    rows: list[dict[str, Any]] = []
    for result in results:
        rows.extend(result.metrics_rows())
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def result_summaries(results: list[ModelRunResult]) -> list[dict[str, Any]]:
    """Return JSON-serialisable summaries for a list of runs."""
    return [result.to_summary_dict() for result in results]


__all__ = [
    "ModelRunResult",
    "SplitName",
    "TrainEvalError",
    "evaluate_split",
    "predict_model",
    "result_summaries",
    "results_to_metrics_frame",
    "run_baselines",
    "run_model",
    "train_model",
]
