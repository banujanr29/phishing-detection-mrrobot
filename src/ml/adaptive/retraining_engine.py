"""Candidate-model training for adaptive updates.

Retrains from scratch on the union of the original training set and verified
adaptive samples. Evaluation uses the validation split only. Deployment,
comparison, and versioning are intentionally out of scope.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, Mapping, Sequence, TypedDict

import pandas as pd
from sklearn.base import BaseEstimator

from src.ml.baselines import create_lightgbm
from src.ml.constants import MODEL_FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN
from src.ml.train_eval import evaluate_split, train_model

logger = logging.getLogger(__name__)

# Champion LightGBM hyperparameters from Notebook 07 (validation-selected).
_DEFAULT_LIGHTGBM_PARAMS: dict[str, Any] = {
    "subsample_freq": 1,
    "subsample": 0.9,
    "reg_lambda": 0.0,
    "num_leaves": 15,
    "n_estimators": 100,
    "min_child_samples": 20,
    "learning_rate": 0.2,
    "colsample_bytree": 0.7,
}

BaseModelTrainer = Callable[[pd.DataFrame, pd.Series], BaseEstimator]


class CandidateMetrics(TypedDict):
    """Validation metrics for a candidate adaptive model."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None


class CandidateTrainingResult(TypedDict):
    """Artefact returned by ``RetrainingEngine.train_candidate_model``."""

    candidate_model: BaseEstimator
    metrics: CandidateMetrics
    training_size: int
    adaptive_sample_count: int


class RetrainingEngine:
    """Train candidate models from original plus verified adaptive data.

    Training is always from scratch on the combined frame. Incremental
    learning and model promotion are not performed here.
    """

    def __init__(
        self,
        base_model_trainer: BaseModelTrainer | None = None,
        *,
        lightgbm_params: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialise the retraining engine.

        Args:
            base_model_trainer: Optional callable ``(X_train, y_train) -> fitted
                model``. When omitted, the project LightGBM champion recipe is
                used via ``create_lightgbm`` and ``train_model``.
            lightgbm_params: Optional hyperparameter overrides for the default
                LightGBM trainer. Ignored when ``base_model_trainer`` is set.
        """
        self._lightgbm_params = dict(lightgbm_params or _DEFAULT_LIGHTGBM_PARAMS)
        self.base_model_trainer = base_model_trainer or self._default_lightgbm_trainer

    def train_candidate_model(
        self,
        original_training_df: pd.DataFrame,
        adaptive_dataset_df: pd.DataFrame,
        validation_df: pd.DataFrame,
        feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> CandidateTrainingResult:
        """Fit a candidate model on original + adaptive data and score validation.

        Args:
            original_training_df: Static baseline training frame.
            adaptive_dataset_df: Verified adaptive samples (may be empty).
            validation_df: Hold-out validation frame used only for evaluation.
            feature_columns: Ordered model feature names.
            target_column: Label column name.

        Returns:
            Mapping with ``candidate_model``, validation ``metrics``,
            ``training_size``, and ``adaptive_sample_count``.

        Raises:
            ValueError: If required columns are missing or training data is empty.
        """
        features = tuple(feature_columns)
        if not features:
            raise ValueError("feature_columns must contain at least one feature.")

        original = self._prepare_frame(
            original_training_df,
            feature_columns=features,
            target_column=target_column,
            frame_name="original_training_df",
        )
        adaptive = self._prepare_frame(
            adaptive_dataset_df,
            feature_columns=features,
            target_column=target_column,
            frame_name="adaptive_dataset_df",
            allow_empty=True,
        )
        validation = self._prepare_frame(
            validation_df,
            feature_columns=features,
            target_column=target_column,
            frame_name="validation_df",
        )

        if original.empty and adaptive.empty:
            raise ValueError(
                "Combined training data is empty; provide original and/or "
                "adaptive samples."
            )

        combined = pd.concat([original, adaptive], ignore_index=True)
        x_train = combined.loc[:, list(features)]
        y_train = combined[target_column].astype(int)
        x_val = validation.loc[:, list(features)]
        y_val = validation[target_column].astype(int)

        logger.info(
            "Training candidate | original=%d | adaptive=%d | combined=%d | val=%d",
            len(original),
            len(adaptive),
            len(combined),
            len(validation),
        )
        candidate_model = self.base_model_trainer(x_train, y_train)
        evaluation, _, _, _ = evaluate_split(
            candidate_model,
            x_val,
            y_val,
            split_name="validation",
        )

        return {
            "candidate_model": candidate_model,
            "metrics": {
                "accuracy": float(evaluation.accuracy),
                "precision": float(evaluation.precision),
                "recall": float(evaluation.recall),
                "f1_score": float(evaluation.f1),
                "roc_auc": (
                    None if evaluation.roc_auc is None else float(evaluation.roc_auc)
                ),
            },
            "training_size": int(len(combined)),
            "adaptive_sample_count": int(len(adaptive)),
        }

    def _default_lightgbm_trainer(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> BaseEstimator:
        """Train a fresh LightGBM classifier with champion hyperparameters."""
        estimator = create_lightgbm(
            random_state=RANDOM_STATE,
            **self._lightgbm_params,
        )
        fitted, _ = train_model(estimator, X_train, y_train)
        return fitted

    @staticmethod
    def _prepare_frame(
        frame: pd.DataFrame,
        *,
        feature_columns: Sequence[str],
        target_column: str,
        frame_name: str,
        allow_empty: bool = False,
    ) -> pd.DataFrame:
        """Validate and normalise a training/evaluation frame.

        Supports:
            * Flat frames with feature columns + target column.
            * Adaptive-style frames with a nested ``features`` mapping and
              either ``target_column`` or ``verified_label``.
        """
        if frame is None:
            raise ValueError(f"{frame_name} must be a pandas DataFrame.")

        if frame.empty:
            if allow_empty:
                columns = [*feature_columns, target_column]
                return pd.DataFrame(columns=columns)
            raise ValueError(f"{frame_name} must not be empty.")

        prepared = frame.copy()

        if not all(column in prepared.columns for column in feature_columns):
            if "features" not in prepared.columns:
                missing = [
                    column
                    for column in feature_columns
                    if column not in prepared.columns
                ]
                raise ValueError(
                    f"{frame_name} is missing required feature columns: {missing}."
                )
            expanded = pd.DataFrame(list(prepared["features"]))
            for column in feature_columns:
                if column not in expanded.columns:
                    raise ValueError(
                        f"{frame_name} nested features are missing '{column}'."
                    )
                prepared[column] = expanded[column].astype(float)

        if target_column not in prepared.columns:
            if "verified_label" in prepared.columns:
                prepared[target_column] = prepared["verified_label"]
            else:
                raise ValueError(
                    f"{frame_name} is missing target column '{target_column}'."
                )

        subset = prepared.loc[:, [*feature_columns, target_column]].copy()
        subset[target_column] = subset[target_column].astype(int)
        for column in feature_columns:
            subset[column] = subset[column].astype(float)

        invalid = ~subset[target_column].isin([0, 1])
        if bool(invalid.any()):
            raise ValueError(
                f"{frame_name} target values must be binary 0/1; "
                f"found invalid count={int(invalid.sum())}."
            )
        return subset.reset_index(drop=True)


__all__ = [
    "BaseModelTrainer",
    "CandidateMetrics",
    "CandidateTrainingResult",
    "RetrainingEngine",
]
