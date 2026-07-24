"""Candidate-model training for adaptive updates.

Retrains from scratch on the union of the original training set and verified
adaptive samples. Evaluation uses the validation split only. Deployment,
comparison, and versioning are intentionally out of scope.

Research protocol (frozen for Notebook 09)
-----------------------------------------
* Model family: **XGBoost** — same family as the official NB07 / FE v2 champion.
* Default hyperparameters: NB07 validation-selected champion recipe.
* Training corpus: original training dataset ∪ entire adaptive dataset
  (membership unchanged; Experiment C may reweight rows via PPAW).
* Adaptive learning must not silently switch to LightGBM or another family.

Experiment C (PPAW)
-------------------
Authority: ``docs/Experiment_C_PPAW_Mathematical_Design.md``.
When ``ENABLE_PPAW`` is True, the only training change is the
``sample_weight`` vector passed into XGBoost ``fit``. Features, labels,
membership, evaluation, and promotion remain unchanged.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from typing import Any, Mapping, Sequence, TypedDict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from src.ml.adaptive.config import (
    ENABLE_PPAW,
    PPAW_MIN_ADAPTIVE_ROWS,
    PPAW_TARGET_ADAPTIVE_SHARE,
    PPAW_TARGET_PRIOR,
    PPAW_WEIGHT_DYNAMISM_CAP,
)
from src.ml.adaptive.ppaw import (
    PPAWDiagnostics,
    compute_ppaw_sample_weights,
    ppaw_diagnostics_as_dict,
)
from src.ml.baselines import create_xgboost
from src.ml.constants import (
    CHAMPION_MODEL_NAME,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.ml.train_eval import evaluate_split, train_model

logger = logging.getLogger(__name__)

# Official FE v2 / Notebook 07 XGBoost champion hyperparameters (validation-selected).
_DEFAULT_XGBOOST_PARAMS: dict[str, Any] = {
    "subsample": 1.0,
    "reg_lambda": 1.0,
    "n_estimators": 300,
    "min_child_weight": 5,
    "max_depth": 6,
    "learning_rate": 0.2,
    "colsample_bytree": 0.7,
}

DEFAULT_ADAPTIVE_MODEL_FAMILY: str = CHAMPION_MODEL_NAME  # "XGBoost"

BaseModelTrainer = Callable[..., BaseEstimator]


class CandidateMetrics(TypedDict):
    """Validation metrics for a candidate adaptive model."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None
    pr_auc: float | None


class CandidateTrainingResult(TypedDict):
    """Artefact returned by ``RetrainingEngine.train_candidate_model``."""

    candidate_model: BaseEstimator
    metrics: CandidateMetrics
    training_size: int
    adaptive_sample_count: int
    model_family: str
    ppaw: dict[str, Any] | None
    sample_weight_mean: float | None


class RetrainingEngine:
    """Train candidate models from original plus verified adaptive data.

    Training is always from scratch on the combined frame. Incremental
    learning and model promotion are not performed here.

    By default the engine fits an **XGBoost** classifier using the official
    NB07 champion hyperparameters so adaptive updates stay within the same
    model family as the deployed supervised champion.
    """

    def __init__(
        self,
        base_model_trainer: BaseModelTrainer | None = None,
        *,
        xgboost_params: Mapping[str, Any] | None = None,
        model_family: str = DEFAULT_ADAPTIVE_MODEL_FAMILY,
        enable_ppaw: bool | None = None,
        ppaw_target_prior: float | None = None,
        ppaw_target_adaptive_share: float | None = None,
        ppaw_min_adaptive_rows: int | None = None,
        ppaw_weight_dynamism_cap: float | None = None,
    ) -> None:
        """Initialise the retraining engine.

        Args:
            base_model_trainer: Optional callable
                ``(X_train, y_train, sample_weight=None) -> fitted model``.
                When omitted, the official XGBoost champion recipe is used.
            xgboost_params: Optional hyperparameter overrides for the default
                XGBoost trainer. Ignored when ``base_model_trainer`` is set.
            model_family: Declared model family label stored on training
                results. Defaults to ``XGBoost``.
            enable_ppaw: Override for ``ENABLE_PPAW``. ``None`` uses config.
            ppaw_target_prior: Override for ``PPAW_TARGET_PRIOR`` (π*).
            ppaw_target_adaptive_share: Override for ``PPAW_TARGET_ADAPTIVE_SHARE``.
            ppaw_min_adaptive_rows: Override for ``PPAW_MIN_ADAPTIVE_ROWS``.
            ppaw_weight_dynamism_cap: Override for ``PPAW_WEIGHT_DYNAMISM_CAP``.
        """
        self._xgboost_params = dict(xgboost_params or _DEFAULT_XGBOOST_PARAMS)
        if base_model_trainer is None:
            if model_family != DEFAULT_ADAPTIVE_MODEL_FAMILY:
                raise ValueError(
                    "Default adaptive trainer is XGBoost; model_family must be "
                    f"{DEFAULT_ADAPTIVE_MODEL_FAMILY!r} when base_model_trainer is omitted."
                )
            self.model_family = DEFAULT_ADAPTIVE_MODEL_FAMILY
            self.base_model_trainer = self._default_xgboost_trainer
        else:
            self.model_family = str(model_family)
            self.base_model_trainer = base_model_trainer

        self.enable_ppaw = bool(ENABLE_PPAW if enable_ppaw is None else enable_ppaw)
        self.ppaw_target_prior = float(
            PPAW_TARGET_PRIOR if ppaw_target_prior is None else ppaw_target_prior
        )
        self.ppaw_target_adaptive_share = float(
            PPAW_TARGET_ADAPTIVE_SHARE
            if ppaw_target_adaptive_share is None
            else ppaw_target_adaptive_share
        )
        self.ppaw_min_adaptive_rows = int(
            PPAW_MIN_ADAPTIVE_ROWS
            if ppaw_min_adaptive_rows is None
            else ppaw_min_adaptive_rows
        )
        self.ppaw_weight_dynamism_cap = float(
            PPAW_WEIGHT_DYNAMISM_CAP
            if ppaw_weight_dynamism_cap is None
            else ppaw_weight_dynamism_cap
        )

    def train_candidate_model(
        self,
        original_training_df: pd.DataFrame,
        adaptive_dataset_df: pd.DataFrame,
        validation_df: pd.DataFrame,
        feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> CandidateTrainingResult:
        """Fit a candidate model on original + adaptive data and score validation.

        Corpus membership is always ``original ∪ adaptive`` (no row drops).
        When PPAW is enabled, only ``sample_weight`` differs from Experiments A/B.

        Args:
            original_training_df: Static baseline training frame.
            adaptive_dataset_df: Verified adaptive samples (may be empty).
            validation_df: Hold-out validation frame used only for evaluation.
            feature_columns: Ordered model feature names.
            target_column: Label column name.

        Returns:
            Mapping with ``candidate_model``, validation ``metrics``,
            ``training_size``, ``adaptive_sample_count``, ``model_family``,
            and PPAW diagnostics when weighting was computed.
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

        sample_weight: np.ndarray | None = None
        ppaw_diag: PPAWDiagnostics | None = None
        if self.enable_ppaw:
            sample_weight, ppaw_diag = compute_ppaw_sample_weights(
                original[target_column].to_numpy(dtype=int),
                adaptive[target_column].to_numpy(dtype=int)
                if not adaptive.empty
                else np.asarray([], dtype=int),
                pi_star=self.ppaw_target_prior,
                rho_star=self.ppaw_target_adaptive_share,
                min_adaptive_rows=self.ppaw_min_adaptive_rows,
                weight_dynamism_cap=self.ppaw_weight_dynamism_cap,
                enable_ppaw=True,
            )
            # Membership check: weight length must equal combined row count.
            if int(sample_weight.shape[0]) != int(len(combined)):
                raise RuntimeError(
                    "PPAW weight length does not match training membership."
                )

        logger.info(
            "Training candidate | family=%s | original=%d | adaptive=%d | "
            "combined=%d | val=%d | ppaw=%s | ppaw_branch=%s",
            self.model_family,
            len(original),
            len(adaptive),
            len(combined),
            len(validation),
            self.enable_ppaw,
            None if ppaw_diag is None else ppaw_diag["branch"],
        )
        candidate_model = self._invoke_trainer(x_train, y_train, sample_weight)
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
                "pr_auc": (
                    None if evaluation.pr_auc is None else float(evaluation.pr_auc)
                ),
            },
            "training_size": int(len(combined)),
            "adaptive_sample_count": int(len(adaptive)),
            "model_family": self.model_family,
            "ppaw": None if ppaw_diag is None else ppaw_diagnostics_as_dict(ppaw_diag),
            "sample_weight_mean": (
                None if sample_weight is None else float(np.mean(sample_weight))
            ),
        }

    def _invoke_trainer(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: np.ndarray | None,
    ) -> BaseEstimator:
        """Call the trainer, passing ``sample_weight`` when supported."""
        trainer = self.base_model_trainer
        if sample_weight is None:
            return trainer(X_train, y_train)

        try:
            signature = inspect.signature(trainer)
        except (TypeError, ValueError):
            signature = None

        if signature is not None:
            params = signature.parameters
            accepts_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if "sample_weight" in params or accepts_kw:
                return trainer(X_train, y_train, sample_weight=sample_weight)

        # Bound methods / callables without introspection: try kwargs first.
        try:
            return trainer(X_train, y_train, sample_weight=sample_weight)
        except TypeError:
            logger.warning(
                "Trainer %s does not accept sample_weight; fitting unweighted. "
                "Custom trainers used with ENABLE_PPAW must accept sample_weight.",
                getattr(trainer, "__name__", repr(trainer)),
            )
            return trainer(X_train, y_train)

    def _default_xgboost_trainer(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        sample_weight: np.ndarray | None = None,
    ) -> BaseEstimator:
        """Train a fresh XGBoost classifier with the official champion hyperparameters."""
        estimator = create_xgboost(
            random_state=RANDOM_STATE,
            **self._xgboost_params,
        )
        fitted, _ = train_model(
            estimator,
            X_train,
            y_train,
            sample_weight=sample_weight,
        )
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
    "DEFAULT_ADAPTIVE_MODEL_FAMILY",
    "RetrainingEngine",
]
