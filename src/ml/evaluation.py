"""Final evaluation helpers for Notebook 08 (static pipeline closure).

Purpose
    Evaluate a frozen ``ModelBundle`` once on the held-out test split,
    produce error-analysis tables, and validate reload/inference parity.
    This module never trains, never tunes, and never touches adaptive
    learning.

Research contract
    * Test evaluation happens exactly once per experiment run.
    * No model selection or hyperparameter search on test.
    * Source–label coupling limitations are documented by the notebook,
      not solved here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.ml.constants import MODEL_FEATURE_COLUMNS, POSITIVE_LABEL, RANDOM_STATE
from src.ml.io import ModelBundle, load_model_bundle
from src.ml.metrics import EvaluationResult, evaluate_binary_classification

logger = logging.getLogger(__name__)


class EvaluationError(RuntimeError):
    """Raised when Notebook 08 evaluation helpers fail."""


@dataclass
class BundleEvaluationResult:
    """Artefact from a single held-out evaluation of a model bundle.

    Attributes:
        split_name: Evaluated split (expected ``test`` for Notebook 08).
        metrics: ``EvaluationResult`` for the split.
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        y_prob: Positive-class probabilities.
        feature_frame: Feature matrix used for inference (ordered).
        identity_frame: Optional identity/metadata columns aligned to rows.
        model_name: Bundle model name.
        threshold: Decision threshold applied to probabilities.
    """

    split_name: str
    metrics: EvaluationResult
    y_true: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    feature_frame: pd.DataFrame
    identity_frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    model_name: str = ""
    threshold: float = 0.5

    def to_metrics_row(self) -> dict[str, Any]:
        """Flat metrics row for CSV export."""
        return self.metrics.to_flat_dict(
            model_name=self.model_name,
            split_name=self.split_name,
            extra={"threshold": self.threshold},
        )


def validate_model_bundle(
    bundle: ModelBundle,
    *,
    expected_features: Sequence[str] = MODEL_FEATURE_COLUMNS,
    expected_model_name: str | None = None,
) -> dict[str, Any]:
    """Validate champion bundle schema and feature contract.

    Args:
        bundle: Loaded ``ModelBundle``.
        expected_features: Catalog feature order.
        expected_model_name: Optional expected display name. ``None`` accepts
            any model family (FE v2 champion may differ from FE v1).

    Returns:
        Validation summary dictionary.

    Raises:
        EvaluationError: If the bundle fails contract checks.
    """
    expected = list(expected_features)
    actual = list(bundle.feature_columns)
    if actual != expected:
        raise EvaluationError(
            "Bundle feature columns do not match Catalog contract.\n"
            f"Expected: {expected}\nActual: {actual}"
        )
    if expected_model_name is not None and bundle.model_name != expected_model_name:
        raise EvaluationError(
            f"Expected model_name '{expected_model_name}', got '{bundle.model_name}'."
        )
    if bundle.model is None:
        raise EvaluationError("Bundle model is missing.")
    if not hasattr(bundle.model, "predict"):
        raise EvaluationError("Bundle model does not implement predict().")

    summary = {
        "model_name": bundle.model_name,
        "n_features": len(actual),
        "feature_columns": actual,
        "uses_scaling": bundle.uses_scaling,
        "has_predict_proba": hasattr(bundle.model, "predict_proba"),
        "metadata_keys": sorted(bundle.metadata.keys()),
        "ok": True,
    }
    logger.info(
        "Validated model bundle | model=%s | features=%d | scaling=%s",
        bundle.model_name,
        len(actual),
        bundle.uses_scaling,
    )
    return summary


def load_and_validate_champion(
    path: Path,
    *,
    expected_features: Sequence[str] = MODEL_FEATURE_COLUMNS,
    expected_model_name: str | None = None,
) -> tuple[ModelBundle, dict[str, Any]]:
    """Load a champion bundle and validate its feature contract.

    ``expected_model_name`` defaults to ``None`` (any model family). Pass an
    explicit name when a notebook or script requires a specific champion.
    """
    bundle = load_model_bundle(Path(path))
    summary = validate_model_bundle(
        bundle,
        expected_features=expected_features,
        expected_model_name=expected_model_name,
    )
    return bundle, summary


def evaluate_bundle(
    bundle: ModelBundle,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    split_name: str = "test",
    threshold: float = 0.5,
    identity: pd.DataFrame | None = None,
) -> BundleEvaluationResult:
    """Score a frozen bundle once on a held-out feature matrix.

    Args:
        bundle: Validated ``ModelBundle`` (not retrained).
        X: Feature frame including bundle feature columns.
        y: Ground-truth labels.
        split_name: Split label for reporting (use ``test`` in NB08).
        threshold: Probability threshold for hard predictions.
        identity: Optional aligned columns such as ``url`` / ``source``.

    Returns:
        ``BundleEvaluationResult`` with metrics and prediction arrays.
    """
    if split_name != "test":
        logger.warning(
            "evaluate_bundle called with split_name=%s (Notebook 08 expects 'test').",
            split_name,
        )

    feature_frame = X.loc[:, list(bundle.feature_columns)].copy()
    y_true = np.asarray(y).ravel()
    if len(feature_frame) != len(y_true):
        raise EvaluationError(
            f"X/y length mismatch: {len(feature_frame)} vs {len(y_true)}"
        )

    proba_matrix = bundle.predict_proba(feature_frame)
    if proba_matrix.ndim != 2 or proba_matrix.shape[1] < 2:
        raise EvaluationError("predict_proba must return a 2-D class-probability matrix.")
    y_prob = np.asarray(proba_matrix[:, 1], dtype=float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    metrics = evaluate_binary_classification(
        y_true,
        y_pred,
        y_prob=y_prob,
        positive_label=POSITIVE_LABEL,
        threshold=threshold,
    )
    identity_frame = (
        identity.reset_index(drop=True).copy()
        if identity is not None
        else pd.DataFrame(index=range(len(y_true)))
    )
    if len(identity_frame) != len(y_true):
        raise EvaluationError("identity frame length does not match y.")

    logger.info(
        "Evaluated bundle on %s | n=%d | f1=%.6f | pr_auc=%s",
        split_name,
        len(y_true),
        metrics.f1,
        metrics.pr_auc,
    )
    return BundleEvaluationResult(
        split_name=split_name,
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        feature_frame=feature_frame.reset_index(drop=True),
        identity_frame=identity_frame,
        model_name=bundle.model_name,
        threshold=threshold,
    )


def build_prediction_table(
    result: BundleEvaluationResult,
    *,
    url_column: str = "url",
    source_column: str = "source",
) -> pd.DataFrame:
    """Build a row-aligned prediction table for error analysis exports."""
    frame = pd.DataFrame(
        {
            "y_true": result.y_true.astype(int),
            "y_pred": result.y_pred.astype(int),
            "y_prob_phishing": result.y_prob.astype(float),
            "correct": result.y_true.astype(int) == result.y_pred.astype(int),
        }
    )
    if url_column in result.identity_frame.columns:
        frame.insert(0, url_column, result.identity_frame[url_column].to_numpy())
    if source_column in result.identity_frame.columns:
        frame.insert(
            1 if url_column in frame.columns else 0,
            source_column,
            result.identity_frame[source_column].to_numpy(),
        )
    frame["error_type"] = np.where(
        frame["correct"],
        "correct",
        np.where(
            (frame["y_true"] == 0) & (frame["y_pred"] == 1),
            "false_positive",
            np.where(
                (frame["y_true"] == 1) & (frame["y_pred"] == 0),
                "false_negative",
                "other_error",
            ),
        ),
    )
    return frame


def build_error_analysis(
    result: BundleEvaluationResult,
    *,
    max_examples_per_class: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return representative false-positive and false-negative examples.

    Prefers high-confidence mistakes (FP with high phishing probability,
    FN with low phishing probability) for dissertation discussion.
    """
    preds = build_prediction_table(result)
    parts: list[pd.DataFrame] = []

    fp = preds.loc[preds["error_type"] == "false_positive"].copy()
    if not fp.empty:
        fp = fp.sort_values("y_prob_phishing", ascending=False).head(max_examples_per_class)
        parts.append(fp)

    fn = preds.loc[preds["error_type"] == "false_negative"].copy()
    if not fn.empty:
        fn = fn.sort_values("y_prob_phishing", ascending=True).head(max_examples_per_class)
        parts.append(fn)

    if not parts:
        logger.info("No false positives or false negatives on evaluated split.")
        return preds.iloc[0:0].copy()

    out = pd.concat(parts, ignore_index=True)
    # Stable secondary shuffle only within equal probabilities.
    return out.sample(frac=1.0, random_state=random_state).sort_values(
        ["error_type", "y_prob_phishing"],
        ascending=[True, False],
        kind="mergesort",
    ).reset_index(drop=True)


def validate_bundle_reload_parity(
    path: Path,
    X_sample: pd.DataFrame,
    *,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Reload a bundle and confirm prediction parity on a sample.

    Demonstrates deployment readiness: disk → load → identical inference.
    """
    original = load_model_bundle(Path(path))
    reloaded = load_model_bundle(Path(path))

    pred_a = original.predict(X_sample)
    pred_b = reloaded.predict(X_sample)
    proba_a = original.predict_proba(X_sample)
    proba_b = reloaded.predict_proba(X_sample)

    labels_equal = bool(np.array_equal(pred_a, pred_b))
    proba_equal = bool(np.allclose(proba_a, proba_b, atol=atol, equal_nan=True))
    if not labels_equal or not proba_equal:
        raise EvaluationError(
            "Reloaded ModelBundle predictions differ from the original load."
        )

    summary = {
        "path": str(Path(path)),
        "n_samples": int(len(X_sample)),
        "labels_identical": labels_equal,
        "probabilities_identical": proba_equal,
        "ok": True,
    }
    logger.info(
        "Bundle reload parity OK | path=%s | n=%d",
        path,
        len(X_sample),
    )
    return summary


def select_representative_indices(
    result: BundleEvaluationResult,
    *,
    random_state: int = RANDOM_STATE,
) -> dict[str, int]:
    """Pick one high-confidence phishing and legitimate index for SHAP waterfalls."""
    rng = np.random.default_rng(random_state)
    phishing = np.where((result.y_true == 1) & (result.y_pred == 1))[0]
    legitimate = np.where((result.y_true == 0) & (result.y_pred == 0))[0]
    if len(phishing) == 0 or len(legitimate) == 0:
        raise EvaluationError(
            "Cannot select representative SHAP indices: missing correct-class examples."
        )

    # Prefer confident correct predictions.
    phish_idx = int(phishing[np.argmax(result.y_prob[phishing])])
    legit_idx = int(legitimate[np.argmin(result.y_prob[legitimate])])
    # Tiny deterministic jitter unused; indices already deterministic via argmax/min.
    _ = rng
    return {"phishing": phish_idx, "legitimate": legit_idx}


__all__ = [
    "BundleEvaluationResult",
    "EvaluationError",
    "build_error_analysis",
    "build_prediction_table",
    "evaluate_bundle",
    "load_and_validate_champion",
    "select_representative_indices",
    "validate_bundle_reload_parity",
    "validate_model_bundle",
]
