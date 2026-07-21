"""Orchestrator for the adaptive phishing-detection learning loop.

``AdaptiveLearningPipeline`` (alias ``AdaptivePipeline``) coordinates completed
adaptive modules. It does not implement statistical, training, comparison, or
versioning logic; every calculation is delegated to injected components.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence, TypedDict

import pandas as pd

from src.ml.adaptive.adaptive_dataset import AdaptiveDatasetManager
from src.ml.adaptive.drift_detector import DriftDetector
from src.ml.adaptive.ks_test import KSTestCalculator
from src.ml.adaptive.model_comparator import ModelComparator
from src.ml.adaptive.models import PredictionRecord
from src.ml.adaptive.performance_monitor import PerformanceMonitor
from src.ml.adaptive.prediction_logger import PredictionLogger
from src.ml.adaptive.psi import PSICalculator
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.adaptive.sliding_window import SlidingWindowManager
from src.ml.adaptive.verification import VerificationService
from src.ml.adaptive.version_manager import VersionManager
from src.ml.constants import MODEL_FEATURE_COLUMNS, TARGET_COLUMN

logger = logging.getLogger(__name__)


class AdaptivePipelineStatus(TypedDict, total=False):
    """Structured adaptive-cycle / status payload."""

    prediction_logged: bool
    verified: bool
    window_size: int
    window_count: int
    window_full: bool
    psi_summary: dict[str, Any] | None
    ks_summary: dict[str, Any] | None
    performance_summary: dict[str, Any] | None
    drift_detected: bool
    drift_reason: str | None
    retraining_triggered: bool
    candidate_created: bool
    candidate_promoted: bool
    candidate_rejected: bool
    comparison_summary: dict[str, Any] | None
    deployment_summary: dict[str, Any] | None
    current_model_version: str | None
    error: str | None


class AdaptiveLearningPipeline:
    """Single orchestration layer for the adaptive learning workflow.

    Attributes:
        prediction_logger: Buffer of inference events.
        verification_service: Ground-truth / simulated verification adapter.
        adaptive_dataset: Accumulator of verified training rows.
        sliding_window: Recent-verified sample window.
        psi_calculator: PSI helper (also used by ``drift_detector`` by default).
        ks_calculator: KS helper (also used by ``drift_detector`` by default).
        performance_monitor: Serving-quality monitor.
        drift_detector: Distribution-shift / adaptation decision helper.
        retraining_engine: Candidate-model trainer.
        model_comparator: Promotion decision helper.
        version_manager: Adaptive version registry.
    """

    def __init__(
        self,
        prediction_logger: PredictionLogger | None = None,
        verification_service: VerificationService | None = None,
        adaptive_dataset: AdaptiveDatasetManager | None = None,
        sliding_window: SlidingWindowManager | None = None,
        drift_detector: DriftDetector | None = None,
        performance_monitor: PerformanceMonitor | None = None,
        retraining_engine: RetrainingEngine | None = None,
        model_comparator: ModelComparator | None = None,
        version_manager: VersionManager | None = None,
        *,
        psi_calculator: PSICalculator | None = None,
        ks_calculator: KSTestCalculator | None = None,
        feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> None:
        """Wire adaptive components into a single orchestration facade.

        Args:
            prediction_logger: Logger for inference events.
            verification_service: Verification adapter.
            adaptive_dataset: Verified-sample store.
            sliding_window: Bounded recent-sample window.
            drift_detector: Drift detection service.
            performance_monitor: Performance monitoring service.
            retraining_engine: Candidate training service.
            model_comparator: Model comparison service.
            version_manager: Version registry service.
            psi_calculator: Optional shared PSI calculator.
            ks_calculator: Optional shared KS calculator.
            feature_columns: Ordered model feature names for cycle evaluation.
            target_column: Label column name for retraining frames.
        """
        self.prediction_logger = prediction_logger or PredictionLogger()
        self.verification_service = verification_service or VerificationService()
        self.adaptive_dataset = adaptive_dataset or AdaptiveDatasetManager()
        self.sliding_window = sliding_window or SlidingWindowManager()
        self.psi_calculator = psi_calculator or PSICalculator()
        self.ks_calculator = ks_calculator or KSTestCalculator()
        self.performance_monitor = performance_monitor or PerformanceMonitor()
        self.drift_detector = drift_detector or DriftDetector(
            psi_calculator=self.psi_calculator,
            ks_calculator=self.ks_calculator,
            performance_monitor=self.performance_monitor,
        )
        self.retraining_engine = retraining_engine or RetrainingEngine()
        self.model_comparator = model_comparator or ModelComparator()
        self.version_manager = version_manager or VersionManager()
        self.feature_columns = tuple(feature_columns)
        self.target_column = target_column
        logger.debug("AdaptiveLearningPipeline dependencies wired.")

    @classmethod
    def create_default(cls) -> AdaptiveLearningPipeline:
        """Construct a pipeline with default in-memory component instances.

        Returns:
            Fully wired ``AdaptiveLearningPipeline``.
        """
        performance_monitor = PerformanceMonitor()
        psi_calculator = PSICalculator()
        ks_calculator = KSTestCalculator()
        return cls(
            prediction_logger=PredictionLogger(),
            verification_service=VerificationService(),
            adaptive_dataset=AdaptiveDatasetManager(),
            sliding_window=SlidingWindowManager(),
            drift_detector=DriftDetector(
                psi_calculator=psi_calculator,
                ks_calculator=ks_calculator,
                performance_monitor=performance_monitor,
            ),
            performance_monitor=performance_monitor,
            retraining_engine=RetrainingEngine(),
            model_comparator=ModelComparator(),
            version_manager=VersionManager(),
            psi_calculator=psi_calculator,
            ks_calculator=ks_calculator,
        )

    def process_prediction(
        self,
        url: str,
        features: Mapping[str, float],
        prediction: int,
        probability: float,
        model_version: str,
    ) -> PredictionRecord:
        """Log a single inference event and return the stored record.

        Args:
            url: Raw URL string associated with the request.
            features: Feature mapping used at inference time.
            prediction: Hard class label (``0`` legitimate, ``1`` phishing).
            probability: Positive-class (phishing) probability in ``[0, 1]``.
            model_version: Version string of the serving model.

        Returns:
            The ``PredictionRecord`` stored by ``PredictionLogger``.
        """
        return self.prediction_logger.log_prediction(
            url=url,
            features=features,
            prediction=prediction,
            probability=probability,
            model_version=model_version,
        )

    def verify_prediction(
        self,
        prediction_record: PredictionRecord,
        true_label: int,
    ) -> PredictionRecord:
        """Verify a prediction and update adaptive dataset plus sliding window.

        Workflow:
            1. ``VerificationService.verify``
            2. ``AdaptiveDatasetManager.append_verified_sample``
            3. ``SlidingWindowManager.add_sample`` (only when newly appended)

        Args:
            prediction_record: Logged prediction awaiting verification.
            true_label: Ground-truth class label (``0`` or ``1``).

        Returns:
            The verified ``PredictionRecord``.
        """
        verified = self.verification_service.verify(
            prediction_record=prediction_record,
            true_label=true_label,
        )
        appended = self.adaptive_dataset.append_verified_sample(verified)
        if appended:
            sample = self.adaptive_dataset.latest()
            if sample is not None:
                self.sliding_window.add_sample(sample)
        return verified

    def evaluate_adaptive_cycle(
        self,
        original_training_df: pd.DataFrame,
        validation_df: pd.DataFrame,
        *,
        feature_columns: Sequence[str] | None = None,
        target_column: str | None = None,
        baseline_metrics: Mapping[str, Any] | None = None,
        reference_df: pd.DataFrame | None = None,
    ) -> AdaptivePipelineStatus:
        """Run drift → retrain → compare → promote when the window is full.

        All calculations are delegated to injected modules. On failure the
        currently deployed model is left unchanged and a structured status with
        ``error`` is returned.

        Args:
            original_training_df: Static baseline training frame.
            validation_df: Validation frame for candidate evaluation.
            feature_columns: Optional override of pipeline feature columns.
            target_column: Optional override of pipeline target column.
            baseline_metrics: Optional deployed-model metrics. When omitted,
                metrics are read from ``VersionManager`` metadata when available.
            reference_df: Optional PSI/KS reference frame. When omitted, the
                deployed baseline distribution is used when available.

        Returns:
            Structured adaptive-cycle status.
        """
        features = tuple(feature_columns or self.feature_columns)
        target = target_column or self.target_column
        status = self._base_status()

        try:
            if not self.sliding_window.is_full():
                status["drift_reason"] = "Window not full"
                return status

            window_samples = self.sliding_window.get_window()
            current_df = self._samples_to_feature_frame(window_samples, features)
            resolved_reference = self._resolve_reference_df(
                reference_df=reference_df,
                original_training_df=original_training_df,
                feature_columns=features,
            )
            resolved_baseline_metrics = self._resolve_baseline_metrics(
                baseline_metrics
            )

            drift_decision = self.drift_detector.detect_drift(
                reference_df=resolved_reference,
                current_df=current_df,
                feature_names=list(features),
                baseline_metrics=resolved_baseline_metrics,
                verified_samples=window_samples,
            )
            status["psi_summary"] = dict(drift_decision["psi"])
            status["ks_summary"] = dict(drift_decision["ks"])
            status["performance_summary"] = dict(drift_decision["performance"])
            status["drift_detected"] = bool(drift_decision["drift_detected"])
            status["drift_reason"] = drift_decision["reason"]

            if not drift_decision["drift_detected"]:
                status["retraining_triggered"] = False
                return status

            status["retraining_triggered"] = True
            adaptive_df = self._adaptive_dataset_frame()
            candidate_result = self.retraining_engine.train_candidate_model(
                original_training_df=original_training_df,
                adaptive_dataset_df=adaptive_df,
                validation_df=validation_df,
                feature_columns=features,
                target_column=target,
            )
            status["candidate_created"] = True

            comparison = self.model_comparator.compare_models(
                current_model_metrics=resolved_baseline_metrics,
                candidate_model_metrics=candidate_result["metrics"],
            )
            status["comparison_summary"] = dict(comparison)

            if not comparison["candidate_is_better"]:
                status["candidate_rejected"] = True
                status["candidate_promoted"] = False
                return status

            combined_training = pd.concat(
                [original_training_df, adaptive_df],
                ignore_index=True,
            )
            promotion_reason = {
                "psi_trigger": drift_decision["psi_trigger"],
                "ks_trigger": drift_decision["ks_trigger"],
                "performance_trigger": drift_decision["performance_trigger"],
                "average_psi": drift_decision["psi"].get("average_psi"),
                "max_psi": drift_decision["psi"].get("max_psi"),
                "current_f1": comparison["current_f1"],
                "candidate_f1": comparison["candidate_f1"],
                "drift_reason": drift_decision["reason"],
                "comparison_reason": comparison["reason"],
            }
            deployment = self.version_manager.promote_candidate(
                candidate_model=candidate_result["candidate_model"],
                candidate_metrics=candidate_result["metrics"],
                training_df=combined_training,
                feature_columns=features,
                adaptive_sample_count=candidate_result["adaptive_sample_count"],
                base_training_sample_count=len(original_training_df),
                promotion_reason=promotion_reason,
            )
            status["candidate_promoted"] = True
            status["candidate_rejected"] = False
            status["deployment_summary"] = dict(deployment)
            status["current_model_version"] = deployment["version"]
            return status
        except Exception as exc:  # noqa: BLE001 - orchestration boundary
            logger.exception("Adaptive cycle failed; deployed model preserved.")
            status["error"] = str(exc)
            status["retraining_triggered"] = bool(
                status.get("retraining_triggered", False)
            )
            status["candidate_promoted"] = False
            status["current_model_version"] = self._safe_current_version()
            return status

    def get_status(self) -> AdaptivePipelineStatus:
        """Return the current adaptive state without running a new cycle."""
        status = self._base_status()
        status["prediction_logged"] = self.prediction_logger.count() > 0
        status["verified"] = self.adaptive_dataset.size() > 0
        return status

    def get_recent_verified_samples(self) -> list[dict[str, Any]]:
        """Return the current sliding-window contents (oldest to newest)."""
        return self.sliding_window.get_window()

    def window_size(self) -> int:
        """Return the configured sliding-window capacity."""
        return self.sliding_window.window_size

    def _base_status(self) -> AdaptivePipelineStatus:
        """Build a status payload with live window / version fields."""
        return {
            "prediction_logged": self.prediction_logger.count() > 0,
            "verified": self.adaptive_dataset.size() > 0,
            "window_size": self.sliding_window.window_size,
            "window_count": self.sliding_window.size(),
            "window_full": self.sliding_window.is_full(),
            "psi_summary": None,
            "ks_summary": None,
            "performance_summary": None,
            "drift_detected": False,
            "drift_reason": None,
            "retraining_triggered": False,
            "candidate_created": False,
            "candidate_promoted": False,
            "candidate_rejected": False,
            "comparison_summary": None,
            "deployment_summary": None,
            "current_model_version": self._safe_current_version(),
            "error": None,
        }

    def _safe_current_version(self) -> str | None:
        """Return deployed version when available, else ``None``."""
        try:
            return self.version_manager.get_current_metadata()["version"]
        except FileNotFoundError:
            return None

    def _resolve_reference_df(
        self,
        *,
        reference_df: pd.DataFrame | None,
        original_training_df: pd.DataFrame,
        feature_columns: Sequence[str],
    ) -> pd.DataFrame:
        """Resolve the PSI/KS reference frame without recalculating features."""
        if reference_df is not None:
            return reference_df.loc[:, list(feature_columns)].copy()
        try:
            baseline = self.version_manager.get_current_baseline()
            return baseline.loc[:, list(feature_columns)].copy()
        except FileNotFoundError:
            return original_training_df.loc[:, list(feature_columns)].copy()

    def _resolve_baseline_metrics(
        self,
        baseline_metrics: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Resolve deployed-model metrics for drift / comparison."""
        if baseline_metrics is not None:
            return dict(baseline_metrics)
        try:
            metadata = self.version_manager.get_current_metadata()
            metrics = dict(metadata.get("metrics", {}))
            if "f1_score" in metrics or "f1" in metrics:
                return metrics
        except FileNotFoundError:
            pass
        raise ValueError(
            "baseline_metrics with f1_score is required when no deployed "
            "model metadata is available."
        )

    def _adaptive_dataset_frame(self) -> pd.DataFrame:
        """Materialise the adaptive dataset as a DataFrame for retraining."""
        rows = self.adaptive_dataset.get_verified_dataset()
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows)

    @staticmethod
    def _samples_to_feature_frame(
        samples: Sequence[Mapping[str, Any]],
        feature_columns: Sequence[str],
    ) -> pd.DataFrame:
        """Flatten nested verified-sample features into a tabular frame."""
        rows: list[dict[str, float]] = []
        for sample in samples:
            features = sample["features"]
            rows.append(
                {name: float(features[name]) for name in feature_columns}
            )
        return pd.DataFrame(rows)


# Public alias requested by the orchestration milestone.
AdaptivePipeline = AdaptiveLearningPipeline

__all__ = [
    "AdaptiveLearningPipeline",
    "AdaptivePipeline",
    "AdaptivePipelineStatus",
]
