"""Orchestrator for the adaptive phishing-detection learning loop.

``AdaptiveLearningPipeline`` (alias ``AdaptivePipeline``) coordinates completed
adaptive modules. It does not implement statistical, training, comparison, or
versioning logic; every calculation is delegated to injected components.

Frozen research protocol (Notebook 09)
--------------------------------------
* FE preprocessing: FE v2 canonicalization (callers supply FE v2 feature vectors).
* Model family: XGBoost (aligned with the NB07 FE v2 supervised champion).
* Drift trigger: PSI AND KS AND Performance (conjunctive).
* Promotion rule: candidate validation F1 > current F1.
* Sliding window: last 500 verified samples for drift / current performance.
* Retraining dataset: original training dataset ∪ entire adaptive dataset.
* Evaluation cadence: caller-driven — Notebook 09 decides when to invoke
  ``evaluate_adaptive_cycle``; this orchestrator never auto-schedules cycles.
* Deployed model authority: ``VersionManager.get_current_model()`` /
  ``current_model.joblib`` (``champion.joblib`` is an identical mirror only).
* Experiment B (optional): Minimum Adaptive Growth Gate (MAGG). Disabled by
  default (``ENABLE_MAGG=False``) so behaviour matches Experiment A. When
  enabled, sits after drift detection and before candidate retraining.
* Experiment C (PPAW): Prior-Preserving Adaptive Weighting. When enabled
  (``ENABLE_PPAW=True``), candidate training passes ``sample_weight`` only —
  membership, FE, XGBoost recipe, drift, and promotion stay frozen.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping, Sequence, TypedDict

import pandas as pd

from src.ml.adaptive.adaptive_dataset import AdaptiveDatasetManager
from src.ml.adaptive.config import (
    ADAPTIVE_MODEL_FAMILY,
    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    ENABLE_MAGG,
    ENABLE_RWR,
    MIN_ADAPTIVE_GROWTH_FOR_RETRAIN,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    RWR_WINDOW_SIZE,
    WINDOW_SIZE,
)
from src.ml.adaptive.drift_detector import DriftDetector
from src.ml.adaptive.experiment_recorder import AdaptiveExperimentRecorder
from src.ml.adaptive.feature_contract import (
    FeatureContractError,
    validate_feature_mapping,
    validate_official_fe_v2_inputs,
)
from src.ml.adaptive.ks_test import KSTestCalculator
from src.ml.adaptive.model_comparator import ModelComparator
from src.ml.adaptive.models import PredictionRecord
from src.ml.adaptive.performance_monitor import PerformanceMonitor
from src.ml.adaptive.prediction_logger import PredictionLogger
from src.ml.adaptive.psi import PSICalculator
from src.ml.adaptive.retraining_engine import RetrainingEngine
from src.ml.adaptive.rwr import select_recent_adaptive_window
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
    feature_engineering_contract: str | None
    feature_matrix_version: str | None
    model_family: str | None
    artefact_paths: dict[str, str] | None
    error: str | None
    # --- Experiment B MAGG audit (present only when enable_magg=True) ---
    gate_checked: bool
    adaptive_dataset_size: int
    last_retrain_adaptive_size: int | None
    growth_since_last_retrain: int | None
    gate_threshold: int
    retrain_allowed: bool
    retrain_suppressed_by_growth_gate: bool
    suppression_reason: str | None
    enable_magg: bool
    retraining_duration: float | None
    candidate_training_size: int | None
    candidate_validation_metrics: dict[str, Any] | None
    # --- Experiment C PPAW audit (present when retraining used PPAW) ---
    ppaw: dict[str, Any] | None
    enable_ppaw: bool
    # --- Experiment D RWR audit (present when rwr_window_size is set) ---
    rwr: dict[str, Any] | None
    enable_rwr: bool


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
        retraining_engine: Candidate-model trainer (default XGBoost).
        model_comparator: Promotion decision helper.
        version_manager: Adaptive version registry (authoritative deploy path).
        experiment_recorder: Optional JSON artefact writer for Notebook 09.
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
        experiment_recorder: AdaptiveExperimentRecorder | None = None,
        persist_experiment_artefacts: bool = True,
        feature_columns: Sequence[str] = MODEL_FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
        enable_magg: bool | None = None,
        min_adaptive_growth_for_retrain: int | None = None,
        rwr_window_size: int | None = None,
        enable_rwr: bool | None = None,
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
            experiment_recorder: Optional artefact writer (defaults constructed).
            persist_experiment_artefacts: When True, write cycle/drift/promotion
                JSON under ``reports/adaptive/`` during ``evaluate_adaptive_cycle``.
            feature_columns: Ordered model feature names for cycle evaluation.
            target_column: Label column name for retraining frames.
            enable_magg: Optional override for ``ENABLE_MAGG``. ``None`` uses
                the config default (``False`` = Experiment A behaviour).
            min_adaptive_growth_for_retrain: Optional override for
                ``MIN_ADAPTIVE_GROWTH_FOR_RETRAIN`` (default 2000).
            rwr_window_size: When set, candidate training uses only the most
                recent N adaptive samples. ``None`` disables windowing.
            enable_rwr: Optional override for ``ENABLE_RWR``. When ``True`` and
                ``rwr_window_size`` is ``None``, uses ``RWR_WINDOW_SIZE``.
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
        self.experiment_recorder = experiment_recorder or AdaptiveExperimentRecorder()
        self.persist_experiment_artefacts = bool(persist_experiment_artefacts)
        self.feature_columns = tuple(feature_columns)
        self.target_column = target_column
        self.enable_magg = bool(ENABLE_MAGG if enable_magg is None else enable_magg)
        growth = (
            MIN_ADAPTIVE_GROWTH_FOR_RETRAIN
            if min_adaptive_growth_for_retrain is None
            else int(min_adaptive_growth_for_retrain)
        )
        if growth < 0:
            raise ValueError(
                "min_adaptive_growth_for_retrain must be >= 0; "
                f"received {growth!r}."
            )
        self.min_adaptive_growth_for_retrain = growth
        rwr_flag = bool(ENABLE_RWR if enable_rwr is None else enable_rwr)
        if rwr_window_size is not None:
            self.rwr_window_size: int | None = int(rwr_window_size)
            self.enable_rwr = True
        elif rwr_flag:
            self.rwr_window_size = int(RWR_WINDOW_SIZE)
            self.enable_rwr = True
        else:
            self.rwr_window_size = None
            self.enable_rwr = False
        # Checkpoint for MAGG: adaptive dataset size at last retrain attempt.
        self.last_retrain_attempt_adaptive_size: int | None = None
        self._last_candidate_model: Any | None = None
        logger.debug(
            "AdaptiveLearningPipeline dependencies wired | enable_magg=%s | G=%d",
            self.enable_magg,
            self.min_adaptive_growth_for_retrain,
        )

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
            experiment_recorder=AdaptiveExperimentRecorder(),
            persist_experiment_artefacts=True,
        )

    def get_deployed_model(self) -> Any:
        """Load the authoritative deployed estimator via ``VersionManager``.

        This is the only supported adaptive serving entry point. Do not load
        ``champion.joblib`` separately — it is a mirror of ``current_model.joblib``.
        """
        return self.version_manager.get_current_model()

    def process_prediction(
        self,
        url: str,
        features: Mapping[str, float],
        prediction: int,
        probability: float,
        model_version: str,
    ) -> PredictionRecord:
        """Log a single inference event and return the stored record.

        Validates that ``features`` contain the pipeline feature keys. Does not
        re-extract features.

        Args:
            url: Raw URL string associated with the request.
            features: Feature mapping used at inference time (FE v2 vectors).
            prediction: Hard class label (``0`` legitimate, ``1`` phishing).
            probability: Positive-class (phishing) probability in ``[0, 1]``.
            model_version: Version string of the serving model.

        Returns:
            The ``PredictionRecord`` stored by ``PredictionLogger``.
        """
        validate_feature_mapping(
            features,
            self.feature_columns,
            context="process_prediction.features",
        )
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
        feature_engineering_contract: str | None = None,
        feature_matrix_version: str | None = None,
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
            feature_engineering_contract: Optional explicit FE contract label.
                Defaults to FE v2 when using the official Catalog schema.
            feature_matrix_version: Optional explicit matrix version label.

        Returns:
            Structured adaptive-cycle status.
        """
        features = tuple(feature_columns or self.feature_columns)
        target = target_column or self.target_column
        status = self._base_status()
        artefact_paths: dict[str, str] = {}

        try:
            if not self.sliding_window.is_full():
                status["drift_reason"] = "Window not full"
                self._attach_magg_audit(
                    status,
                    gate_checked=False,
                    retrain_allowed=False,
                    suppressed=False,
                    suppression_reason=None,
                )
                self._persist_cycle_artefacts(
                    status,
                    artefact_paths=artefact_paths,
                    extras={"gate": "window_not_full"},
                )
                return status

            window_samples = self.sliding_window.get_window()
            current_df = self._samples_to_feature_frame(window_samples, features)
            resolved_reference = self._resolve_reference_df(
                reference_df=reference_df,
                original_training_df=original_training_df,
                feature_columns=features,
            )

            fe_provenance = validate_official_fe_v2_inputs(
                feature_columns=features,
                frames={
                    "original_training_df": original_training_df,
                    "validation_df": validation_df,
                    "reference_df": resolved_reference,
                    "sliding_window_current_df": current_df,
                },
                feature_engineering_contract=feature_engineering_contract,
                feature_matrix_version=feature_matrix_version,
            )
            status["feature_engineering_contract"] = fe_provenance[
                "feature_engineering_contract"
            ]
            status["feature_matrix_version"] = fe_provenance["feature_matrix_version"]
            status["model_family"] = ADAPTIVE_MODEL_FAMILY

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

            if self.persist_experiment_artefacts:
                drift_path = self.experiment_recorder.record_drift(
                    {
                        "drift_detected": drift_decision["drift_detected"],
                        "reason": drift_decision["reason"],
                        "psi_trigger": drift_decision["psi_trigger"],
                        "ks_trigger": drift_decision["ks_trigger"],
                        "performance_trigger": drift_decision["performance_trigger"],
                        "psi": drift_decision["psi"],
                        "ks": drift_decision["ks"],
                        "performance": drift_decision["performance"],
                    },
                    extras={
                        "window_size": WINDOW_SIZE,
                        "window_count": self.sliding_window.size(),
                        "feature_engineering_contract": status[
                            "feature_engineering_contract"
                        ],
                        "feature_matrix_version": status["feature_matrix_version"],
                    },
                )
                artefact_paths["drift_report"] = str(drift_path)

            verified_stats = self._verified_sample_stats()
            if self.persist_experiment_artefacts:
                stats_path = self.experiment_recorder.record_verified_stats(
                    verified_stats,
                    extras={"window_count": self.sliding_window.size()},
                )
                artefact_paths["verified_stats"] = str(stats_path)

            if not drift_decision["drift_detected"]:
                status["retraining_triggered"] = False
                self._attach_magg_audit(
                    status,
                    gate_checked=False,
                    retrain_allowed=False,
                    suppressed=False,
                    suppression_reason=None,
                )
                self._persist_cycle_artefacts(
                    status,
                    artefact_paths=artefact_paths,
                    extras={"fe_provenance": fe_provenance},
                )
                return status

            # Experiment B — MAGG (optional). After drift, before retrain.
            # When disabled, behaviour and logging match Experiment A.
            gate = self._evaluate_growth_gate()
            if not gate["allowed"]:
                status["retraining_triggered"] = False
                growth = gate["adaptive_growth_since_last_retrain"]
                suppression_reason = (
                    "adaptive_growth_below_threshold: "
                    f"growth_since_last_retrain={growth} "
                    f"< gate_threshold={self.min_adaptive_growth_for_retrain}"
                )
                self._attach_magg_audit(
                    status,
                    gate_checked=True,
                    retrain_allowed=False,
                    suppressed=True,
                    suppression_reason=suppression_reason,
                )
                logger.info(
                    "MAGG suppressed retrain | adaptive_n=%d | growth=%s | G=%d",
                    gate["adaptive_dataset_size"],
                    growth,
                    self.min_adaptive_growth_for_retrain,
                )
                self._persist_cycle_artefacts(
                    status,
                    artefact_paths=artefact_paths,
                    extras={
                        "fe_provenance": fe_provenance,
                        "magg": gate,
                    },
                )
                return status

            status["retraining_triggered"] = True
            self._attach_magg_audit(
                status,
                gate_checked=bool(self.enable_magg),
                retrain_allowed=True,
                suppressed=False,
                suppression_reason=None,
            )
            adaptive_df_full = self._adaptive_dataset_frame()
            adaptive_df, rwr_audit = select_recent_adaptive_window(
                adaptive_df_full,
                self.rwr_window_size if self.enable_rwr else None,
            )
            status["adaptive_dataset_size"] = self.adaptive_dataset.size()
            status["enable_rwr"] = self.enable_rwr
            status["rwr"] = dict(rwr_audit)
            if not adaptive_df.empty:
                validate_official_fe_v2_inputs(
                    feature_columns=features,
                    frames={"adaptive_dataset_df": adaptive_df},
                    feature_engineering_contract=feature_engineering_contract,
                    feature_matrix_version=feature_matrix_version,
                )

            train_t0 = time.perf_counter()
            candidate_result = self.retraining_engine.train_candidate_model(
                original_training_df=original_training_df,
                adaptive_dataset_df=adaptive_df,
                validation_df=validation_df,
                feature_columns=features,
                target_column=target,
            )
            train_elapsed = time.perf_counter() - train_t0
            status["candidate_created"] = True
            status["model_family"] = str(
                candidate_result.get("model_family", ADAPTIVE_MODEL_FAMILY)
            )
            self._attach_ppaw_audit(status, candidate_result.get("ppaw"))
            self._attach_retrain_metrics(
                status,
                retraining_duration=train_elapsed,
                candidate_training_size=candidate_result.get("training_size"),
                candidate_validation_metrics=candidate_result.get("metrics"),
            )
            self._last_candidate_model = candidate_result["candidate_model"]

            comparison = self.model_comparator.compare_models(
                current_model_metrics=resolved_baseline_metrics,
                candidate_model_metrics=candidate_result["metrics"],
            )
            status["comparison_summary"] = dict(comparison)

            if not comparison["candidate_is_better"]:
                status["candidate_rejected"] = True
                status["candidate_promoted"] = False
                if self.enable_magg:
                    self._mark_retrain_attempt()
                # MAGG audit fields were attached before training using the
                # pre-checkpoint growth that authorised this retrain.
                self._persist_cycle_artefacts(
                    status,
                    artefact_paths=artefact_paths,
                    extras={
                        "fe_provenance": fe_provenance,
                        "candidate_model_family": candidate_result.get("model_family"),
                        **({"magg": gate} if self.enable_magg else {}),
                        **(
                            {"ppaw": candidate_result["ppaw"]}
                            if candidate_result.get("ppaw") is not None
                            else {}
                        ),
                    },
                )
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
                "model_family": candidate_result.get("model_family"),
                "feature_engineering_contract": REQUIRED_FEATURE_ENGINEERING_CONTRACT,
                "feature_matrix_version": REQUIRED_FEATURE_MATRIX_VERSION,
                "authoritative_model_artefact": AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
            }
            deployment = self.version_manager.promote_candidate(
                candidate_model=candidate_result["candidate_model"],
                candidate_metrics=candidate_result["metrics"],
                training_df=combined_training,
                feature_columns=features,
                adaptive_sample_count=candidate_result["adaptive_sample_count"],
                base_training_sample_count=len(original_training_df),
                promotion_reason=promotion_reason,
                model_family=str(
                    candidate_result.get("model_family", ADAPTIVE_MODEL_FAMILY)
                ),
            )
            status["candidate_promoted"] = True
            status["candidate_rejected"] = False
            status["deployment_summary"] = dict(deployment)
            status["current_model_version"] = deployment["version"]
            if self.enable_magg:
                self._mark_retrain_attempt()
            # Keep pre-training MAGG audit (growth that allowed this attempt).

            if self.persist_experiment_artefacts:
                promo_path = self.experiment_recorder.record_promotion(
                    deployment,
                    extras={
                        "comparison": dict(comparison),
                        "fe_provenance": fe_provenance,
                    },
                )
                artefact_paths["promotion_metadata"] = str(promo_path)

            self._persist_cycle_artefacts(
                status,
                artefact_paths=artefact_paths,
                extras={
                    "fe_provenance": fe_provenance,
                    **({"magg": gate} if self.enable_magg else {}),
                    **(
                        {"ppaw": candidate_result["ppaw"]}
                        if candidate_result.get("ppaw") is not None
                        else {}
                    ),
                },
            )
            return status
        except FeatureContractError as exc:
            logger.exception("Adaptive cycle aborted: FE contract validation failed.")
            status["error"] = str(exc)
            status["candidate_promoted"] = False
            status["current_model_version"] = self._safe_current_version()
            self._persist_cycle_artefacts(
                status,
                artefact_paths=artefact_paths,
                extras={"failure": "feature_contract"},
            )
            return status
        except Exception as exc:  # noqa: BLE001 - orchestration boundary
            logger.exception("Adaptive cycle failed; deployed model preserved.")
            status["error"] = str(exc)
            status["retraining_triggered"] = bool(
                status.get("retraining_triggered", False)
            )
            status["candidate_promoted"] = False
            status["current_model_version"] = self._safe_current_version()
            self._persist_cycle_artefacts(
                status,
                artefact_paths=artefact_paths,
                extras={"failure": "exception"},
            )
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
            "feature_engineering_contract": REQUIRED_FEATURE_ENGINEERING_CONTRACT,
            "feature_matrix_version": REQUIRED_FEATURE_MATRIX_VERSION,
            "model_family": ADAPTIVE_MODEL_FAMILY,
            "artefact_paths": None,
            "error": None,
        }

    def _attach_magg_audit(
        self,
        status: AdaptivePipelineStatus,
        *,
        gate_checked: bool,
        retrain_allowed: bool,
        suppressed: bool,
        suppression_reason: str | None,
    ) -> None:
        """Attach MAGG audit fields when enabled; no-op for Experiment A."""
        if not self.enable_magg:
            return
        adaptive_n = int(self.adaptive_dataset.size())
        last = self.last_retrain_attempt_adaptive_size
        growth = None if last is None else adaptive_n - int(last)
        status["enable_magg"] = True
        status["gate_checked"] = bool(gate_checked)
        status["adaptive_dataset_size"] = adaptive_n
        status["last_retrain_adaptive_size"] = last
        status["growth_since_last_retrain"] = growth
        status["gate_threshold"] = int(self.min_adaptive_growth_for_retrain)
        status["retrain_allowed"] = bool(retrain_allowed)
        status["retrain_suppressed_by_growth_gate"] = bool(suppressed)
        status["suppression_reason"] = suppression_reason

    def _attach_ppaw_audit(
        self,
        status: AdaptivePipelineStatus,
        ppaw: Any,
    ) -> None:
        """Attach Experiment C PPAW diagnostics when present on the candidate."""
        enable = bool(getattr(self.retraining_engine, "enable_ppaw", False))
        status["enable_ppaw"] = enable
        if ppaw is None:
            status["ppaw"] = None
            return
        status["ppaw"] = dict(ppaw)

    def _attach_retrain_metrics(
        self,
        status: AdaptivePipelineStatus,
        *,
        retraining_duration: float,
        candidate_training_size: Any,
        candidate_validation_metrics: Any,
    ) -> None:
        """Attach retrain timing and candidate validation metrics after training.

        Always recorded when a candidate is trained (Experiments A/B/C). MAGG no
        longer gates these fields so Experiment C PPAW audits remain complete.
        """
        status["retraining_duration"] = float(retraining_duration)
        status["candidate_training_size"] = (
            None
            if candidate_training_size is None
            else int(candidate_training_size)
        )
        status["candidate_validation_metrics"] = (
            None
            if candidate_validation_metrics is None
            else dict(candidate_validation_metrics)
        )

    def _evaluate_growth_gate(self) -> dict[str, Any]:
        """Decide whether MAGG allows retraining after drift was detected.

        When ``enable_magg`` is False, always allows retraining (Experiment A).
        When enabled, allows the first retrain attempt unconditionally, then
        requires at least ``min_adaptive_growth_for_retrain`` new adaptive
        samples since the previous attempt.
        """
        adaptive_n = int(self.adaptive_dataset.size())
        last = self.last_retrain_attempt_adaptive_size
        if last is None:
            growth: int | None = None
        else:
            growth = adaptive_n - int(last)

        if not self.enable_magg:
            return {
                "allowed": True,
                "enable_magg": False,
                "adaptive_dataset_size": adaptive_n,
                "last_retrain_attempt_adaptive_size": last,
                "adaptive_growth_since_last_retrain": growth,
                "min_adaptive_growth_for_retrain": self.min_adaptive_growth_for_retrain,
                "reason": "MAGG disabled (Experiment A behaviour)",
            }

        if last is None:
            return {
                "allowed": True,
                "enable_magg": True,
                "adaptive_dataset_size": adaptive_n,
                "last_retrain_attempt_adaptive_size": last,
                "adaptive_growth_since_last_retrain": growth,
                "min_adaptive_growth_for_retrain": self.min_adaptive_growth_for_retrain,
                "reason": "First retrain attempt (no prior checkpoint)",
            }

        assert growth is not None
        allowed = growth >= self.min_adaptive_growth_for_retrain
        return {
            "allowed": allowed,
            "enable_magg": True,
            "adaptive_dataset_size": adaptive_n,
            "last_retrain_attempt_adaptive_size": last,
            "adaptive_growth_since_last_retrain": growth,
            "min_adaptive_growth_for_retrain": self.min_adaptive_growth_for_retrain,
            "reason": (
                "Adaptive growth meets MAGG threshold"
                if allowed
                else "Adaptive growth below MAGG threshold"
            ),
        }

    def _mark_retrain_attempt(self) -> None:
        """Record adaptive dataset size after a completed retrain attempt."""
        self.last_retrain_attempt_adaptive_size = int(self.adaptive_dataset.size())
        logger.debug(
            "Recorded MAGG retrain checkpoint | adaptive_n=%d",
            self.last_retrain_attempt_adaptive_size,
        )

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

    def _verified_sample_stats(self) -> dict[str, Any]:
        """Summarise verified adaptive / window sample counts for artefacts."""
        rows = self.adaptive_dataset.get_verified_dataset()
        labels = [int(row["verified_label"]) for row in rows] if rows else []
        return {
            "adaptive_dataset_size": self.adaptive_dataset.size(),
            "window_size_configured": self.sliding_window.window_size,
            "window_count": self.sliding_window.size(),
            "window_full": self.sliding_window.is_full(),
            "verified_label_positive_count": int(sum(1 for y in labels if y == 1)),
            "verified_label_negative_count": int(sum(1 for y in labels if y == 0)),
            "prediction_log_count": self.prediction_logger.count(),
        }

    def _persist_cycle_artefacts(
        self,
        status: AdaptivePipelineStatus,
        *,
        artefact_paths: dict[str, str],
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        """Optionally write the cycle summary and attach artefact paths."""
        if not self.persist_experiment_artefacts:
            status["artefact_paths"] = dict(artefact_paths) if artefact_paths else None
            return
        path = self.experiment_recorder.record_cycle(
            status,
            extras=extras,
        )
        artefact_paths["cycle_summary"] = str(path)
        status["artefact_paths"] = dict(artefact_paths)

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
