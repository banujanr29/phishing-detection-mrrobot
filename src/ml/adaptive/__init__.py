"""Adaptive learning package for Notebook 09 and FastAPI reuse.

This package provides the architectural foundation for continuous
verification, drift-aware monitoring, and controlled model updates.
Business logic stays here; notebooks and API routes only orchestrate.

Frozen research protocol
------------------------
* FE v2 preprocessing (callers supply canonical Catalog v2 features)
* XGBoost adaptive retraining (NB07 champion family / hyperparameters)
* Drift: PSI AND KS AND Performance
* Promotion: candidate F1 > current F1
* Window: last 500 verified samples (detection only)
* Retrain corpus: original train ∪ entire adaptive dataset
* Cadence: caller-driven ``evaluate_adaptive_cycle``
* Authority: ``current_model.joblib`` (``champion.joblib`` is an identical mirror)
* Experiment B (optional): MAGG — disabled by default (``ENABLE_MAGG=False``)
* Experiment C (PPAW): Prior-Preserving Adaptive Weighting — enabled by
  default (``ENABLE_PPAW=True``); changes only ``sample_weight``
"""

from __future__ import annotations

from src.ml.adaptive.adaptive_dataset import AdaptiveDatasetManager
from src.ml.adaptive.adaptive_pipeline import (
    AdaptiveLearningPipeline,
    AdaptivePipeline,
    AdaptivePipelineStatus,
)
from src.ml.adaptive.config import (
    ADAPTIVE_DATA_DIR,
    ADAPTIVE_MODEL_DIR,
    ADAPTIVE_MODEL_FAMILY,
    ADAPTIVE_REPORT_DIR,
    ARCHIVE_MODEL_DIR,
    AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT,
    CONFIDENCE_THRESHOLD,
    DEPLOYED_MODEL_DIR,
    DEPLOYED_MODEL_MIRROR_ARTEFACT,
    ENABLE_MAGG,
    ENABLE_PPAW,
    INITIAL_MODEL_VERSION,
    KS_ALPHA,
    KS_PVALUE_THRESHOLD,
    MIN_ADAPTIVE_GROWTH_FOR_RETRAIN,
    MIN_VERIFIED_SAMPLES,
    MODEL_VERSION_PREFIX,
    PERFORMANCE_DROP_THRESHOLD,
    PPAW_MIN_ADAPTIVE_ROWS,
    PPAW_TARGET_ADAPTIVE_SHARE,
    PPAW_TARGET_PRIOR,
    PPAW_WEIGHT_DYNAMISM_CAP,
    PSI_MODERATE_THRESHOLD,
    PSI_THRESHOLD,
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
    WINDOW_SIZE,
)
from src.ml.adaptive.drift_detector import DriftDecision, DriftDetector
from src.ml.adaptive.experiment_recorder import AdaptiveExperimentRecorder
from src.ml.adaptive.feature_contract import (
    FeatureContractError,
    validate_feature_mapping,
    validate_official_fe_v2_inputs,
)
from src.ml.adaptive.ks_test import DatasetKSSummary, FeatureKSResult, KSTestCalculator
from src.ml.adaptive.model_comparator import ModelComparator, ModelComparisonResult
from src.ml.adaptive.models import PredictionRecord, VerificationStatus, VersionMetadata
from src.ml.adaptive.performance_monitor import PerformanceMetrics, PerformanceMonitor
from src.ml.adaptive.prediction_logger import PredictionLogger
from src.ml.adaptive.psi import DatasetPSISummary, PSICalculator, PSILevel
from src.ml.adaptive.retraining_engine import (
    DEFAULT_ADAPTIVE_MODEL_FAMILY,
    CandidateMetrics,
    CandidateTrainingResult,
    RetrainingEngine,
)
from src.ml.adaptive.ppaw import (
    PPAWDiagnostics,
    compute_ppaw_sample_weights,
)
from src.ml.adaptive.sliding_window import SlidingWindowManager
from src.ml.adaptive.verification import VerificationService
from src.ml.adaptive.version_manager import DeploymentMetadata, VersionManager

__all__ = [
    "ADAPTIVE_DATA_DIR",
    "ADAPTIVE_MODEL_DIR",
    "ADAPTIVE_MODEL_FAMILY",
    "ADAPTIVE_REPORT_DIR",
    "ARCHIVE_MODEL_DIR",
    "AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT",
    "AdaptiveDatasetManager",
    "AdaptiveExperimentRecorder",
    "AdaptiveLearningPipeline",
    "AdaptivePipeline",
    "AdaptivePipelineStatus",
    "CONFIDENCE_THRESHOLD",
    "CandidateMetrics",
    "CandidateTrainingResult",
    "DEFAULT_ADAPTIVE_MODEL_FAMILY",
    "DEPLOYED_MODEL_DIR",
    "DEPLOYED_MODEL_MIRROR_ARTEFACT",
    "DatasetKSSummary",
    "DatasetPSISummary",
    "DeploymentMetadata",
    "DriftDecision",
    "DriftDetector",
    "ENABLE_MAGG",
    "ENABLE_PPAW",
    "FeatureContractError",
    "FeatureKSResult",
    "INITIAL_MODEL_VERSION",
    "KSTestCalculator",
    "KS_ALPHA",
    "KS_PVALUE_THRESHOLD",
    "MIN_ADAPTIVE_GROWTH_FOR_RETRAIN",
    "MIN_VERIFIED_SAMPLES",
    "MODEL_VERSION_PREFIX",
    "ModelComparator",
    "ModelComparisonResult",
    "PERFORMANCE_DROP_THRESHOLD",
    "PPAWDiagnostics",
    "PPAW_MIN_ADAPTIVE_ROWS",
    "PPAW_TARGET_ADAPTIVE_SHARE",
    "PPAW_TARGET_PRIOR",
    "PPAW_WEIGHT_DYNAMISM_CAP",
    "PSICalculator",
    "PSILevel",
    "PSI_MODERATE_THRESHOLD",
    "PSI_THRESHOLD",
    "PerformanceMetrics",
    "PerformanceMonitor",
    "PredictionLogger",
    "PredictionRecord",
    "REQUIRED_FEATURE_ENGINEERING_CONTRACT",
    "REQUIRED_FEATURE_MATRIX_VERSION",
    "RetrainingEngine",
    "SlidingWindowManager",
    "VerificationService",
    "VerificationStatus",
    "VersionManager",
    "VersionMetadata",
    "WINDOW_SIZE",
    "compute_ppaw_sample_weights",
    "validate_feature_mapping",
    "validate_official_fe_v2_inputs",
]
