"""Adaptive learning package for Notebook 09 and FastAPI reuse.

This package provides the architectural foundation for continuous
verification, drift-aware monitoring, and controlled model updates.
Business logic stays here; notebooks and API routes only orchestrate.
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
    ADAPTIVE_REPORT_DIR,
    ARCHIVE_MODEL_DIR,
    CONFIDENCE_THRESHOLD,
    DEPLOYED_MODEL_DIR,
    INITIAL_MODEL_VERSION,
    KS_ALPHA,
    KS_PVALUE_THRESHOLD,
    MIN_VERIFIED_SAMPLES,
    MODEL_VERSION_PREFIX,
    PERFORMANCE_DROP_THRESHOLD,
    PSI_MODERATE_THRESHOLD,
    PSI_THRESHOLD,
    WINDOW_SIZE,
)
from src.ml.adaptive.drift_detector import DriftDecision, DriftDetector
from src.ml.adaptive.ks_test import DatasetKSSummary, FeatureKSResult, KSTestCalculator
from src.ml.adaptive.model_comparator import ModelComparator, ModelComparisonResult
from src.ml.adaptive.models import PredictionRecord, VerificationStatus, VersionMetadata
from src.ml.adaptive.performance_monitor import PerformanceMetrics, PerformanceMonitor
from src.ml.adaptive.prediction_logger import PredictionLogger
from src.ml.adaptive.psi import DatasetPSISummary, PSICalculator, PSILevel
from src.ml.adaptive.retraining_engine import (
    CandidateMetrics,
    CandidateTrainingResult,
    RetrainingEngine,
)
from src.ml.adaptive.sliding_window import SlidingWindowManager
from src.ml.adaptive.verification import VerificationService
from src.ml.adaptive.version_manager import DeploymentMetadata, VersionManager

__all__ = [
    "ADAPTIVE_DATA_DIR",
    "ADAPTIVE_MODEL_DIR",
    "ADAPTIVE_REPORT_DIR",
    "ARCHIVE_MODEL_DIR",
    "AdaptiveDatasetManager",
    "AdaptiveLearningPipeline",
    "AdaptivePipeline",
    "AdaptivePipelineStatus",
    "CONFIDENCE_THRESHOLD",
    "CandidateMetrics",
    "CandidateTrainingResult",
    "DEPLOYED_MODEL_DIR",
    "DatasetKSSummary",
    "DatasetPSISummary",
    "DeploymentMetadata",
    "DriftDecision",
    "DriftDetector",
    "FeatureKSResult",
    "INITIAL_MODEL_VERSION",
    "KSTestCalculator",
    "KS_ALPHA",
    "KS_PVALUE_THRESHOLD",
    "MIN_VERIFIED_SAMPLES",
    "MODEL_VERSION_PREFIX",
    "ModelComparator",
    "ModelComparisonResult",
    "PERFORMANCE_DROP_THRESHOLD",
    "PSICalculator",
    "PSILevel",
    "PSI_MODERATE_THRESHOLD",
    "PSI_THRESHOLD",
    "PerformanceMetrics",
    "PerformanceMonitor",
    "PredictionLogger",
    "PredictionRecord",
    "RetrainingEngine",
    "SlidingWindowManager",
    "VerificationService",
    "VerificationStatus",
    "VersionManager",
    "VersionMetadata",
    "WINDOW_SIZE",
]
