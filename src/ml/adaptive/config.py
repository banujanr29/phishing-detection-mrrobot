"""Configurable constants for the adaptive learning subsystem.

Frozen research protocol (Notebook 09)
--------------------------------------
* Feature engineering: FE v2 shared URL canonicalization
  (``REQUIRED_FEATURE_ENGINEERING_CONTRACT`` / ``REQUIRED_FEATURE_MATRIX_VERSION``).
* Deployed / adaptive model family: XGBoost (NB07 FE v2 champion).
* Drift trigger (conjunctive): PSI AND KS AND Performance.
* Promotion rule: candidate validation F1 > current F1.
* Sliding window: last ``WINDOW_SIZE`` (500) verified samples for drift detection.
* Retraining dataset: original training dataset ∪ entire adaptive dataset.
* Evaluation cadence: caller-driven (Notebook 09 decides when to call
  ``evaluate_adaptive_cycle``); the framework does not auto-schedule cycles.

These values are intentionally centralised so experiments remain reproducible
and tunable without editing business logic. Do not change the frozen protocol
above without an explicit research decision.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.ml.constants import (
    CHAMPION_MODEL_NAME,
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_VERSION,
    MODELS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)

# ---------------------------------------------------------------------------
# Feature Engineering contract (must match serving/training feature generation)
# Adaptive modules do not extract features; callers must supply FE v2 vectors.
# Mixing FE v1 and FE v2 feature frames is forbidden.
# ---------------------------------------------------------------------------

REQUIRED_FEATURE_ENGINEERING_CONTRACT: Final[str] = FEATURE_ENGINEERING_CONTRACT
REQUIRED_FEATURE_MATRIX_VERSION: Final[str] = FEATURE_MATRIX_VERSION

# ---------------------------------------------------------------------------
# Model family (aligned with NB07 FE v2 supervised champion)
# ---------------------------------------------------------------------------

ADAPTIVE_MODEL_FAMILY: Final[str] = CHAMPION_MODEL_NAME  # "XGBoost"
# Authoritative on-disk artefact under models/deployed/ (see VersionManager).
AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT: Final[str] = "current_model.joblib"
# Mirror filename kept byte-identical to the authoritative artefact after every
# promotion / bootstrap so dual-path serving cannot diverge.
DEPLOYED_MODEL_MIRROR_ARTEFACT: Final[str] = "champion.joblib"

# ---------------------------------------------------------------------------
# Sliding window
# ---------------------------------------------------------------------------

WINDOW_SIZE: Final[int] = 500

# ---------------------------------------------------------------------------
# Reserved future gates (intentionally UNUSED by the current adaptive protocol)
# ---------------------------------------------------------------------------
# These constants are retained for configuration completeness and possible
# post-dissertation / FastAPI work. They are NOT applied by DriftDetector,
# SlidingWindowManager, VerificationService, or AdaptiveLearningPipeline.
# Enabling them would change the verified-sample data-generating process and
# must be treated as a new experimental factor, not a silent default.
#
# MIN_VERIFIED_SAMPLES: reserved minimum verified-sample count for future
#     early-cycle guards. Currently superseded by WINDOW_SIZE (evaluation only
#     runs when the sliding window is full).
# CONFIDENCE_THRESHOLD: reserved prediction-confidence filter for future work.
#     Currently unused; PredictionRecord.confidence is recorded but not gated.
# ---------------------------------------------------------------------------

MIN_VERIFIED_SAMPLES: Final[int] = 200
CONFIDENCE_THRESHOLD: Final[float] = 0.90

# ---------------------------------------------------------------------------
# Experiment B — Minimum Adaptive Growth Gate (MAGG)
# ---------------------------------------------------------------------------
# Optional pre-retraining control (docs/Pre_Retraining_Gate_Recommendation.md).
# Does NOT modify FE v2, XGBoost, drift detection, promotion, retrain corpus,
# window size, or evaluation cadence.
#
# When ENABLE_MAGG is False (default): behaviour matches Experiment A —
# every drift-positive cycle may retrain immediately.
# When ENABLE_MAGG is True: after drift is detected, retraining is allowed
# only if adaptive_dataset.size() has grown by at least
# MIN_ADAPTIVE_GROWTH_FOR_RETRAIN since the previous retrain attempt
# (reject or promote). First attempt (no prior checkpoint) always passes.
# ---------------------------------------------------------------------------

ENABLE_MAGG: Final[bool] = False
MIN_ADAPTIVE_GROWTH_FOR_RETRAIN: Final[int] = 2000

# ---------------------------------------------------------------------------
# Experiment C — Prior-Preserving Adaptive Weighting (PPAW-Exact)
# ---------------------------------------------------------------------------
# Authority: docs/Experiment_C_PPAW_Mathematical_Design.md
# Changes ONLY the sample_weight vector passed into XGBoost fit.
# Does NOT modify FE v2, XGBoost hyperparameters, drift, promotion, or
# retrain corpus membership (original train ∪ all adaptive rows retained).
#
# ENABLE_PPAW default True for Experiment C. Set False to recover the
# unweighted Experiment A/B training path.
# PPAW_TARGET_PRIOR is the frozen empirical validation phishing rate from
# datasets/ml/validation.csv (FE v2 freeze): 6515 / 106359.
# ---------------------------------------------------------------------------

ENABLE_PPAW: Final[bool] = True
PPAW_TARGET_PRIOR: Final[float] = 0.06125480683346026
PPAW_TARGET_ADAPTIVE_SHARE: Final[float] = 0.15
PPAW_MIN_ADAPTIVE_ROWS: Final[int] = 500
PPAW_WEIGHT_DYNAMISM_CAP: Final[float] = 10_000.0

# ---------------------------------------------------------------------------
# Experiment D — Recent-Window Retraining (RWR)
# ---------------------------------------------------------------------------
# When ENABLE_RWR is True, candidate training uses only the most recent
# RWR_WINDOW_SIZE adaptive samples (insertion order). Full adaptive history
# remains stored; only the training corpus is windowed.
# Default False preserves Experiment A/B/C unwindowed behaviour.
# ---------------------------------------------------------------------------

ENABLE_RWR: Final[bool] = False
RWR_WINDOW_SIZE: Final[int] = 10_000

# ---------------------------------------------------------------------------
# Experiment E — Dual-Distribution Adaptive Promotion (DDAP)
# ---------------------------------------------------------------------------
# Pre-registered in reports/experiment_e/dev/preregistration.md (Phase 1).
# Default False preserves Experiments A–D behaviour when unset.
# ---------------------------------------------------------------------------

ENABLE_DDAP: Final[bool] = False
DDAP_RECENT_HOLDOUT_SIZE: Final[int] = 500
DDAP_STABILITY_F1_TOLERANCE: Final[float] = 0.004945
DDAP_RWR_WINDOW_SIZE: Final[int] = 10_000
DDAP_ENABLE_FPR_GUARD: Final[bool] = False

# ---------------------------------------------------------------------------
# Drift detection thresholds (frozen conjunctive protocol)
# ---------------------------------------------------------------------------

PSI_MODERATE_THRESHOLD: Final[float] = 0.10
PSI_THRESHOLD: Final[float] = 0.25
KS_ALPHA: Final[float] = 0.05
KS_PVALUE_THRESHOLD: Final[float] = KS_ALPHA
PERFORMANCE_DROP_THRESHOLD: Final[float] = 0.05

# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

MODEL_VERSION_PREFIX: Final[str] = "v"
INITIAL_MODEL_VERSION: Final[str] = f"{MODEL_VERSION_PREFIX}1.0"

# ---------------------------------------------------------------------------
# Artefact locations (aligned with repository layout)
# ---------------------------------------------------------------------------

ADAPTIVE_REPORT_DIR: Final[Path] = REPORTS_DIR / "adaptive"
ADAPTIVE_MODEL_DIR: Final[Path] = MODELS_DIR / "adaptive"
ADAPTIVE_DATA_DIR: Final[Path] = PROJECT_ROOT / "datasets" / "adaptive"
DEPLOYED_MODEL_DIR: Final[Path] = MODELS_DIR / "deployed"
ARCHIVE_MODEL_DIR: Final[Path] = MODELS_DIR / "archive"

__all__ = [
    "ADAPTIVE_DATA_DIR",
    "ADAPTIVE_MODEL_DIR",
    "ADAPTIVE_MODEL_FAMILY",
    "ADAPTIVE_REPORT_DIR",
    "ARCHIVE_MODEL_DIR",
    "AUTHORITATIVE_DEPLOYED_MODEL_ARTEFACT",
    "CONFIDENCE_THRESHOLD",
    "DEPLOYED_MODEL_DIR",
    "DEPLOYED_MODEL_MIRROR_ARTEFACT",
    "ENABLE_MAGG",
    "ENABLE_PPAW",
    "ENABLE_RWR",
    "RWR_WINDOW_SIZE",
    "ENABLE_DDAP",
    "DDAP_RECENT_HOLDOUT_SIZE",
    "DDAP_STABILITY_F1_TOLERANCE",
    "DDAP_RWR_WINDOW_SIZE",
    "DDAP_ENABLE_FPR_GUARD",
    "INITIAL_MODEL_VERSION",
    "KS_ALPHA",
    "KS_PVALUE_THRESHOLD",
    "MIN_ADAPTIVE_GROWTH_FOR_RETRAIN",
    "MIN_VERIFIED_SAMPLES",
    "MODEL_VERSION_PREFIX",
    "PERFORMANCE_DROP_THRESHOLD",
    "PPAW_MIN_ADAPTIVE_ROWS",
    "PPAW_TARGET_ADAPTIVE_SHARE",
    "PPAW_TARGET_PRIOR",
    "PPAW_WEIGHT_DYNAMISM_CAP",
    "PSI_MODERATE_THRESHOLD",
    "PSI_THRESHOLD",
    "REQUIRED_FEATURE_ENGINEERING_CONTRACT",
    "REQUIRED_FEATURE_MATRIX_VERSION",
    "WINDOW_SIZE",
]
