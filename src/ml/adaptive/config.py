"""Configurable constants for the adaptive learning subsystem.

These values define the initial research protocol for Notebook 09 and the
future FastAPI adaptive loop. They are intentionally centralised so
experiments remain reproducible and tunable without editing business logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from src.ml.constants import MODELS_DIR, PROJECT_ROOT, REPORTS_DIR

# ---------------------------------------------------------------------------
# Sliding window and verification gates
# ---------------------------------------------------------------------------

WINDOW_SIZE: Final[int] = 500
MIN_VERIFIED_SAMPLES: Final[int] = 200
CONFIDENCE_THRESHOLD: Final[float] = 0.90

# ---------------------------------------------------------------------------
# Drift detection thresholds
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
    "ADAPTIVE_REPORT_DIR",
    "ARCHIVE_MODEL_DIR",
    "CONFIDENCE_THRESHOLD",
    "DEPLOYED_MODEL_DIR",
    "INITIAL_MODEL_VERSION",
    "KS_ALPHA",
    "KS_PVALUE_THRESHOLD",
    "MIN_VERIFIED_SAMPLES",
    "MODEL_VERSION_PREFIX",
    "PERFORMANCE_DROP_THRESHOLD",
    "PSI_MODERATE_THRESHOLD",
    "PSI_THRESHOLD",
    "WINDOW_SIZE",
]
