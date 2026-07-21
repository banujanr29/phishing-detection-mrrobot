"""Frozen configuration for the URL machine-learning pipeline.

Centralises reproducibility seeds, column contracts, dataset paths, and
report locations used by Notebooks 06–09 and the FastAPI service.

Feature column names are imported from the frozen Feature Engineering
package so Catalog v2 remains the single source of truth.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

from src.feature_engineering.constants import (
    APPROVED_MODEL_FEATURES,
    CATALOG_VERSION,
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_FILENAME,
    FEATURE_MATRIX_V1_FILENAME,
    FEATURE_MATRIX_VERSION,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reproducibility and execution modes
# ---------------------------------------------------------------------------
# DEVELOPMENT_MODE defaults to False (full training set). Notebooks must pass
# development_mode=True explicitly when a train subsample is intentional.

RANDOM_STATE: Final[int] = 42

# Production default: full training set. Notebooks must opt into development
# sampling explicitly via ``load_ml_datasets(development_mode=True)``.
DEVELOPMENT_MODE: Final[bool] = False
DEVELOPMENT_SAMPLE_SIZE: Final[int] = 100_000

ML_PACKAGE_VERSION: Final[str] = "1.1.0"

# ---------------------------------------------------------------------------
# Column contracts
# ---------------------------------------------------------------------------

TARGET_COLUMN: Final[str] = "label"

# Metadata retained in ML CSVs for audit / API / demo — never model inputs.
METADATA_COLUMNS: Final[tuple[str, ...]] = (
    "url",
    "source",
)

# Alias matching the Notebook 05 / user specification wording.
IDENTITY_COLUMNS: Final[tuple[str, ...]] = METADATA_COLUMNS

MODEL_FEATURE_COLUMNS: Final[tuple[str, ...]] = APPROVED_MODEL_FEATURES

REQUIRED_ML_COLUMNS: Final[tuple[str, ...]] = (
    *METADATA_COLUMNS,
    TARGET_COLUMN,
    *MODEL_FEATURE_COLUMNS,
)

POSITIVE_LABEL: Final[int] = 1
NEGATIVE_LABEL: Final[int] = 0

# ---------------------------------------------------------------------------
# Path helpers (resolved relative to repository root)
# ---------------------------------------------------------------------------


def get_project_root() -> Path:
    """Return the repository root directory.

    Returns:
        Absolute path to the project root (parent of ``src/``).
    """
    return Path(__file__).resolve().parents[2]


PROJECT_ROOT: Final[Path] = get_project_root()

DATASETS_DIR: Final[Path] = PROJECT_ROOT / "datasets"
ML_DATA_DIR: Final[Path] = DATASETS_DIR / "ml"
# Archived FE v1 ML splits (historical baseline; do not train FE v2 models from these).
ML_FE_V1_DATA_DIR: Final[Path] = DATASETS_DIR / "ml_fe_v1"
PROCESSED_URLS_DIR: Final[Path] = DATASETS_DIR / "processed" / "urls"

TRAIN_CSV_PATH: Final[Path] = ML_DATA_DIR / "train.csv"
VALIDATION_CSV_PATH: Final[Path] = ML_DATA_DIR / "validation.csv"
TEST_CSV_PATH: Final[Path] = ML_DATA_DIR / "test.csv"
DEMO_STREAM_CSV_PATH: Final[Path] = ML_DATA_DIR / "demo_stream.csv"

FEATURE_MATRIX_CSV_PATH: Final[Path] = PROCESSED_URLS_DIR / FEATURE_MATRIX_FILENAME
FEATURE_MATRIX_V1_CSV_PATH: Final[Path] = PROCESSED_URLS_DIR / FEATURE_MATRIX_V1_FILENAME

REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
BASELINES_REPORT_DIR: Final[Path] = REPORTS_DIR / "baselines"
TUNING_REPORT_DIR: Final[Path] = REPORTS_DIR / "tuning"
EVALUATION_REPORT_DIR: Final[Path] = REPORTS_DIR / "evaluation"

MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
BASELINES_MODEL_DIR: Final[Path] = MODELS_DIR / "baselines"
TUNED_MODEL_DIR: Final[Path] = MODELS_DIR / "tuned"
# Archived FE v1 champion (historical baseline).
TUNED_MODEL_FE_V1_DIR: Final[Path] = MODELS_DIR / "archive" / "fe_v1" / "tuned"
# FE v2 deployment champion (Notebook 07 selection protocol on FE v2 splits).
CHAMPION_MODEL_NAME: Final[str] = "XGBoost"
CHAMPION_BUNDLE_PATH: Final[Path] = (
    TUNED_MODEL_DIR / CHAMPION_MODEL_NAME / "model_bundle.joblib"
)
EXPERIMENTS_DIR: Final[Path] = PROJECT_ROOT / "experiments"

# Notebook 07 default search protocol (reproducible, intentionally modest).
TUNING_CV_FOLDS: Final[int] = 3
TUNING_N_ITER: Final[int] = 25
TUNING_SCORING: Final[str] = "f1"
TUNING_N_JOBS: Final[int] = -1

# Re-export FE version identifiers for experiment provenance.
__all__ = [
    "APPROVED_MODEL_FEATURES",
    "BASELINES_MODEL_DIR",
    "BASELINES_REPORT_DIR",
    "CATALOG_VERSION",
    "CHAMPION_BUNDLE_PATH",
    "CHAMPION_MODEL_NAME",
    "DEMO_STREAM_CSV_PATH",
    "DEVELOPMENT_MODE",
    "DEVELOPMENT_SAMPLE_SIZE",
    "EVALUATION_REPORT_DIR",
    "EXPERIMENTS_DIR",
    "FEATURE_ENGINEERING_CONTRACT",
    "FEATURE_MATRIX_CSV_PATH",
    "FEATURE_MATRIX_FILENAME",
    "FEATURE_MATRIX_V1_CSV_PATH",
    "FEATURE_MATRIX_V1_FILENAME",
    "FEATURE_MATRIX_VERSION",
    "IDENTITY_COLUMNS",
    "METADATA_COLUMNS",
    "ML_DATA_DIR",
    "ML_FE_V1_DATA_DIR",
    "ML_PACKAGE_VERSION",
    "MODEL_FEATURE_COLUMNS",
    "MODELS_DIR",
    "NEGATIVE_LABEL",
    "POSITIVE_LABEL",
    "PROCESSED_URLS_DIR",
    "PROJECT_ROOT",
    "RANDOM_STATE",
    "REPORTS_DIR",
    "REQUIRED_ML_COLUMNS",
    "TARGET_COLUMN",
    "TEST_CSV_PATH",
    "TRAIN_CSV_PATH",
    "TUNED_MODEL_DIR",
    "TUNED_MODEL_FE_V1_DIR",
    "TUNING_CV_FOLDS",
    "TUNING_N_ITER",
    "TUNING_N_JOBS",
    "TUNING_REPORT_DIR",
    "TUNING_SCORING",
    "VALIDATION_CSV_PATH",
    "get_project_root",
]

logger.debug(
    "ml.constants loaded (package=%s, catalog=%s, fe=%s, features=%d)",
    ML_PACKAGE_VERSION,
    CATALOG_VERSION,
    FEATURE_ENGINEERING_CONTRACT,
    len(MODEL_FEATURE_COLUMNS),
)
