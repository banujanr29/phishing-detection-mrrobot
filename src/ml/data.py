"""Load and prepare frozen ML datasets for supervised URL modelling.

This module is the **only** place that reads ``datasets/ml/*.csv`` into
feature matrices. It does not scale features, engineer features, train
models, or compute evaluation metrics.

Responsibilities
    1. Load ``train.csv``, ``validation.csv``, and ``test.csv``.
    2. Validate files, schema, identity/target columns, and emptiness.
    3. Build ``X`` / ``y`` for each split using approved model features.
    4. Exclude identity columns (``url``, ``source``) from ``X``.
    5. Optionally subsample the **training** set when development mode is
       explicitly enabled (default is full training data).

Leakage controls
    * Identity columns never appear in ``X``.
    * Development sampling touches training rows only.
    * URL overlap across train / validation / test raises an error.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd

from src.ml.constants import (
    DEVELOPMENT_MODE,
    DEVELOPMENT_SAMPLE_SIZE,
    IDENTITY_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    RANDOM_STATE,
    REQUIRED_ML_COLUMNS,
    TARGET_COLUMN,
    TEST_CSV_PATH,
    TRAIN_CSV_PATH,
    VALIDATION_CSV_PATH,
)

logger = logging.getLogger(__name__)


class DatasetValidationError(ValueError):
    """Raised when an ML dataset fails schema or integrity validation."""


@dataclass(frozen=True)
class FeatureMatrix:
    """Prepared matrices for a single dataset split.

    Attributes:
        X: Model feature frame containing only approved feature columns.
        y: Binary target series aligned row-wise with ``X``.
        metadata: Identity columns retained for audit / API use only.
        name: Split name (``train``, ``validation``, or ``test``).
    """

    X: pd.DataFrame
    y: pd.Series
    metadata: pd.DataFrame
    name: str

    def __post_init__(self) -> None:
        if len(self.X) != len(self.y):
            raise DatasetValidationError(
                f"Split '{self.name}': X/y length mismatch "
                f"({len(self.X)} vs {len(self.y)})."
            )
        if len(self.metadata) != len(self.X):
            raise DatasetValidationError(
                f"Split '{self.name}': metadata/X length mismatch "
                f"({len(self.metadata)} vs {len(self.X)})."
            )
        leaked = [col for col in IDENTITY_COLUMNS if col in self.X.columns]
        if leaked:
            raise DatasetValidationError(
                f"Split '{self.name}': identity columns leaked into X: {leaked}"
            )


@dataclass(frozen=True)
class MlDatasetBundle:
    """Train / validation / test bundle ready for the ML pipeline.

    Access matrices either via nested splits (``bundle.train.X``) or via
    convenience properties (``bundle.X_train``, ``bundle.y_train``, …).
    """

    train: FeatureMatrix
    validation: FeatureMatrix
    test: FeatureMatrix
    development_mode: bool
    feature_columns: tuple[str, ...]
    random_state: int

    @property
    def n_features(self) -> int:
        """Number of approved model features."""
        return len(self.feature_columns)

    @property
    def X_train(self) -> pd.DataFrame:
        """Training feature matrix."""
        return self.train.X

    @property
    def y_train(self) -> pd.Series:
        """Training labels."""
        return self.train.y

    @property
    def X_validation(self) -> pd.DataFrame:
        """Validation feature matrix."""
        return self.validation.X

    @property
    def y_validation(self) -> pd.Series:
        """Validation labels."""
        return self.validation.y

    @property
    def X_test(self) -> pd.DataFrame:
        """Test feature matrix."""
        return self.test.X

    @property
    def y_test(self) -> pd.Series:
        """Test labels."""
        return self.test.y


def _assert_file_exists(path: Path, *, split_name: str) -> None:
    """Raise ``FileNotFoundError`` when a required split file is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required ML dataset file for '{split_name}' does not exist: {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(
            f"Required ML dataset path for '{split_name}' is not a file: {path}"
        )


def validate_ml_dataframe(
    frame: pd.DataFrame,
    *,
    split_name: str,
    required_columns: tuple[str, ...] = REQUIRED_ML_COLUMNS,
    identity_columns: tuple[str, ...] = IDENTITY_COLUMNS,
    target_column: str = TARGET_COLUMN,
    feature_columns: tuple[str, ...] = MODEL_FEATURE_COLUMNS,
) -> None:
    """Validate a loaded ML split against the frozen schema contract.

    Checks performed:
        * Dataset is non-empty.
        * No duplicate column names.
        * All required columns exist.
        * Identity columns exist.
        * Target column exists.
        * No missing values in required columns.
        * Target values are restricted to ``{0, 1}``.
        * Model feature columns are numeric.

    Args:
        frame: Loaded CSV frame.
        split_name: Human-readable split name for error messages.
        required_columns: Full required column set.
        identity_columns: Metadata columns that must never enter ``X``.
        target_column: Label column name.
        feature_columns: Approved model feature names.

    Raises:
        DatasetValidationError: If any validation rule fails.
    """
    if frame.empty:
        raise DatasetValidationError(f"Split '{split_name}' is empty.")

    duplicated = frame.columns[frame.columns.duplicated()].tolist()
    if duplicated:
        raise DatasetValidationError(
            f"Split '{split_name}' has duplicate columns: {duplicated}"
        )

    missing_required = [col for col in required_columns if col not in frame.columns]
    if missing_required:
        raise DatasetValidationError(
            f"Split '{split_name}' missing required columns: {missing_required}"
        )

    missing_identity = [col for col in identity_columns if col not in frame.columns]
    if missing_identity:
        raise DatasetValidationError(
            f"Split '{split_name}' missing identity columns: {missing_identity}"
        )

    if target_column not in frame.columns:
        raise DatasetValidationError(
            f"Split '{split_name}' missing target column '{target_column}'."
        )

    unexpected = sorted(set(frame.columns) - set(required_columns))
    if unexpected:
        logger.warning(
            "Split '%s' has unexpected extra columns (ignored for modelling): %s",
            split_name,
            unexpected,
        )

    null_counts = frame.loc[:, list(required_columns)].isna().sum()
    bad_nulls = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise DatasetValidationError(
            f"Split '{split_name}' contains null values: {bad_nulls.to_dict()}"
        )

    label_values = set(frame[target_column].unique().tolist())
    if not label_values.issubset({0, 1}):
        raise DatasetValidationError(
            f"Split '{split_name}' target values must be {{0, 1}}; got {label_values}"
        )

    non_numeric = [
        col
        for col in feature_columns
        if not pd.api.types.is_numeric_dtype(frame[col])
    ]
    if non_numeric:
        raise DatasetValidationError(
            f"Split '{split_name}' has non-numeric model features: {non_numeric}"
        )

    logger.debug(
        "Split '%s' passed validation (%d rows, %d columns).",
        split_name,
        len(frame),
        frame.shape[1],
    )


def separate_xy(
    frame: pd.DataFrame,
    *,
    split_name: str,
    feature_columns: tuple[str, ...] = MODEL_FEATURE_COLUMNS,
    target_column: str = TARGET_COLUMN,
    identity_columns: tuple[str, ...] = IDENTITY_COLUMNS,
) -> FeatureMatrix:
    """Build ``X`` / ``y`` while removing identity columns from ``X``.

    Only ``feature_columns`` are retained in ``X``. Identity columns are
    stored separately in ``metadata`` for traceability and must not be
    passed to estimators.

    Args:
        frame: Validated split frame.
        split_name: Split identifier.
        feature_columns: Ordered approved model features.
        target_column: Label column.
        identity_columns: Columns excluded from ``X``.

    Returns:
        ``FeatureMatrix`` for the split.

    Raises:
        DatasetValidationError: If column roles overlap or leak.
    """
    overlap = set(feature_columns) & set(identity_columns)
    if overlap:
        raise DatasetValidationError(
            f"Feature/identity overlap is forbidden: {sorted(overlap)}"
        )
    if target_column in feature_columns:
        raise DatasetValidationError(
            f"Target column '{target_column}' must not be a model feature."
        )
    if target_column in identity_columns:
        raise DatasetValidationError(
            f"Target column '{target_column}' must not be listed as identity."
        )

    X = frame.loc[:, list(feature_columns)].copy()
    y = frame.loc[:, target_column].astype(int).copy()
    y.name = target_column
    metadata = frame.loc[:, list(identity_columns)].copy()

    return FeatureMatrix(X=X, y=y, metadata=metadata, name=split_name)


def sample_training_rows(
    frame: pd.DataFrame,
    *,
    n_samples: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Randomly sample training rows without replacement.

    Used only when ``DEVELOPMENT_MODE`` is enabled. Validation and test
    frames must not be passed to this function.

    Args:
        frame: Full training frame.
        n_samples: Requested sample size (capped at ``len(frame)``).
        random_state: Reproducibility seed.

    Returns:
        Sampled training frame with a reset index.

    Raises:
        DatasetValidationError: If ``n_samples`` is not positive.
    """
    if n_samples <= 0:
        raise DatasetValidationError(
            f"DEVELOPMENT_SAMPLE_SIZE must be positive; got {n_samples}"
        )

    if n_samples >= len(frame):
        logger.info(
            "Requested training sample %d >= available %d; using full training set.",
            n_samples,
            len(frame),
        )
        return frame.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    sampled = frame.sample(n=n_samples, random_state=random_state).reset_index(drop=True)
    logger.info(
        "DEVELOPMENT_MODE training sample: %d → %d rows (random_state=%d).",
        len(frame),
        len(sampled),
        random_state,
    )
    return sampled


def load_split_csv(path: Path, *, split_name: str) -> pd.DataFrame:
    """Load and validate one ML CSV split.

    Args:
        path: CSV path.
        split_name: Split identifier used in logs and errors.

    Returns:
        Validated DataFrame.

    Raises:
        FileNotFoundError: If the file is missing.
        DatasetValidationError: If validation fails.
    """
    _assert_file_exists(path, split_name=split_name)
    logger.info("Loading '%s' from %s", split_name, path)
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001 - rewrap as domain error
        raise DatasetValidationError(
            f"Failed to read split '{split_name}' from {path}: {exc}"
        ) from exc

    validate_ml_dataframe(frame, split_name=split_name)
    return frame


def assert_no_url_overlap(splits: Mapping[str, pd.DataFrame]) -> None:
    """Fail fast when the same URL appears in more than one split.

    Args:
        splits: Mapping of split name → frame containing a ``url`` column.

    Raises:
        DatasetValidationError: If any URL intersection is non-empty.
    """
    names = list(splits.keys())
    url_sets = {name: set(df["url"].astype(str)) for name, df in splits.items()}
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = url_sets[left] & url_sets[right]
            if overlap:
                raise DatasetValidationError(
                    f"Data leakage detected: {len(overlap)} URL(s) appear in "
                    f"both '{left}' and '{right}'."
                )


def load_ml_datasets(
    *,
    train_path: Path = TRAIN_CSV_PATH,
    validation_path: Path = VALIDATION_CSV_PATH,
    test_path: Path = TEST_CSV_PATH,
    development_mode: bool | None = None,
    development_sample_size: int | None = None,
    random_state: int = RANDOM_STATE,
    feature_columns: tuple[str, ...] = MODEL_FEATURE_COLUMNS,
) -> MlDatasetBundle:
    """Load, validate, and prepare train / validation / test matrices.

    Preparation steps:
        1. Ensure the three CSV files exist and load them.
        2. Validate schema and integrity for each split.
        3. If development mode is enabled, randomly sample the training
           set only (``development_sample_size``, ``random_state``).
        4. Assert no URL overlap across splits.
        5. Build ``X`` / ``y`` using approved features only; drop identity.

    Args:
        train_path: Path to ``train.csv``.
        validation_path: Path to ``validation.csv``.
        test_path: Path to ``test.csv``.
        development_mode: Override for ``DEVELOPMENT_MODE`` (default
            ``False`` / full training set). Pass ``True`` explicitly in
            notebooks when a stratified-or-random train subsample is wanted.
        development_sample_size: Override for ``DEVELOPMENT_SAMPLE_SIZE``.
        random_state: Seed used for development sampling.
        feature_columns: Ordered approved model feature names.

    Returns:
        ``MlDatasetBundle`` exposing ``X_train``, ``y_train``,
        ``X_validation``, ``y_validation``, ``X_test``, and ``y_test``.

    Raises:
        FileNotFoundError: If any required CSV is missing.
        DatasetValidationError: If validation or leakage checks fail.
    """
    use_dev = DEVELOPMENT_MODE if development_mode is None else development_mode
    sample_size = (
        DEVELOPMENT_SAMPLE_SIZE
        if development_sample_size is None
        else development_sample_size
    )

    if feature_columns != MODEL_FEATURE_COLUMNS:
        logger.warning(
            "Using non-default feature_columns (n=%d). Ensure this matches "
            "Catalog v2 / experiment provenance.",
            len(feature_columns),
        )

    train_df = load_split_csv(train_path, split_name="train")
    validation_df = load_split_csv(validation_path, split_name="validation")
    test_df = load_split_csv(test_path, split_name="test")

    if use_dev:
        logger.warning(
            "DEVELOPMENT_MODE=True: sampling %d training rows with "
            "random_state=%d. Validation and test remain unchanged.",
            sample_size,
            random_state,
        )
        train_df = sample_training_rows(
            train_df,
            n_samples=sample_size,
            random_state=random_state,
        )
    else:
        logger.info("DEVELOPMENT_MODE=False: using full training set (%d rows).", len(train_df))

    assert_no_url_overlap(
        {
            "train": train_df,
            "validation": validation_df,
            "test": test_df,
        }
    )

    bundle = MlDatasetBundle(
        train=separate_xy(
            train_df,
            split_name="train",
            feature_columns=feature_columns,
        ),
        validation=separate_xy(
            validation_df,
            split_name="validation",
            feature_columns=feature_columns,
        ),
        test=separate_xy(
            test_df,
            split_name="test",
            feature_columns=feature_columns,
        ),
        development_mode=use_dev,
        feature_columns=feature_columns,
        random_state=random_state,
    )

    logger.info(
        "Prepared ML datasets | X_train=%s y_train=%d | X_validation=%s "
        "y_validation=%d | X_test=%s y_test=%d | features=%d | identity_excluded=%s | dev=%s",
        bundle.X_train.shape,
        len(bundle.y_train),
        bundle.X_validation.shape,
        len(bundle.y_validation),
        bundle.X_test.shape,
        len(bundle.y_test),
        bundle.n_features,
        list(IDENTITY_COLUMNS),
        use_dev,
    )
    return bundle
