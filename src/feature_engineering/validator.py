"""Feature validation quality gate for Feature Catalog v2 / Notebook 04.

Validates schema lock, dtypes, missingness, ranges, and cross-feature
consistency for Approved engineered features. This module never computes,
modifies, or repairs feature values.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Final, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .constants import (
    APPROVED_MODEL_FEATURES,
    CATALOG_VERSION,
    CORE_KEYWORDS,
    EXPECTED_FEATURE_MATRIX_COLUMNS,
    IDENTITY_COLUMNS,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Frozen type / range contracts derived from Catalog v2 + FE Design
# ---------------------------------------------------------------------------

INTEGER_FEATURES: Final[tuple[str, ...]] = (
    "url_length",
    "num_dots",
    "num_digits",
    "num_hyphens",
    "num_underscores",
    "domain_length",
    "keyword_hit_count",
)

BOOLEAN_FEATURES: Final[tuple[str, ...]] = (
    "has_at_symbol",
    "has_ip_address",
    "kw_login",
    "kw_verify",
    "kw_secure",
    "kw_account",
    "kw_update",
    "kw_bank",
    "kw_password",
)

FLOAT_FEATURES: Final[tuple[str, ...]] = (
    "digit_ratio",
    "alpha_ratio",
)

KEYWORD_FLAG_FEATURES: Final[tuple[str, ...]] = tuple(
    f"kw_{keyword}" for keyword in CORE_KEYWORDS
)

_MAX_KEYWORD_HITS: Final[int] = len(CORE_KEYWORDS)
_RATIO_SUM_TOLERANCE: Final[float] = 1e-9


def _empty_report() -> dict[str, Any]:
    """Return a blank machine-readable validation report."""
    return {
        "passed": True,
        "catalog_version": CATALOG_VERSION,
        "errors": [],
        "warnings": [],
        "checks": {},
    }


def _fail(report: dict[str, Any], message: str, *, log_errors: bool = True) -> None:
    """Append an error and mark the report as failed.

    Args:
        report: Mutable validation report.
        message: Human-readable error description.
        log_errors: Whether to emit the message through the logger.
    """
    report["passed"] = False
    report["errors"].append(message)
    if log_errors:
        logger.error(message)


def _warn(report: dict[str, Any], message: str, *, log_errors: bool = True) -> None:
    """Append a non-fatal warning.

    Args:
        report: Mutable validation report.
        message: Human-readable warning description.
        log_errors: Whether to emit the message through the logger.
    """
    report["warnings"].append(message)
    if log_errors:
        logger.warning(message)


def _is_bool_value(value: object) -> bool:
    """Return True if ``value`` is a boolean (not a general integer)."""
    return isinstance(value, (bool, np.bool_))


def _is_int_value(value: object) -> bool:
    """Return True if ``value`` is an integer and not a boolean."""
    if _is_bool_value(value):
        return False
    return isinstance(value, (int, np.integer))


def _is_float_value(value: object) -> bool:
    """Return True if ``value`` is a floating-point number."""
    if _is_bool_value(value):
        return False
    return isinstance(value, (float, np.floating)) and math.isfinite(float(value))


def _is_missing(value: object) -> bool:
    """Return True if ``value`` is null / NA / NaN."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _as_bool(value: object) -> bool:
    """Cast a validated boolean-like value to ``bool``."""
    return bool(value)

def _validate_mapping_type(features: object, name: str) -> Mapping[str, Any]:
    """Ensure ``features`` is a mapping.

    Args:
        features: Candidate feature payload.
        name: Argument name for error messages.

    Returns:
        The validated mapping.

    Raises:
        TypeError: If ``features`` is not a mapping.
    """
    if not isinstance(features, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(features).__name__}")
    return features


def _validate_schema_keys(
    keys: Iterable[str],
    expected: Sequence[str],
    report: dict[str, Any],
    *,
    enforce_order: bool,
    context: str,
    log_errors: bool = True,
) -> None:
    """Validate exact key set (and optionally order) against a frozen schema.

    Args:
        keys: Observed feature / column names.
        expected: Frozen expected names.
        report: Mutable validation report.
        enforce_order: If True, require exact sequence equality.
        context: Label for error messages.
        log_errors: Whether to emit failures through the logger.
    """
    observed = list(keys)
    expected_list = list(expected)
    observed_set = set(observed)
    expected_set = set(expected_list)

    missing = sorted(expected_set - observed_set)
    unexpected = sorted(observed_set - expected_set)

    report["checks"][f"{context}_missing"] = missing
    report["checks"][f"{context}_unexpected"] = unexpected

    if missing:
        _fail(
            report,
            f"{context}: missing required features/columns: {missing}",
            log_errors=log_errors,
        )
    if unexpected:
        _fail(
            report,
            f"{context}: unexpected features/columns: {unexpected}",
            log_errors=log_errors,
        )

    if enforce_order and not missing and not unexpected and observed != expected_list:
        _fail(
            report,
            f"{context}: column order mismatch; expected {expected_list}, got {observed}",
            log_errors=log_errors,
        )
        report["checks"][f"{context}_order_ok"] = False
    else:
        report["checks"][f"{context}_order_ok"] = (
            observed == expected_list if enforce_order else True
        )


def _validate_model_feature_values(
    features: Mapping[str, Any],
    report: dict[str, Any],
    *,
    context: str,
    log_errors: bool = True,
) -> None:
    """Validate types, ranges, and cross-feature rules for model features.

    Args:
        features: Approved model feature mapping (may contain extras; schema
            should already have been checked).
        report: Mutable validation report.
        context: Label for error messages (e.g. row index).
        log_errors: Whether to emit failures through the logger.
    """
    for name in APPROVED_MODEL_FEATURES:
        if name not in features:
            continue
        if _is_missing(features[name]):
            _fail(
                report,
                f"{context}: feature '{name}' is missing/null",
                log_errors=log_errors,
            )

    for name in INTEGER_FEATURES:
        if name not in features or _is_missing(features[name]):
            continue
        value = features[name]
        if not _is_int_value(value):
            _fail(
                report,
                f"{context}: feature '{name}' must be int, got "
                f"{type(value).__name__}={value!r}",
                log_errors=log_errors,
            )
            continue
        if int(value) < 0:
            _fail(
                report,
                f"{context}: feature '{name}' must be non-negative, got {value}",
                log_errors=log_errors,
            )

    for name in BOOLEAN_FEATURES:
        if name not in features or _is_missing(features[name]):
            continue
        value = features[name]
        if not _is_bool_value(value):
            _fail(
                report,
                f"{context}: feature '{name}' must be bool, got "
                f"{type(value).__name__}={value!r}",
                log_errors=log_errors,
            )

    for name in FLOAT_FEATURES:
        if name not in features or _is_missing(features[name]):
            continue
        value = features[name]
        if not _is_float_value(value):
            _fail(
                report,
                f"{context}: feature '{name}' must be float, got "
                f"{type(value).__name__}={value!r}",
                log_errors=log_errors,
            )
            continue
        numeric = float(value)
        if numeric < 0.0 or numeric > 1.0:
            _fail(
                report,
                f"{context}: feature '{name}' must be within [0, 1], got {numeric}",
                log_errors=log_errors,
            )

    if "keyword_hit_count" in features and not _is_missing(features["keyword_hit_count"]):
        hit_value = features["keyword_hit_count"]
        if _is_int_value(hit_value):
            hit_count = int(hit_value)
            if hit_count < 0 or hit_count > _MAX_KEYWORD_HITS:
                _fail(
                    report,
                    f"{context}: keyword_hit_count must be in "
                    f"[0, {_MAX_KEYWORD_HITS}], got {hit_count}",
                    log_errors=log_errors,
                )

            if all(flag in features for flag in KEYWORD_FLAG_FEATURES):
                if all(
                    not _is_missing(features[flag]) and _is_bool_value(features[flag])
                    for flag in KEYWORD_FLAG_FEATURES
                ):
                    flag_sum = sum(
                        int(_as_bool(features[flag])) for flag in KEYWORD_FLAG_FEATURES
                    )
                    if hit_count != flag_sum:
                        _fail(
                            report,
                            f"{context}: keyword_hit_count ({hit_count}) must equal "
                            f"sum of keyword flags ({flag_sum})",
                            log_errors=log_errors,
                        )

    if (
        "digit_ratio" in features
        and "alpha_ratio" in features
        and not _is_missing(features["digit_ratio"])
        and not _is_missing(features["alpha_ratio"])
        and _is_float_value(features["digit_ratio"])
        and _is_float_value(features["alpha_ratio"])
    ):
        ratio_sum = float(features["digit_ratio"]) + float(features["alpha_ratio"])
        if ratio_sum > 1.0 + _RATIO_SUM_TOLERANCE:
            _fail(
                report,
                f"{context}: digit_ratio + alpha_ratio must be <= 1, got {ratio_sum}",
                log_errors=log_errors,
            )

def validate_feature_vector(
    features: Mapping[str, Any],
    *,
    include_identity: bool = False,
    _log_errors: bool = True,
) -> dict[str, Any]:
    """Validate a single Approved feature dictionary.

    Args:
        features: Feature mapping. When ``include_identity`` is False, keys
            must match ``APPROVED_MODEL_FEATURES`` exactly. When True, keys
            must match ``EXPECTED_FEATURE_MATRIX_COLUMNS``.
        include_identity: Whether identity columns are required.
        _log_errors: Internal flag; when False, skip logger emission so batch
            validators can re-emit prefixed messages once.

    Returns:
        Machine-readable validation report with ``passed``, ``errors``,
        ``warnings``, and ``checks``.

    Raises:
        TypeError: If ``features`` is not a mapping.
    """
    features = _validate_mapping_type(features, "features")
    report = _empty_report()
    if _log_errors:
        logger.debug(
            "Validating single feature vector (include_identity=%s).",
            include_identity,
        )

    expected = EXPECTED_FEATURE_MATRIX_COLUMNS if include_identity else APPROVED_MODEL_FEATURES
    _validate_schema_keys(
        features.keys(),
        expected,
        report,
        enforce_order=False,
        context="feature_vector_schema",
        log_errors=_log_errors,
    )

    if include_identity:
        for name in IDENTITY_COLUMNS:
            if name not in features:
                continue
            value = features[name]
            if _is_missing(value):
                _fail(
                    report,
                    f"feature_vector: identity column '{name}' is missing/null",
                    log_errors=_log_errors,
                )
            elif name == "url" and (not isinstance(value, str) or not str(value).strip()):
                _fail(
                    report,
                    "feature_vector: identity column 'url' must be a non-empty str",
                    log_errors=_log_errors,
                )
            elif name == "label" and not _is_int_value(value):
                _fail(
                    report,
                    f"feature_vector: identity column 'label' must be int, got "
                    f"{type(value).__name__}",
                    log_errors=_log_errors,
                )
            elif name == "source" and not isinstance(value, str):
                _fail(
                    report,
                    f"feature_vector: identity column 'source' must be str, got "
                    f"{type(value).__name__}",
                    log_errors=_log_errors,
                )

    _validate_model_feature_values(
        features,
        report,
        context="feature_vector",
        log_errors=_log_errors,
    )
    report["checks"]["passed"] = report["passed"]
    return report


def validate_feature_vectors_batch(
    feature_vectors: Sequence[Mapping[str, Any]],
    *,
    include_identity: bool = False,
) -> dict[str, Any]:
    """Validate a batch of Approved feature dictionaries.

    Args:
        feature_vectors: Ordered sequence of feature mappings.
        include_identity: Whether identity columns are required.

    Returns:
        Aggregate validation report. Per-row failures are listed in
        ``errors`` with row indices.

    Raises:
        TypeError: If ``feature_vectors`` is not a sequence of mappings.
    """
    if isinstance(feature_vectors, (str, bytes)) or not isinstance(
        feature_vectors, Sequence
    ):
        raise TypeError(
            "feature_vectors must be a sequence of mappings, "
            f"got {type(feature_vectors).__name__}"
        )

    report = _empty_report()
    logger.debug(
        "Validating feature vector batch size=%d (include_identity=%s).",
        len(feature_vectors),
        include_identity,
    )
    report["checks"]["row_count"] = len(feature_vectors)
    failed_rows: list[int] = []

    for index, vector in enumerate(feature_vectors):
        if not isinstance(vector, Mapping):
            _fail(
                report,
                f"row {index}: expected mapping, got {type(vector).__name__}",
            )
            failed_rows.append(index)
            continue
        row_report = validate_feature_vector(
            vector,
            include_identity=include_identity,
            _log_errors=False,
        )
        if not row_report["passed"]:
            failed_rows.append(index)
            for error in row_report["errors"]:
                _fail(report, f"row {index}: {error}")

    report["checks"]["failed_rows"] = failed_rows
    report["checks"]["failed_row_count"] = len(failed_rows)
    # De-duplicate accidental double-logging of passed flag flips is fine;
    # ensure passed reflects presence of any errors.
    report["passed"] = len(report["errors"]) == 0
    return report


def validate_feature_schema(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate that a feature matrix matches the frozen Approved schema.

    Enforces exact column set and order from
    ``EXPECTED_FEATURE_MATRIX_COLUMNS`` (identity + 18 Approved features).

    Args:
        frame: Candidate feature matrix including identity and model columns.

    Returns:
        Machine-readable validation summary (pass/fail and per-check detail).

    Raises:
        TypeError: If ``frame`` is not a ``pandas.DataFrame``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"frame must be a pandas.DataFrame, got {type(frame).__name__}")

    report = _empty_report()
    logger.debug("Validating feature matrix schema for shape=%s.", frame.shape)

    _validate_schema_keys(
        frame.columns.tolist(),
        EXPECTED_FEATURE_MATRIX_COLUMNS,
        report,
        enforce_order=True,
        context="feature_matrix_schema",
    )
    report["checks"]["row_count"] = int(frame.shape[0])
    report["checks"]["column_count"] = int(frame.shape[1])
    report["checks"]["expected_column_count"] = len(EXPECTED_FEATURE_MATRIX_COLUMNS)
    report["passed"] = len(report["errors"]) == 0
    return report


def validate_feature_values(frame: pd.DataFrame) -> dict[str, Any]:
    """Validate engineered feature value constraints and missingness.

    Checks nulls, dtype contracts, non-negative counts, ratio bounds,
    ``keyword_hit_count`` range, and cross-feature consistency for every row.

    Args:
        frame: Feature matrix after extraction.

    Returns:
        Validation summary covering nulls, dtype contracts, ranges, and
        cross-feature rules.

    Raises:
        TypeError: If ``frame`` is not a ``pandas.DataFrame``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"frame must be a pandas.DataFrame, got {type(frame).__name__}")

    report = _empty_report()
    logger.debug("Validating feature matrix values for shape=%s.", frame.shape)

    schema_report = validate_feature_schema(frame)
    report["checks"]["schema"] = schema_report
    if not schema_report["passed"]:
        for error in schema_report["errors"]:
            _fail(report, error)
        report["passed"] = False
        return report

    # Missing values (Approved model features + identity).
    null_counts: dict[str, int] = {}
    for column in EXPECTED_FEATURE_MATRIX_COLUMNS:
        null_count = int(frame[column].isna().sum())
        null_counts[column] = null_count
        if null_count > 0:
            _fail(
                report,
                f"column '{column}' contains {null_count} missing value(s)",
            )
    report["checks"]["null_counts"] = null_counts

    failed_rows: list[int] = []
    # Cap detailed row errors to keep reports usable at master scale.
    max_row_errors = 50
    row_error_count = 0

    records = frame.loc[:, list(APPROVED_MODEL_FEATURES)].to_dict(orient="records")
    for index, record in enumerate(records):
        row_report = _empty_report()
        _validate_model_feature_values(
            record,
            row_report,
            context=f"row {index}",
            log_errors=False,
        )
        if not row_report["passed"]:
            failed_rows.append(index)
            for error in row_report["errors"]:
                row_error_count += 1
                if row_error_count <= max_row_errors:
                    _fail(report, error)
                elif row_error_count == max_row_errors + 1:
                    _fail(
                        report,
                        "additional row-level errors truncated; see failed_rows",
                    )

    report["checks"]["failed_rows"] = failed_rows
    report["checks"]["failed_row_count"] = len(failed_rows)
    report["passed"] = len(report["errors"]) == 0
    return report


def compute_feature_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for every engineered model feature.

    This is an audit helper for the quality pipeline. It does not modify
    features and excludes identity columns from predictive summaries.

    Args:
        frame: Feature matrix after extraction.

    Returns:
        Per-feature table with min, max, mean, std, missing, unique, dtype.

    Raises:
        TypeError: If ``frame`` is not a ``pandas.DataFrame``.
        ValueError: If Approved model feature columns are missing.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"frame must be a pandas.DataFrame, got {type(frame).__name__}")

    missing_columns = [name for name in APPROVED_MODEL_FEATURES if name not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"frame is missing Approved model feature columns: {missing_columns}"
        )

    logger.debug("Computing feature statistics for %d model features.", len(APPROVED_MODEL_FEATURES))

    rows: list[dict[str, Any]] = []
    for name in APPROVED_MODEL_FEATURES:
        series = frame[name]
        numeric = pd.to_numeric(series, errors="coerce")
        rows.append(
            {
                "feature": name,
                "dtype": str(series.dtype),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "min": numeric.min() if numeric.notna().any() else pd.NA,
                "max": numeric.max() if numeric.notna().any() else pd.NA,
                "mean": numeric.mean() if numeric.notna().any() else pd.NA,
                "std": numeric.std(ddof=0) if numeric.notna().any() else pd.NA,
            }
        )
    return pd.DataFrame(rows)


def verify_feature_distributions(frame: pd.DataFrame) -> dict[str, Any]:
    """Verify engineered feature distributions for extraction sanity.

    Flags collapsed/constant Approved features and reuses value validation
    for impossible ranges. Does not alter the matrix.

    Args:
        frame: Feature matrix after extraction.

    Returns:
        Distribution verification report used before export.

    Raises:
        TypeError: If ``frame`` is not a ``pandas.DataFrame``.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"frame must be a pandas.DataFrame, got {type(frame).__name__}")

    report = _empty_report()
    logger.debug("Verifying feature distributions for shape=%s.", frame.shape)

    values_report = validate_feature_values(frame)
    report["checks"]["values_validation_passed"] = values_report["passed"]
    if not values_report["passed"]:
        for error in values_report["errors"]:
            _fail(report, error)

    constant_features: list[str] = []
    if len(frame) > 1:
        for name in APPROVED_MODEL_FEATURES:
            if name not in frame.columns:
                continue
            nunique = int(frame[name].nunique(dropna=True))
            if nunique <= 1:
                constant_features.append(name)
                _warn(
                    report,
                    f"feature '{name}' appears constant (unique={nunique}); "
                    "verify extraction before Notebook 05",
                )

    report["checks"]["constant_features"] = constant_features
    report["passed"] = len(report["errors"]) == 0
    return report
