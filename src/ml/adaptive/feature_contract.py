"""Lightweight Feature Engineering v2 contract checks for adaptive inputs.

Adaptive modules do not extract features. Callers must supply FE v2 Catalog
vectors. These helpers only validate schema / declared contract metadata and
fail fast on incompatible inputs.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from src.ml.adaptive.config import (
    REQUIRED_FEATURE_ENGINEERING_CONTRACT,
    REQUIRED_FEATURE_MATRIX_VERSION,
)
from src.ml.constants import MODEL_FEATURE_COLUMNS


class FeatureContractError(ValueError):
    """Raised when adaptive inputs violate the FE v2 feature contract."""


def is_official_model_feature_schema(feature_columns: Sequence[str]) -> bool:
    """Return ``True`` when ``feature_columns`` match Catalog v2 Approved names."""
    return tuple(feature_columns) == tuple(MODEL_FEATURE_COLUMNS)


def coerce_feature_frame_for_validation(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Return a flat feature frame for schema checks (supports nested features)."""
    if all(name in frame.columns for name in feature_columns):
        return frame
    if "features" in frame.columns:
        expanded = pd.DataFrame(list(frame["features"]))
        return expanded
    return frame


def validate_feature_columns_present(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    context: str,
) -> None:
    """Ensure ``frame`` contains every required feature column.

    Args:
        frame: Tabular feature matrix (or training frame including features).
        feature_columns: Required ordered feature names.
        context: Label used in error messages.

    Raises:
        FeatureContractError: If any required column is missing.
        TypeError: If ``frame`` is not a DataFrame.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{context} must be a pandas DataFrame.")
    flat = coerce_feature_frame_for_validation(frame, feature_columns)
    missing = [name for name in feature_columns if name not in flat.columns]
    if missing:
        raise FeatureContractError(
            f"{context} is missing required feature columns {missing}. "
            f"Expected schema includes {list(feature_columns)}."
        )


def validate_feature_mapping(
    features: Mapping[str, Any],
    feature_columns: Sequence[str],
    *,
    context: str = "features",
) -> None:
    """Ensure a feature mapping contains every required feature key.

    Raises:
        FeatureContractError: If any required key is missing.
    """
    missing = [name for name in feature_columns if name not in features]
    if missing:
        raise FeatureContractError(
            f"{context} is missing required feature keys {missing}."
        )


def validate_declared_fe_contract(
    *,
    feature_engineering_contract: str | None = None,
    feature_matrix_version: str | None = None,
    context: str = "adaptive input",
) -> None:
    """Fail fast when an explicit FE contract/version declaration mismatches FE v2.

    ``None`` values are ignored (callers that only supply feature columns rely on
    schema validation instead). This does not re-extract features.
    """
    if (
        feature_engineering_contract is not None
        and feature_engineering_contract != REQUIRED_FEATURE_ENGINEERING_CONTRACT
    ):
        raise FeatureContractError(
            f"{context} feature_engineering_contract="
            f"{feature_engineering_contract!r} is incompatible with required "
            f"{REQUIRED_FEATURE_ENGINEERING_CONTRACT!r}."
        )
    if (
        feature_matrix_version is not None
        and feature_matrix_version != REQUIRED_FEATURE_MATRIX_VERSION
    ):
        raise FeatureContractError(
            f"{context} feature_matrix_version={feature_matrix_version!r} is "
            f"incompatible with required {REQUIRED_FEATURE_MATRIX_VERSION!r}."
        )


def validate_official_fe_v2_inputs(
    *,
    feature_columns: Sequence[str],
    frames: Mapping[str, pd.DataFrame],
    feature_engineering_contract: str | None = None,
    feature_matrix_version: str | None = None,
) -> dict[str, str]:
    """Validate adaptive evaluation/retraining frames for the official FE v2 path.

    When ``feature_columns`` match the Catalog v2 Approved schema, frames are
    checked for those columns and any explicit contract metadata must equal FE v2.
    When custom/toy columns are supplied (unit tests), only presence checks run.

    Returns:
        Provenance mapping suitable for cycle artefacts / status payloads.
    """
    for context, frame in frames.items():
        validate_feature_columns_present(
            frame,
            feature_columns,
            context=context,
        )

    provenance = {
        "feature_engineering_contract": REQUIRED_FEATURE_ENGINEERING_CONTRACT,
        "feature_matrix_version": REQUIRED_FEATURE_MATRIX_VERSION,
        "schema": "catalog_v2_approved"
        if is_official_model_feature_schema(feature_columns)
        else "custom",
    }

    if is_official_model_feature_schema(feature_columns):
        validate_declared_fe_contract(
            feature_engineering_contract=(
                feature_engineering_contract
                or REQUIRED_FEATURE_ENGINEERING_CONTRACT
            ),
            feature_matrix_version=(
                feature_matrix_version or REQUIRED_FEATURE_MATRIX_VERSION
            ),
            context="official FE v2 adaptive path",
        )
    else:
        validate_declared_fe_contract(
            feature_engineering_contract=feature_engineering_contract,
            feature_matrix_version=feature_matrix_version,
            context="adaptive input",
        )

    return provenance


__all__ = [
    "FeatureContractError",
    "coerce_feature_frame_for_validation",
    "is_official_model_feature_schema",
    "validate_declared_fe_contract",
    "validate_feature_columns_present",
    "validate_feature_mapping",
    "validate_official_fe_v2_inputs",
]
