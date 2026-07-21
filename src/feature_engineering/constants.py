"""Frozen constants for Feature Catalog v2 Approved feature engineering.

This module stores schema locks, naming contracts, and version identifiers
used by Notebook 04. No extraction logic lives here.
"""

from __future__ import annotations

import logging
from typing import Final

logger = logging.getLogger(__name__)

# TODO: Keep these values synchronised with docs/research/feature_catalog_v2.md
# TODO: Never rename released feature column names after url_features_v1.csv

CATALOG_VERSION: Final[str] = "2.0.0"
FEATURE_MATRIX_VERSION: Final[str] = "v2"
FEATURE_MATRIX_FILENAME: Final[str] = "url_features_v2.csv"
# Historical FE v1 matrix retained on disk for ablation (do not overwrite).
FEATURE_MATRIX_V1_FILENAME: Final[str] = "url_features_v1.csv"
FEATURE_ENGINEERING_CONTRACT: Final[str] = "fe_v2_canonical"

IDENTITY_COLUMNS: Final[tuple[str, ...]] = (
    "url",
    "label",
    "source",
)

LEXICAL_FEATURES: Final[tuple[str, ...]] = (
    "url_length",
    "num_dots",
    "num_digits",
    "num_hyphens",
    "num_underscores",
    "has_at_symbol",
    "has_ip_address",
)

DOMAIN_FEATURES: Final[tuple[str, ...]] = ("domain_length",)

KEYWORD_FEATURES: Final[tuple[str, ...]] = (
    "kw_login",
    "kw_verify",
    "kw_secure",
    "kw_account",
    "kw_update",
    "kw_bank",
    "kw_password",
    "keyword_hit_count",
)

STATISTICAL_FEATURES: Final[tuple[str, ...]] = (
    "digit_ratio",
    "alpha_ratio",
)

# Core lexicon tokens for Approved keyword flags (experimental tokens deferred).
CORE_KEYWORDS: Final[tuple[str, ...]] = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "bank",
    "password",
)

APPROVED_MODEL_FEATURES: Final[tuple[str, ...]] = (
    *LEXICAL_FEATURES,
    *DOMAIN_FEATURES,
    *KEYWORD_FEATURES,
    *STATISTICAL_FEATURES,
)

EXPECTED_FEATURE_MATRIX_COLUMNS: Final[tuple[str, ...]] = (
    *IDENTITY_COLUMNS,
    *APPROVED_MODEL_FEATURES,
)
