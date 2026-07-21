"""Public API for the URL Feature Engineering package.

Exposes Approved extractor contracts, validation helpers, pipeline entry
points, and frozen Catalog v2 constants for Notebook 04.

Path extraction is intentionally omitted (zero Approved path features).
"""

from __future__ import annotations

import logging

from .constants import (
    APPROVED_MODEL_FEATURES,
    CATALOG_VERSION,
    CORE_KEYWORDS,
    DOMAIN_FEATURES,
    EXPECTED_FEATURE_MATRIX_COLUMNS,
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_FILENAME,
    FEATURE_MATRIX_V1_FILENAME,
    FEATURE_MATRIX_VERSION,
    IDENTITY_COLUMNS,
    KEYWORD_FEATURES,
    LEXICAL_FEATURES,
    STATISTICAL_FEATURES,
)
from .utils import (
    ensure_scheme_for_parsing,
    extract_domain,
    extract_hostname,
    normalize_url,
    validate_url,
)
from .domain import (
    extract_domain_features,
    extract_domain_features_batch,
)
from .keyword import (
    extract_keyword_features,
    extract_keyword_features_batch,
)
from .lexical import (
    extract_lexical_features,
    extract_lexical_features_batch,
)
from .pipeline import (
    build_feature_matrix,
    extract_features_batch,
    extract_features_single,
    run_feature_engineering_pipeline,
)
from .statistical import (
    extract_statistical_features,
    extract_statistical_features_batch,
)
from .validator import (
    compute_feature_statistics,
    validate_feature_schema,
    validate_feature_values,
    verify_feature_distributions,
)

logger = logging.getLogger(__name__)

# TODO: Keep __all__ aligned with implemented public callables as logic lands.

__all__ = [
    "APPROVED_MODEL_FEATURES",
    "CATALOG_VERSION",
    "CORE_KEYWORDS",
    "DOMAIN_FEATURES",
    "EXPECTED_FEATURE_MATRIX_COLUMNS",
    "FEATURE_ENGINEERING_CONTRACT",
    "FEATURE_MATRIX_FILENAME",
    "FEATURE_MATRIX_V1_FILENAME",
    "FEATURE_MATRIX_VERSION",
    "IDENTITY_COLUMNS",
    "KEYWORD_FEATURES",
    "LEXICAL_FEATURES",
    "STATISTICAL_FEATURES",
    "build_feature_matrix",
    "compute_feature_statistics",
    "ensure_scheme_for_parsing",
    "extract_domain",
    "extract_domain_features",
    "extract_domain_features_batch",
    "extract_features_batch",
    "extract_features_single",
    "extract_hostname",
    "extract_keyword_features",
    "extract_keyword_features_batch",
    "extract_lexical_features",
    "extract_lexical_features_batch",
    "extract_statistical_features",
    "extract_statistical_features_batch",
    "normalize_url",
    "run_feature_engineering_pipeline",
    "validate_feature_schema",
    "validate_feature_values",
    "validate_url",
    "verify_feature_distributions",
]

logger.debug(
    "feature_engineering package imported (catalog %s, matrix %s, contract %s).",
    CATALOG_VERSION,
    FEATURE_MATRIX_VERSION,
    FEATURE_ENGINEERING_CONTRACT,
)
