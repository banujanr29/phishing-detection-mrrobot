"""Feature engineering pipeline orchestration for Catalog v2 / Notebook 04.

Coordinates Approved extractors in the frozen order and assembles feature
vectors. This module does not compute, modify, or repair feature values, and
does not perform dataset loading or CSV export.

Fail-fast policy:
    Every URL is expected to be valid after preprocessing. If any extractor
    raises, the exception propagates unchanged. The pipeline never returns a
    partial feature vector, never substitutes sentinel defaults, and never
    skips failed rows. Invalid-row handling belongs outside this layer
    (preprocessing or Notebook 04), not in orchestration.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import APPROVED_MODEL_FEATURES, EXPECTED_FEATURE_MATRIX_COLUMNS, IDENTITY_COLUMNS
from .domain import extract_domain_features
from .keyword import extract_keyword_features
from .lexical import extract_lexical_features
from .statistical import extract_statistical_features
from .utils import normalize_url, validate_url
from .validator import validate_feature_vector

logger = logging.getLogger(__name__)


def _validate_url_input(url: object) -> str:
    """Validate that ``url`` is a non-empty string.

    Args:
        url: Candidate URL identifier.

    Returns:
        The validated URL string.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty or whitespace-only.
    """
    return validate_url(url)


def _order_approved_features(feature_parts: dict[str, Any]) -> dict[str, Any]:
    """Return an Approved feature dict in frozen ``APPROVED_MODEL_FEATURES`` order.

    Args:
        feature_parts: Merged extractor outputs.

    Returns:
        Ordered mapping containing exactly the Approved model features.

    Raises:
        KeyError: If any Approved feature is missing from ``feature_parts``.
    """
    return {name: feature_parts[name] for name in APPROVED_MODEL_FEATURES}


def extract_features_single(
    url: str,
    *,
    validate: bool = False,
    canonicalize: bool = True,
) -> dict[str, Any]:
    """Build one Approved feature vector for a single URL identifier.

    Executes extractors in frozen order:

    1. Lexical
    2. Domain
    3. Keyword
    4. Statistical (reusing lexical outputs)

    Fail-fast: extractor exceptions propagate unchanged. No partial vector is
    returned, and no sentinel or default feature values are substituted.

    Feature Engineering v2 applies ``normalize_url`` once before extractors so
    bare domains and full URLs share a deterministic lexical representation
    without mutating the master dataset. Pass ``canonicalize=False`` only for
    historical FE v1 ablation experiments.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).
            Expected to be preprocessing-valid.
        validate: When True, run ``validate_feature_vector`` on the result and
            raise ``ValueError`` if the quality gate fails.
        canonicalize: When True (default, FE v2), apply ``normalize_url``.

    Returns:
        Mapping of Approved model feature names to values (no identity cols),
        ordered exactly as ``APPROVED_MODEL_FEATURES``.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty/whitespace-only, or optional
            validation fails.
        Exception: Any exception raised by Lexical, Domain, Keyword, or
            Statistical extractors is propagated unchanged.
    """
    validated = _validate_url_input(url)
    working = normalize_url(validated) if canonicalize else validated
    logger.debug(
        "Extracting Approved feature vector (canonicalize=%s).",
        canonicalize,
    )

    # Fail-fast: do not catch, recover, or sentinel-fill extractor failures.
    lexical_features = extract_lexical_features(working)
    domain_features = extract_domain_features(working)
    keyword_features = extract_keyword_features(working)
    statistical_features = extract_statistical_features(
        working,
        lexical_features=lexical_features,
    )

    merged: dict[str, Any] = {}
    merged.update(lexical_features)
    merged.update(domain_features)
    merged.update(keyword_features)
    merged.update(statistical_features)

    ordered = _order_approved_features(merged)

    if validate:
        report = validate_feature_vector(ordered, include_identity=False)
        if not report["passed"]:
            raise ValueError(
                "feature vector failed validation: " + "; ".join(report["errors"])
            )

    return ordered


def extract_features_batch(
    urls: list[str],
    *,
    validate: bool = False,
    canonicalize: bool = True,
) -> pd.DataFrame:
    """Build Approved model features for a batch of URL identifiers.

    Preserves input order. Reuses ``extract_features_single`` so batch and
    single-URL inference share the same orchestration path.

    Fail-fast: the first extractor (or validation) failure stops the batch;
    failed rows are not skipped, and no partial matrix is returned. Invalid
    rows must be handled outside this orchestration layer.

    Args:
        urls: Ordered list of stored ``url`` strings.
            Each entry is expected to be preprocessing-valid.
        validate: When True, validate each completed feature vector and raise
            ``ValueError`` on the first failure.
        canonicalize: Forwarded to ``extract_features_single`` (FE v2 default).

    Returns:
        DataFrame of Approved model feature columns aligned to ``urls``, with
        columns ordered exactly as ``APPROVED_MODEL_FEATURES``.

    Raises:
        TypeError: If ``urls`` is not a ``list``, or any element fails URL
            type validation.
        ValueError: If any URL is empty/whitespace-only, or optional
            validation fails.
        Exception: Any exception raised while extracting a row is propagated
            unchanged (no per-row recovery).
    """
    if not isinstance(urls, list):
        raise TypeError(f"urls must be a list, got {type(urls).__name__}")

    logger.debug("Extracting Approved feature vectors for batch size=%d.", len(urls))

    vectors = [
        extract_features_single(url, validate=validate, canonicalize=canonicalize)
        for url in urls
    ]
    return pd.DataFrame(vectors, columns=list(APPROVED_MODEL_FEATURES))


def build_feature_matrix(
    master_frame: pd.DataFrame,
    *,
    validate: bool = False,
) -> pd.DataFrame:
    """Assemble the full feature matrix with identity and model columns.

    Projects identity columns from ``master_frame`` and appends Approved
    engineered features extracted from the ``url`` column. Does not load
    files or export CSV.

    Args:
        master_frame: In-memory master dataset frame (read-only use).
        validate: When True, validate each model feature vector during
            extraction.

    Returns:
        Frame with identity columns plus 18 Approved engineered features in
        ``EXPECTED_FEATURE_MATRIX_COLUMNS`` order.

    Raises:
        TypeError: If ``master_frame`` is not a ``pandas.DataFrame``.
        ValueError: If required identity columns are missing, or extraction /
            optional validation fails.
    """
    if not isinstance(master_frame, pd.DataFrame):
        raise TypeError(
            f"master_frame must be a pandas.DataFrame, got {type(master_frame).__name__}"
        )

    missing_identity = [name for name in IDENTITY_COLUMNS if name not in master_frame.columns]
    if missing_identity:
        raise ValueError(
            f"master_frame is missing identity columns: {missing_identity}"
        )

    logger.debug(
        "Building feature matrix for %d rows (validate=%s).",
        len(master_frame),
        validate,
    )

    urls = master_frame["url"].tolist()
    model_features = extract_features_batch(urls, validate=validate)

    identity = master_frame.loc[:, list(IDENTITY_COLUMNS)].reset_index(drop=True)
    model_features = model_features.reset_index(drop=True)
    matrix = pd.concat([identity, model_features], axis=1)
    return matrix.loc[:, list(EXPECTED_FEATURE_MATRIX_COLUMNS)]


def run_feature_engineering_pipeline(
    master_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run the end-to-end Notebook 04 feature engineering quality pipeline.

    Dataset loading, report writing, and CSV export are intentionally not
    implemented in this orchestration module. Notebook 04 (or a dedicated I/O
    layer) should load the master dataset, call ``build_feature_matrix``, run
    validator quality gates, and export ``url_features_v2.csv``.

    Args:
        master_path: Path to ``url_dataset_processed.csv``.
        output_dir: Directory for matrix export and validation reports.

    Returns:
        Summary dict with paths, hashes, row/column counts, and gate status.

    Raises:
        NotImplementedError: Always, until an I/O layer is explicitly added.
    """
    logger.debug(
        "run_feature_engineering_pipeline is deferred to Notebook 04 I/O "
        "(master=%s, output=%s).",
        master_path,
        output_dir,
    )
    raise NotImplementedError(
        "Dataset loading and CSV export are out of scope for pipeline "
        "orchestration. Use extract_features_single / extract_features_batch "
        "/ build_feature_matrix from Notebook 04, then validate and export."
    )
