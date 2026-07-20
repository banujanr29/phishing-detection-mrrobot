"""Domain feature extraction for Feature Catalog v2 Priority 2.

Computes the single Approved domain feature ``domain_length`` from a stored
URL identifier (full URL or bare domain). Temporary scheme injection is used
only for hostname parsing and is never treated as a protocol feature.
"""

from __future__ import annotations

import logging

from .utils import ensure_scheme_for_parsing, extract_domain, validate_url

logger = logging.getLogger(__name__)

# Re-export for package public API stability (``from .domain import ...``).
__all__ = [
    "ensure_scheme_for_parsing",
    "extract_domain_features",
    "extract_domain_features_batch",
]


def extract_domain_features(url: str) -> dict[str, int]:
    """Extract the Approved domain feature for a single URL identifier.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).

    Returns:
        Mapping with key ``domain_length`` only.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty/whitespace-only, or a hostname
            cannot be extracted.
    """
    validated = validate_url(url)
    logger.debug("Extracting domain features.")

    hostname = extract_domain(validated)
    return {"domain_length": len(hostname)}


def extract_domain_features_batch(urls: list[str]) -> list[dict[str, int]]:
    """Extract the Approved domain feature for a batch of URL identifiers.

    Args:
        urls: Ordered list of stored ``url`` strings.

    Returns:
        One domain feature mapping per input URL, preserving order.

    Raises:
        TypeError: If ``urls`` is not a ``list``, or any element fails
            single-URL type validation.
        ValueError: If any element is empty/whitespace-only, or a hostname
            cannot be extracted.
    """
    if not isinstance(urls, list):
        raise TypeError(f"urls must be a list, got {type(urls).__name__}")

    logger.debug("Extracting domain features for batch size=%d", len(urls))
    return [extract_domain_features(url) for url in urls]
