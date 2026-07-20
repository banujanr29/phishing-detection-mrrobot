"""Keyword feature extraction for Feature Catalog v2 Priority 3.

Computes Approved keyword flags and ``keyword_hit_count`` using case-insensitive
substring matching against ``CORE_KEYWORDS``. Experimental keywords remain
Evaluate Later and are not implemented here.
"""

from __future__ import annotations

import logging

from .constants import CORE_KEYWORDS
from .utils import validate_url

logger = logging.getLogger(__name__)


def _keyword_feature_name(keyword: str) -> str:
    """Return the Catalog v2 feature name for a core keyword token.

    Args:
        keyword: Token from ``CORE_KEYWORDS`` (e.g. ``login``).

    Returns:
        Feature key such as ``kw_login``.
    """
    return f"kw_{keyword}"


def extract_keyword_features(url: str) -> dict[str, bool | int]:
    """Extract Approved keyword features for a single URL identifier.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).

    Returns:
        Mapping with ``kw_*`` boolean flags for each core keyword and
        ``keyword_hit_count`` as the number of distinct keywords matched.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty or whitespace-only.
    """
    validated = validate_url(url)
    logger.debug("Extracting keyword features.")

    haystack = validated.casefold()
    features: dict[str, bool | int] = {}
    hit_count = 0

    for keyword in CORE_KEYWORDS:
        matched = keyword.casefold() in haystack
        features[_keyword_feature_name(keyword)] = matched
        if matched:
            hit_count += 1

    features["keyword_hit_count"] = hit_count
    return features


def extract_keyword_features_batch(
    urls: list[str],
) -> list[dict[str, bool | int]]:
    """Extract Approved keyword features for a batch of URL identifiers.

    Args:
        urls: Ordered list of stored ``url`` strings.

    Returns:
        One keyword feature mapping per input URL, preserving order.

    Raises:
        TypeError: If ``urls`` is not a ``list``, or any element fails
            single-URL type validation.
        ValueError: If any element is empty or whitespace-only.
    """
    if not isinstance(urls, list):
        raise TypeError(f"urls must be a list, got {type(urls).__name__}")

    logger.debug("Extracting keyword features for batch size=%d", len(urls))
    return [extract_keyword_features(url) for url in urls]
