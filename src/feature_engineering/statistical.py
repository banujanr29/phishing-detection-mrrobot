"""Statistical feature extraction for Feature Catalog v2 Priority 4.

Computes the Approved statistical features ``digit_ratio`` and
``alpha_ratio``. Entropy and other Evaluate Later statistical candidates
are not implemented here.
"""

from __future__ import annotations

import logging
from typing import Any

from .utils import safe_divide, validate_url

logger = logging.getLogger(__name__)


def _count_digits(text: str) -> int:
    """Count numeric characters in ``text``.

    Args:
        text: Input string.

    Returns:
        Number of characters for which ``str.isdigit`` is true.
    """
    return sum(character.isdigit() for character in text)


def _count_alpha(text: str) -> int:
    """Count alphabetic characters in ``text``.

    Args:
        text: Input string.

    Returns:
        Number of characters for which ``str.isalpha`` is true.
    """
    return sum(character.isalpha() for character in text)


def extract_statistical_features(
    url: str,
    lexical_features: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Extract Approved statistical features for a single URL identifier.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).
        lexical_features: Optional precomputed lexical mapping. When present,
            ``url_length`` and ``num_digits`` are reused when available;
            alphabetic counts are always derived from ``url``.

    Returns:
        Mapping with ``digit_ratio`` and ``alpha_ratio`` only.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty or whitespace-only.
    """
    validated = validate_url(url)
    logger.debug("Extracting statistical features.")

    if lexical_features is not None and "url_length" in lexical_features:
        url_length = int(lexical_features["url_length"])
    else:
        url_length = len(validated)

    if lexical_features is not None and "num_digits" in lexical_features:
        num_digits = int(lexical_features["num_digits"])
    else:
        num_digits = _count_digits(validated)

    num_alpha = _count_alpha(validated)

    return {
        "digit_ratio": safe_divide(float(num_digits), float(url_length)),
        "alpha_ratio": safe_divide(float(num_alpha), float(url_length)),
    }


def extract_statistical_features_batch(
    urls: list[str],
    lexical_features_batch: list[dict[str, Any]] | None = None,
) -> list[dict[str, float]]:
    """Extract Approved statistical features for a batch of URL identifiers.

    Args:
        urls: Ordered list of stored ``url`` strings.
        lexical_features_batch: Optional parallel lexical mappings. When
            provided, must be the same length as ``urls``.

    Returns:
        One statistical feature mapping per input URL, preserving order.

    Raises:
        TypeError: If ``urls`` is not a ``list``, or any element fails
            single-URL type validation.
        ValueError: If any element is empty/whitespace-only, or
            ``lexical_features_batch`` length does not match ``urls``.
    """
    if not isinstance(urls, list):
        raise TypeError(f"urls must be a list, got {type(urls).__name__}")

    if lexical_features_batch is not None:
        if not isinstance(lexical_features_batch, list):
            raise TypeError(
                "lexical_features_batch must be a list, "
                f"got {type(lexical_features_batch).__name__}"
            )
        if len(lexical_features_batch) != len(urls):
            raise ValueError(
                "lexical_features_batch length must match urls length"
            )

    logger.debug("Extracting statistical features for batch size=%d", len(urls))

    results: list[dict[str, float]] = []
    for index, url in enumerate(urls):
        lexical = (
            lexical_features_batch[index]
            if lexical_features_batch is not None
            else None
        )
        results.append(extract_statistical_features(url, lexical))
    return results
