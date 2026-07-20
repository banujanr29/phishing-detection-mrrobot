"""Lexical feature extraction for Feature Catalog v2 Priority 1.

Computes the seven Approved lexical features from a stored URL identifier
(full URL or bare domain). Extraction is deterministic, offline, and
stateless. No protocol feature is ever emitted from temporary scheme
injection used only for host parsing.
"""

from __future__ import annotations

import logging

from .utils import extract_hostname, is_ip_address, validate_url

logger = logging.getLogger(__name__)


def _has_ip_address(url: str) -> bool:
    """Return True if the URL hostname is an IPv4 or IPv6 literal.

    Args:
        url: Stored master identifier (URL or bare domain).

    Returns:
        ``True`` when the parsed hostname is a valid IPv4 or IPv6 address;
        otherwise ``False``.
    """
    hostname = extract_hostname(url)
    if hostname is None:
        return False
    return is_ip_address(hostname)


def extract_lexical_features(url: str) -> dict[str, int | bool]:
    """Extract Approved lexical features for a single URL identifier.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).

    Returns:
        Mapping with keys ``url_length``, ``num_dots``, ``num_digits``,
        ``num_hyphens``, ``num_underscores``, ``has_at_symbol``, and
        ``has_ip_address``.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty or whitespace-only.
    """
    validated = validate_url(url)
    logger.debug("Extracting lexical features.")

    return {
        "url_length": len(validated),
        "num_dots": validated.count("."),
        "num_digits": sum(character.isdigit() for character in validated),
        "num_hyphens": validated.count("-"),
        "num_underscores": validated.count("_"),
        "has_at_symbol": "@" in validated,
        "has_ip_address": _has_ip_address(validated),
    }


def extract_lexical_features_batch(
    urls: list[str],
) -> list[dict[str, int | bool]]:
    """Extract Approved lexical features for a batch of URL identifiers.

    Args:
        urls: Ordered list of stored ``url`` strings.

    Returns:
        One lexical feature mapping per input URL, preserving order.

    Raises:
        TypeError: If ``urls`` is not a ``list``, or any element fails
            single-URL type validation.
        ValueError: If any element is empty or whitespace-only.
    """
    if not isinstance(urls, list):
        raise TypeError(f"urls must be a list, got {type(urls).__name__}")

    logger.debug("Extracting lexical features for batch size=%d", len(urls))
    return [extract_lexical_features(url) for url in urls]
