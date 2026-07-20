"""Shared helpers for Feature Engineering extractors.

Reusable parsing, validation, and numeric utilities used by lexical, domain,
keyword, and statistical modules. Helpers are deterministic and offline.
"""

from __future__ import annotations

import ipaddress
import logging
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def validate_url(url: object) -> str:
    """Validate that ``url`` is a non-empty string.

    Args:
        url: Candidate URL identifier from the master dataset.

    Returns:
        The validated URL string.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty or whitespace-only.
    """
    if url is None:
        raise TypeError("url must be a str, got None")
    if not isinstance(url, str):
        raise TypeError(f"url must be a str, got {type(url).__name__}")
    if not url.strip():
        raise ValueError("url must be a non-empty string")
    return url


def ensure_scheme_for_parsing(url: str, default_scheme: str = "http") -> str:
    """Return a parse-ready string with a temporary scheme if absent.

    The returned value is ephemeral and must never be treated as an observed
    protocol feature. Original URLs that already include a scheme are
    returned unchanged.

    Args:
        url: Stored master identifier (URL or bare domain).
        default_scheme: Scheme injected only when ``url`` has no scheme.

    Returns:
        String suitable for ``urllib.parse.urlparse`` host extraction.
    """
    parsed = urlparse(url)
    if parsed.scheme:
        return url
    return f"{default_scheme}://{url}"


def extract_hostname(url: str) -> str | None:
    """Extract the hostname from a stored URL identifier.

    Args:
        url: Stored master identifier (URL or bare domain).

    Returns:
        Hostname string if present, otherwise ``None``.
    """
    parse_ready = ensure_scheme_for_parsing(url)
    return urlparse(parse_ready).hostname


def extract_domain(url: str) -> str:
    """Extract the hostname from a stored URL identifier.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).

    Returns:
        Hostname string (excludes username, password, and port).

    Raises:
        ValueError: If a hostname cannot be extracted.
    """
    hostname = extract_hostname(url)
    if hostname is None or hostname == "":
        raise ValueError("unable to extract hostname from url")
    return hostname


def is_ip_address(value: str) -> bool:
    """Return whether ``value`` is an IPv4 or IPv6 host literal.

    Args:
        value: Host string to test.

    Returns:
        ``True`` if ``value`` is a valid IPv4 or IPv6 address; otherwise
        ``False``.
    """
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def safe_divide(numerator: float, denominator: float) -> float:
    """Divide ``numerator`` by ``denominator`` with a documented zero policy.

    Args:
        numerator: Division numerator.
        denominator: Division denominator.

    Returns:
        ``numerator / denominator``, or ``0.0`` when ``denominator`` is 0.
    """
    if denominator == 0:
        logger.warning("Division by zero in statistical feature; returning 0.0.")
        return 0.0
    return numerator / denominator


def normalize_url(url: str) -> str:
    """Return a normalised URL string suitable for shared extractor helpers.

    Args:
        url: Stored master ``url`` string (full URL or bare domain).

    Returns:
        Normalised identifier string. Must not invent persisted protocol
        features; temporary scheme injection belongs to parser helpers only.

    Notes:
        TODO: Define stripping / casing / whitespace rules shared by
        extractors without mutating the master dataset on disk.
    """
    logger.debug("normalize_url called (placeholder).")
    # TODO: Implement shared URL normalisation for extractors.
    pass


def count_occurrences(text: str, pattern: str) -> int:
    """Count occurrences of ``pattern`` within ``text``.

    Args:
        text: Input string to scan.
        pattern: Substring or character pattern to count.

    Returns:
        Non-negative occurrence count.

    Notes:
        TODO: Implement shared occurrence counting.
    """
    logger.debug("count_occurrences called (placeholder).")
    # TODO: Implement shared occurrence counting.
    pass
