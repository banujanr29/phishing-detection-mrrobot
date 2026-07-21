"""Shared helpers for Feature Engineering extractors.

Reusable parsing, validation, and numeric utilities used by lexical, domain,
keyword, and statistical modules. Helpers are deterministic and offline.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
# Scheme must appear at the start of the string. Checking for ``://`` anywhere
# is unsafe: after FE v2 strips the outer scheme, nested ``https://`` values in
# query strings would otherwise be mistaken for an already-schemed URL.
_LEADING_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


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

    Notes:
        Bare ``host:port`` strings are treated as schemeless. ``urlparse``
        otherwise misreads the host as a scheme. Callers that canonicalize
        for Feature Engineering v2 drop explicit ports before extraction.

        Nested ``://`` substrings in path/query/fragment (common in phishing
        redirect parameters) must not count as an outer scheme.
    """
    text = url.lstrip()
    if text.startswith("//"):
        return f"{default_scheme}:{text}"
    if _LEADING_SCHEME_RE.match(text):
        return url
    # Avoid urlparse treating "host:port" as scheme:port when no leading scheme.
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
    """Return a canonical identifier for Catalog Feature Engineering v2.

    Official FE v2 contract (deterministic, offline, does not mutate the
    master dataset on disk):

    - lowercase
    - remove ``http://`` / ``https://``
    - remove a leading ``www.`` label from the hostname
    - preserve hostname, path, query, and fragment
    - drop explicit ports (avoids ``host:port`` scheme mis-parses downstream)
    - drop a lone ``/`` path when there is no query or fragment
    - strip userinfo (username/password) from the authority

    Args:
        url: Stored master ``url`` string (full URL or bare domain).

    Returns:
        Canonical identifier string consumed by lexical/domain/keyword/
        statistical extractors. Temporary scheme injection for host parsing
        remains the responsibility of ``ensure_scheme_for_parsing``.

    Raises:
        TypeError: If ``url`` is ``None`` or not a ``str``.
        ValueError: If ``url`` is empty or whitespace-only.
    """
    validated = validate_url(url)
    text = validated.strip().lower()
    logger.debug("normalize_url applied (FE v2 canonicalization).")

    if text.startswith("//"):
        parse_ready = f"http:{text}"
    elif _LEADING_SCHEME_RE.match(text):
        parse_ready = text
    else:
        parse_ready = f"http://{text}"
    try:
        parsed = urlparse(parse_ready)
    except Exception:  # noqa: BLE001 — fall back for pathological strings
        stripped = _SCHEME_RE.sub("", text)
        if stripped.startswith("www."):
            stripped = stripped[4:]
        return stripped or text

    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    if not host:
        stripped = _SCHEME_RE.sub("", text)
        if stripped.startswith("www."):
            stripped = stripped[4:]
        # Keep the first path segment as a last-resort identifier.
        fallback = stripped.split("/")[0].split("?")[0].split("#")[0]
        return fallback or "invalid.invalid"

    # Re-wrap IPv6 literals so later ensure_scheme_for_parsing remains valid.
    if ":" in host and not host.startswith("["):
        try:
            ipaddress.IPv6Address(host)
            host = f"[{host}]"
        except ValueError:
            pass

    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    if path == "/" and not query and not fragment:
        path = ""

    out = f"{host}{path}"
    if query:
        out = f"{out}?{query}"
    if fragment:
        out = f"{out}#{fragment}"
    return out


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
