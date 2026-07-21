"""Unit tests for Feature Engineering v2 URL canonicalization."""

from __future__ import annotations

import pytest

from src.feature_engineering import (
    FEATURE_ENGINEERING_CONTRACT,
    FEATURE_MATRIX_FILENAME,
    FEATURE_MATRIX_VERSION,
    extract_features_single,
    normalize_url,
)
from src.feature_engineering.utils import ensure_scheme_for_parsing, extract_hostname


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Example.COM", "example.com"),
        ("https://www.Example.com/", "example.com"),
        ("http://www.example.com/path?q=1#frag", "example.com/path?q=1#frag"),
        ("https://example.com:8443/login", "example.com/login"),
        ("WWW.Example.COM/a", "example.com/a"),
        ("https://user:pass@www.example.com/x", "example.com/x"),
        ("http://192.168.1.1/admin", "192.168.1.1/admin"),
    ],
)
def test_normalize_url_contract(raw: str, expected: str) -> None:
    assert normalize_url(raw) == expected


def test_normalize_url_rejects_empty() -> None:
    with pytest.raises(ValueError):
        normalize_url("   ")


def test_bare_domain_host_parse_after_normalize() -> None:
    canon = normalize_url("https://www.foo.bar.com/path")
    assert canon == "foo.bar.com/path"
    assert extract_hostname(canon) == "foo.bar.com"


def test_port_only_authority_is_parseable_after_normalize() -> None:
    # Historical FE bug: host:port without scheme looked like a URI scheme.
    canon = normalize_url("https://evil.example:8080/phish")
    assert ":" not in canon.split("/")[0] or canon.startswith("[")
    assert extract_hostname(canon) == "evil.example"
    assert ensure_scheme_for_parsing(canon).startswith("http://")


def test_extract_features_applies_canonicalization() -> None:
    bare = extract_features_single("example.com")
    full = extract_features_single("https://www.example.com/")
    assert bare["url_length"] == full["url_length"]
    assert bare["domain_length"] == full["domain_length"]
    assert bare["num_dots"] == full["num_dots"]


def test_nested_scheme_in_query_does_not_break_host_parse() -> None:
    """After stripping the outer scheme, query ``https://`` must not look schemed."""
    raw = (
        "http://129.226.210.78/v3/signin?"
        "continue=https://accounts.google.com/&amp;xrealip=1.2.3.4"
    )
    canon = normalize_url(raw)
    assert canon.startswith("129.226.210.78/")
    assert extract_hostname(canon) == "129.226.210.78"
    feats = extract_features_single(raw)
    assert feats["has_ip_address"] in (True, 1)
    assert feats["domain_length"] == len("129.226.210.78")


def test_ensure_scheme_ignores_embedded_colon_slash() -> None:
    bare = "evil.com/path?next=https://victim.example/login"
    ready = ensure_scheme_for_parsing(bare)
    assert ready.startswith("http://evil.com/")
    assert extract_hostname(bare) == "evil.com"


def test_feature_matrix_version_is_v2() -> None:
    assert FEATURE_MATRIX_VERSION == "v2"
    assert FEATURE_MATRIX_FILENAME == "url_features_v2.csv"
    assert FEATURE_ENGINEERING_CONTRACT == "fe_v2_canonical"
