"""Unit tests for the URL path confinement helpers in registry.utils.url_guard.

path_escapes_base refuses "." and ".." segments in plain and percent-encoded
form, plus backslashes. decoded_subpath_reject_reason applies the stricter rule
for a caller sub-path that the ASGI server already decoded once: no "%" may be
left, and no control character, "?" or "#".
"""

import pytest

from registry.utils.url_guard import (
    decoded_subpath_reject_reason,
    path_escapes_base,
)

pytestmark = pytest.mark.unit


# Refused by both helpers: a dot segment or a backslash, in any encoding.
ESCAPING_PATHS: list[str] = [
    "..",
    ".",
    "a/../b",
    "a/./b",
    "a/..",
    "%2e%2e",
    "%2E%2e",
    ".%2e",
    "%2e.",
    "..%2f",
    "..%2Fadmin",
    "%2e%2e%2fadmin",
    "a%2f..%2fb",
    "%5c",
    "%5C..%5Cadmin",
    "a\\b",
    "\\..\\admin",
]

# Refused only as a decoded caller sub-path.
DECODED_ONLY_REFUSED: list[str] = [
    "%252e%252e",
    "%25",
    "a%2Fb",
    "with%20space",
    "a?b",
    "x?tenant=other&",
    "a#b",
    "x#",
    "a\x00b",
    "a\nb",
    "a\x7fb",
]

# Ordinary paths that must keep working.
ALLOWED_PATHS: list[str] = [
    "",
    "reports/2024",
    "a/.hidden",
    "a/..b",
    "a/b..",
    ".well-known/x",
    "v1.2/x",
    "x/...",
    "file.tar.gz",
    "with space",
    "café",
    "a:b",
]


class TestPathEscapesBase:
    """Tests for path_escapes_base."""

    @pytest.mark.parametrize("path", ESCAPING_PATHS)
    def test_refuses_dot_segments_and_backslashes(self, path):
        assert path_escapes_base(path)

    @pytest.mark.parametrize("path", ALLOWED_PATHS)
    def test_allows_ordinary_paths(self, path):
        assert not path_escapes_base(path)


class TestDecodedSubpathRejectReason:
    """Tests for decoded_subpath_reject_reason."""

    @pytest.mark.parametrize("path", ESCAPING_PATHS + DECODED_ONLY_REFUSED)
    def test_refuses_unsafe_subpaths(self, path):
        assert decoded_subpath_reject_reason(path) is not None

    @pytest.mark.parametrize("path", ALLOWED_PATHS)
    def test_allows_ordinary_subpaths(self, path):
        assert decoded_subpath_reject_reason(path) is None

    def test_double_encoded_dot_segment_names_the_percent(self):
        assert decoded_subpath_reject_reason("%2e%2e/admin") == "percent-encoded character"

    def test_literal_dot_segment_names_the_segment(self):
        assert decoded_subpath_reject_reason("../admin") == "dot segment or backslash"

    def test_query_delimiter_is_named(self):
        assert decoded_subpath_reject_reason("x?tenant=other") == "query or fragment delimiter"

    def test_control_character_is_named(self):
        assert decoded_subpath_reject_reason("a\x00b") == "control character"
