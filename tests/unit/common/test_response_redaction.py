"""Unit tests for registry.common.response_redaction."""

import base64
import json
from urllib.parse import quote

import pytest

from registry.common.response_redaction import (
    MIN_REDACT_CHARS,
    REDACTED,
    StreamRedactor,
    header_value_secrets,
    redact,
    secret_forms,
)

pytestmark = pytest.mark.unit

SECRET: str = "abc/DEF+ghi=123"


class TestSecretForms:
    """Tests for secret_forms."""

    def test_covers_raw_url_and_json_forms(self):
        forms = secret_forms(SECRET)
        assert SECRET.encode() in forms
        assert quote(SECRET, safe="").encode() in forms
        assert json.dumps(SECRET)[1:-1].replace("/", "\\/").encode() in forms

    def test_covers_basic_auth_encoding(self):
        forms = secret_forms(SECRET, basic_username="user")
        assert base64.b64encode(f"user:{SECRET}".encode()) in forms

    def test_skips_empty_and_short_values(self):
        assert secret_forms("", None, "x" * (MIN_REDACT_CHARS - 1)) == ()

    def test_longest_form_first(self):
        forms = secret_forms(SECRET)
        assert list(forms) == sorted(forms, key=len, reverse=True)


class TestHeaderValueSecrets:
    """Tests for header_value_secrets."""

    @pytest.mark.parametrize("scheme", ["Bearer", "bearer", "Basic", "Token", "ApiKey"])
    def test_scheme_value_also_yields_the_token(self, scheme):
        assert header_value_secrets(f"{scheme} {SECRET}") == [f"{scheme} {SECRET}", SECRET]

    def test_plain_value_yields_itself(self):
        assert header_value_secrets(SECRET) == [SECRET]

    def test_empty_value_yields_nothing(self):
        assert header_value_secrets("") == []
        assert header_value_secrets(None) == []


class TestRedact:
    """Tests for redact."""

    def test_replaces_every_form(self):
        data = f"a={SECRET}&b={quote(SECRET, safe='')}".encode()
        assert redact(data, secret_forms(SECRET)) == b"a=" + REDACTED + b"&b=" + REDACTED

    def test_leaves_other_bytes_alone(self):
        assert redact(b"nothing here", secret_forms(SECRET)) == b"nothing here"


class TestStreamRedactor:
    """Tests for StreamRedactor."""

    def _run(self, chunks: list[bytes]) -> tuple[list[bytes], bytes]:
        redactor = StreamRedactor(secret_forms(SECRET))
        released = [redactor.feed(chunk) for chunk in chunks]
        return released, b"".join(released) + redactor.flush()

    def test_form_inside_one_chunk_is_redacted(self):
        _, body = self._run([f"x={SECRET};".encode()])
        assert body == b"x=" + REDACTED + b";"

    @pytest.mark.parametrize("split", [1, 4, len(SECRET) - 1])
    def test_form_split_across_chunks_is_redacted(self, split):
        data = f"links: api_key={SECRET}&page=2".encode()
        cut = data.index(SECRET.encode()) + split
        _, body = self._run([data[:cut], data[cut:]])
        assert SECRET.encode() not in body
        assert body == b"links: api_key=" + REDACTED + b"&page=2"

    def test_form_split_byte_by_byte_is_redacted(self):
        data = f"[{SECRET}]".encode()
        _, body = self._run([bytes([b]) for b in data])
        assert body == b"[" + REDACTED + b"]"

    def test_chunk_without_a_partial_match_is_released_at_once(self):
        released, _ = self._run([b"data: one\n\n", b"data: two\n\n"])
        assert released == [b"data: one\n\n", b"data: two\n\n"]

    def test_only_the_possible_prefix_is_held(self):
        redactor = StreamRedactor(secret_forms(SECRET))
        assert redactor.feed(b"event abc") == b"event "
        assert redactor.feed(b" done") == b"abc done"
        assert redactor.flush() == b""

    def test_flush_releases_a_trailing_partial_match(self):
        redactor = StreamRedactor(secret_forms(SECRET))
        assert redactor.feed(b"end abc/D") == b"end "
        assert redactor.flush() == b"abc/D"

    def test_no_forms_passes_everything_through(self):
        redactor = StreamRedactor(())
        assert redactor.feed(b"abc") == b"abc"
        assert redactor.flush() == b""
