"""Remove configured credential values from responses relayed to a caller.

Some APIs copy the request's credential into their response: api.nasa.gov, for
example, puts ``api_key=<key>`` into every pagination link even when the key
arrived in a header. When the gateway attaches a credential the caller never
supplied, every form of that value is replaced before the response goes back.

Used by the OpenAPI MCP bridge (``servers/openapi-mcp/guarded_transport.py``)
and by the auth server's generic proxy hop. Both images ship this file, so it
imports only the standard library.
"""

import base64
import json
from urllib.parse import (
    quote,
    quote_plus,
)

REDACTED: bytes = b"[REDACTED]"
# Shorter values are not redacted: they would match ordinary text everywhere.
MIN_REDACT_CHARS: int = 6
# Header schemes whose token may be echoed on its own, without the scheme word.
AUTH_SCHEME_PREFIXES: tuple[str, ...] = ("bearer ", "basic ", "token ", "apikey ")


def _json_forms(
    secret: str,
) -> set[str]:
    """How a JSON encoder may write the secret inside a string: escaped quotes and
    backslashes, \\uXXXX for non-ASCII, and the optional \\/ escape for "/"."""
    forms = {json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]}
    forms |= {form.replace("/", "\\/") for form in forms}
    return forms


def secret_forms(
    *secrets: str | None,
    basic_username: str | None = None,
) -> tuple[bytes, ...]:
    """Every form in which a backend is likely to echo a credential.

    The raw value, its URL-encoded forms, its JSON-escaped forms, and for basic
    auth the base64 of "user:password". Longest first, so a longer form is
    replaced before a shorter one inside it.

    Args:
        secrets: Credential values. Empty values and values shorter than
            MIN_REDACT_CHARS are skipped.
        basic_username: When set, also cover the basic-auth encoding.

    Returns:
        The byte forms to replace, longest first.
    """
    forms: set[str] = set()
    for secret in secrets:
        if not secret or len(secret) < MIN_REDACT_CHARS:
            continue
        forms.update({secret, quote(secret, safe=""), quote_plus(secret)})
        forms.update(_json_forms(secret))
        if basic_username is not None:
            forms.add(base64.b64encode(f"{basic_username}:{secret}".encode()).decode())
    return tuple(sorted((f.encode() for f in forms), key=len, reverse=True))


def header_value_secrets(
    value: str | None,
) -> list[str]:
    """The secret parts of one configured header value.

    The full value, plus the token alone when the value starts with an
    authorization scheme such as "Bearer ", because a backend may echo only
    the token.

    Args:
        value: A configured header value.

    Returns:
        The values to pass to secret_forms.
    """
    if not value:
        return []
    secrets = [value]
    lowered = value.lower()
    for prefix in AUTH_SCHEME_PREFIXES:
        if lowered.startswith(prefix):
            secrets.append(value[len(prefix) :].strip())
            break
    return secrets


def redact(
    data: bytes,
    forms: tuple[bytes, ...],
) -> bytes:
    """Replace every form of a credential in a response body or header value."""
    for form in forms:
        if form in data:
            data = data.replace(form, REDACTED)
    return data


class StreamRedactor:
    """Redact credential forms from a byte stream that arrives in chunks.

    A form can be split across two chunks, so the end of a chunk is held back
    only while it could be the start of a form. Everything else is released
    at once, so a stream of small events is not delayed.
    """

    def __init__(
        self,
        forms: tuple[bytes, ...],
    ) -> None:
        self._forms = forms
        self._held = b""

    def _partial_match_length(
        self,
        data: bytes,
    ) -> int:
        """Length of the longest suffix of data that begins some form."""
        longest = max((len(form) for form in self._forms), default=0)
        for size in range(min(longest - 1, len(data)), 0, -1):
            tail = data[-size:]
            if any(form.startswith(tail) for form in self._forms):
                return size
        return 0

    def feed(
        self,
        chunk: bytes,
    ) -> bytes:
        """Return the redacted bytes that are safe to send now."""
        data = redact(self._held + chunk, self._forms)
        keep = self._partial_match_length(data)
        self._held = data[len(data) - keep :] if keep else b""
        return data[: len(data) - keep] if keep else data

    def flush(
        self,
    ) -> bytes:
        """Return whatever is still held at the end of the stream."""
        data, self._held = self._held, b""
        return redact(data, self._forms)
