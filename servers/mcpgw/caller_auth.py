"""
Authenticate registry calls as the calling user, never as the service.

Some registry routes answer for whoever is signed in: the skills a user may
read, the per-user OAuth connections in their vault. A call to one of them
must carry the caller's own bearer token. The static API token and the M2M
token that ``server._get_registry_headers`` prefers would make the registry
answer for the service account instead.

This module imports nothing from fastmcp, so the repo-root unit tests can
import ``server.py`` with fastmcp stubbed.
"""

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

# Read in the order the auth server's /validate authenticates them, so the
# registry sees the credential the gateway authorized.
CALLER_TOKEN_HEADERS: tuple[str, ...] = ("x-authorization", "authorization")
BEARER_PREFIX: str = "bearer "


class MissingCallerTokenError(ValueError):
    """The request carries no valid bearer token for the calling user."""


def _header_value(
    headers: Any,
    name: str,
) -> str | None:
    """Read one HTTP header case-insensitively from Starlette Headers or a plain mapping."""
    value = headers.get(name)
    if value is not None:
        return value if isinstance(value, str) else None
    if isinstance(headers, Mapping):
        target = name.lower()
        for key, raw in headers.items():
            if isinstance(key, str) and key.lower() == target:
                return raw if isinstance(raw, str) else None
    return None


def validate_bearer_token(
    token: str,
) -> str:
    """Strip and validate a raw bearer token before placing it in an HTTP header.

    Args:
        token: Raw bearer token without its ``Bearer`` prefix.

    Returns:
        The stripped token string.

    Raises:
        MissingCallerTokenError: The token is empty or contains whitespace or
            control characters.
    """
    if not isinstance(token, str):
        raise MissingCallerTokenError("The registry call needs a valid bearer token")
    cleaned = token.strip()
    if not cleaned or any(ord(ch) <= 32 or ord(ch) == 127 for ch in cleaned):
        raise MissingCallerTokenError("The registry call needs a valid bearer token")
    return cleaned


def caller_bearer_token(
    ctx: Any,
) -> str:
    """Return the caller's bearer token, selecting X-Authorization before Authorization.

    Matches the auth server's ``/validate`` precedence: the first non-empty
    header wins. If ``X-Authorization`` is present and non-empty but malformed,
    this fails closed rather than falling back to ``Authorization``.

    Args:
        ctx: The fastmcp ``Context`` of the current request.

    Returns:
        The bearer token without its ``Bearer`` prefix.

    Raises:
        MissingCallerTokenError: The request has no HTTP headers or no valid bearer token.
    """
    try:
        request = ctx.request_context.request if ctx.request_context else None
    except (AttributeError, RuntimeError, ValueError):
        request = None
    headers = getattr(request, "headers", None)
    if headers is None:
        raise MissingCallerTokenError("The registry call needs an authenticated HTTP request")

    selected: str | None = None
    for name in CALLER_TOKEN_HEADERS:
        raw = _header_value(headers, name)
        if raw:
            selected = raw.strip()
            break

    if not selected or not selected.lower().startswith(BEARER_PREFIX):
        raise MissingCallerTokenError(
            "The registry call needs a bearer token in X-Authorization or Authorization"
        )
    return validate_bearer_token(selected[len(BEARER_PREFIX) :])


def forwarded_host_headers(
    external_url: str,
) -> dict[str, str]:
    """Build X-Forwarded-Host/Proto headers from the configured public registry URL.

    Args:
        external_url: Public registry URL, or an empty string when unset.

    Returns:
        Forwarding headers when ``external_url`` carries a hostname, else empty.
    """
    if not external_url:
        return {}
    parsed = urlparse(external_url)
    if not parsed.hostname:
        return {}
    return {
        "X-Forwarded-Host": parsed.netloc,
        "X-Forwarded-Proto": parsed.scheme or "https",
    }


def caller_registry_headers(
    token: str,
    external_url: str,
) -> dict[str, str]:
    """Build registry headers that carry only the caller's token.

    Args:
        token: The caller's bearer token, from ``caller_bearer_token``.
        external_url: Public registry URL. When set, it is sent as
            X-Forwarded-Host/Proto so the registry builds public URLs.

    Returns:
        Headers for one registry request.
    """
    validated = validate_bearer_token(token)
    return {
        "X-Authorization": f"Bearer {validated}",
        **forwarded_host_headers(external_url),
    }
