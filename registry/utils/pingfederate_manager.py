"""PingFederate admin API manager for M2M (service account) operations.

This module exposes a single async helper that creates or updates an OAuth2
``CLIENT_CREDENTIALS`` client in PingFederate via its admin API. It is the
PingFederate equivalent of ``keycloak_manager.create_service_account_client``.

Design note (groups):
    PingFederate's ``client_credentials`` access tokens do NOT carry group
    claims by default. The registry stores M2M client groups in the
    ``idp_m2m_clients`` MongoDB collection, and the auth-server enriches M2M
    tokens from that collection at validation time. So the helper here does
    NOT attach groups inside PingFederate; it only creates the OAuth client
    and returns the credentials. The caller (``management_routes.py``) is
    responsible for writing the groups into ``idp_m2m_clients``.

The PingFederate admin API contract (verb, path, headers, payload shape)
matches the bash bootstrap at ``pingfederate/setup/init-pingfederate.sh``
Step 6 (lines 151-175).
"""

import logging
import os
import re
import secrets
import ssl
from functools import cache
from typing import Any

from .url_guard import (
    AsyncHTTPClient,
    HTTPStatusError,
    RequestError,
    shared_plain_async_client,
)

# Configure logging with basicConfig
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

logger = logging.getLogger(__name__)


# Configuration -- mirrors registry.api.iam_user_groups_routes
_PF_ADMIN_URL: str = os.environ.get("PF_ADMIN_URL", "https://pingfederate:9999")
_PF_ADMIN_USER: str = os.environ.get("PF_ADMIN_USER", "administrator")
_PF_ADMIN_API_BASE: str = "/pf-admin-api/v1"
_PF_HTTP_TIMEOUT: float = 10.0

# Environment variable name for the PingFederate admin API password. It has no
# default: the password is a secret and must be supplied by the deployment.
_PF_ADMIN_PASS_ENV: str = "PF_ADMIN_PASS"

# Well-known development password that must never be used to authenticate to a
# PingFederate admin API. It historically shipped as a hardcoded code default
# and as docker-compose/Terraform fallbacks; rejecting it here makes every
# deployment surface fail closed even if the weak value is supplied via the
# environment.
_PF_ADMIN_PASS_DENYLIST: frozenset[str] = frozenset({"2FederateM0re"})

# TLS verification for the PingFederate admin API connection.
#
# Verification is ON by default (fail closed): admin credentials must never be
# sent over an unauthenticated TLS channel. A private/self-signed PingFederate
# admin certificate is trusted explicitly by pointing PF_ADMIN_CA_BUNDLE at a
# PEM file (the CA that signed the admin cert), NOT by disabling verification.
#
# PF_ADMIN_TLS_INSECURE is a last-resort, dev-only escape hatch that fully
# disables verification. It defaults OFF, requires an explicit opt-in, is
# loudly logged, and should never be set in production.
_PF_ADMIN_CA_BUNDLE_ENV: str = "PF_ADMIN_CA_BUNDLE"
_PF_ADMIN_TLS_INSECURE_ENV: str = "PF_ADMIN_TLS_INSECURE"
_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})

# clientId allowed character set per PingFederate admin API:
# alphanumerics, dash, underscore, period, length 1-256.
_CLIENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-.]{1,256}$")


class PingFederateAdminError(Exception):
    """Raised when an interaction with the PingFederate admin API fails."""


def _generate_client_secret() -> str:
    """Generate a 32-byte URL-safe random secret."""
    return secrets.token_urlsafe(32)


def _validate_client_id(
    client_id: str,
) -> None:
    """Validate that ``client_id`` matches PingFederate's accepted charset."""
    if not _CLIENT_ID_PATTERN.match(client_id):
        raise ValueError(
            f"Invalid client_id '{client_id}'. "
            "Must match ^[A-Za-z0-9_\\-.]{1,256}$ (alphanumerics, dash, underscore, period)."
        )


def _build_client_payload(
    client_id: str,
    client_secret: str,
    description: str | None,
) -> dict[str, Any]:
    """Build the PingFederate OAuth client payload.

    grantTypes is CLIENT_CREDENTIALS only. PingFederate rejects REFRESH_TOKEN
    for clients that don't issue refresh tokens (auth-code, implicit, RO-pwd).
    """
    return {
        "clientId": client_id,
        "name": description or f"M2M client: {client_id}",
        "clientAuth": {"type": "SECRET", "secret": client_secret},
        "grantTypes": ["CLIENT_CREDENTIALS"],
        "redirectUris": [],
        "enabled": True,
        "defaultAccessTokenManagerRef": {"id": "jwt"},
    }


def _get_pf_admin_pass() -> str:
    """Resolve the PingFederate admin password from the environment.

    The password is a secret with no safe default. It is read lazily at first
    use so that importing this module never requires it, but any code path that
    actually authenticates to the PingFederate admin API fails closed when the
    password is unset.

    Returns:
        The PingFederate admin API password.

    Raises:
        ValueError: If ``PF_ADMIN_PASS`` is unset, blank, or set to a known
            weak development default. Configure a strong value before using the
            PingFederate integration.
    """
    value = os.environ.get(_PF_ADMIN_PASS_ENV)
    if not value or not value.strip():
        raise ValueError(
            f"Required secret '{_PF_ADMIN_PASS_ENV}' is not set. "
            "Set the PingFederate admin API password in the environment before "
            "using the PingFederate integration."
        )
    if value in _PF_ADMIN_PASS_DENYLIST:
        raise ValueError(
            f"'{_PF_ADMIN_PASS_ENV}' is set to a well-known development default. "
            "Set a strong, unique PingFederate admin API password."
        )
    return value


@cache
def _pf_ca_context(
    ca_path: str,
) -> ssl.SSLContext:
    """Build the TLS context for a PingFederate admin CA bundle, once per path.

    Cached because the pooled egress client is keyed by its ``verify`` value and
    an ``ssl.SSLContext`` compares by identity: a fresh context per call would
    build a new connection pool for every admin request. The cache is unbounded,
    so a context is never evicted while its pooled client stays open; the process
    only sees the one path PF_ADMIN_CA_BUNDLE names. A failed load raises and is
    not cached. Rotating the bundle at the same path needs a restart.
    """
    return ssl.create_default_context(cafile=ca_path)


def _get_pf_verify() -> bool | ssl.SSLContext:
    """Resolve the TLS ``verify`` setting for the PingFederate admin client.

    The connection carries admin credentials, so TLS verification is enabled by
    default and fails closed. A private or self-signed PingFederate admin
    certificate is trusted explicitly by pointing ``PF_ADMIN_CA_BUNDLE`` at the
    PEM file for the signing CA. Disabling verification entirely is a dev-only
    escape hatch gated behind ``PF_ADMIN_TLS_INSECURE``.

    Resolution order:
        1. If ``PF_ADMIN_TLS_INSECURE`` is truthy, return ``False`` (verification
           disabled) after logging a prominent warning. Explicit opt-in only.
        2. If ``PF_ADMIN_CA_BUNDLE`` is set, load it into an SSL context that
           verifies the peer against that CA. A missing/unreadable file fails
           closed with ``ValueError`` rather than falling back to system trust.
        3. Otherwise return ``True`` (verify against the system trust store).

    Returns:
        ``True`` for default system-trust verification, an ``ssl.SSLContext``
        pinned to the configured CA bundle, or ``False`` when the dev-only
        insecure escape hatch is explicitly enabled.

    Raises:
        ValueError: If ``PF_ADMIN_CA_BUNDLE`` is set but the file is missing or
            cannot be loaded (fail closed instead of silently verifying against
            the default trust store).
    """
    insecure = os.environ.get(_PF_ADMIN_TLS_INSECURE_ENV, "").strip().lower()
    if insecure in _TRUTHY_VALUES:
        logger.warning(
            "%s is enabled: TLS verification for the PingFederate admin API is "
            "DISABLED. This is insecure and must only be used in local "
            "development. Configure %s with the admin certificate's CA instead.",
            _PF_ADMIN_TLS_INSECURE_ENV,
            _PF_ADMIN_CA_BUNDLE_ENV,
        )
        return False

    ca_bundle = os.environ.get(_PF_ADMIN_CA_BUNDLE_ENV)
    if ca_bundle and ca_bundle.strip():
        ca_path = ca_bundle.strip()
        if not os.path.isfile(ca_path):
            raise ValueError(
                f"{_PF_ADMIN_CA_BUNDLE_ENV} points to '{ca_path}', which does not "
                "exist or is not a file. Provide a readable PEM CA bundle for the "
                "PingFederate admin certificate."
            )
        try:
            return _pf_ca_context(ca_path)
        except (ssl.SSLError, OSError) as exc:
            raise ValueError(
                f"Failed to load {_PF_ADMIN_CA_BUNDLE_ENV} '{ca_path}': "
                f"{type(exc).__name__}. Provide a valid PEM CA bundle."
            ) from exc

    return True


def _pf_auth() -> tuple[str, str]:
    """Return basic-auth tuple for PingFederate admin API.

    Raises:
        ValueError: If the ``PF_ADMIN_PASS`` secret is not configured.
    """
    return (_PF_ADMIN_USER, _get_pf_admin_pass())


def _pf_headers() -> dict[str, str]:
    """Return required headers for PingFederate admin API."""
    return {
        "X-XSRF-Header": "PingFederate",
        "Content-Type": "application/json",
    }


async def _client_exists(
    client: AsyncHTTPClient,
    client_id: str,
) -> bool:
    """
    Check whether an OAuth client with ``client_id`` already exists in PingFederate.

    Returns True on HTTP 200, False on HTTP 404. Any other status is a hard error
    so the caller does not blindly attempt to create or update.
    """
    url = f"{_PF_ADMIN_URL}{_PF_ADMIN_API_BASE}/oauth/clients/{client_id}"
    response = await client.get(
        url, auth=_pf_auth(), headers=_pf_headers(), timeout=_PF_HTTP_TIMEOUT
    )

    if response.status_code == 200:
        return True
    if response.status_code == 404:
        return False

    logger.error(
        "PingFederate existence check for client '%s' failed: status_code=%s",
        client_id,
        response.status_code,
    )
    raise PingFederateAdminError(
        f"PingFederate existence check failed (status_code={response.status_code})"
    )


async def _create_or_update_client(
    client: AsyncHTTPClient,
    client_id: str,
    payload: dict[str, Any],
) -> None:
    """
    Create or update an OAuth client in PingFederate.

    Performs a GET to determine existence, then PUTs (update) or POSTs (create).
    Raises ``PingFederateAdminError`` on any non-2xx response.
    """
    exists = await _client_exists(client, client_id)

    if exists:
        url = f"{_PF_ADMIN_URL}{_PF_ADMIN_API_BASE}/oauth/clients/{client_id}"
        response = await client.put(
            url, auth=_pf_auth(), headers=_pf_headers(), json=payload, timeout=_PF_HTTP_TIMEOUT
        )
        action = "update"
    else:
        url = f"{_PF_ADMIN_URL}{_PF_ADMIN_API_BASE}/oauth/clients"
        response = await client.post(
            url, auth=_pf_auth(), headers=_pf_headers(), json=payload, timeout=_PF_HTTP_TIMEOUT
        )
        action = "create"

    if not (200 <= response.status_code < 300):
        # Log PF's response body server-side to aid debugging (PF returns a
        # validation-error JSON document on 422). Do NOT echo the body to
        # the caller: it can leak admin-API context.
        try:
            response_body = response.text
        except Exception:
            response_body = "<unreadable>"
        logger.error(
            "PingFederate client %s for '%s' failed: status_code=%s body=%s",
            action,
            client_id,
            response.status_code,
            response_body,
        )
        raise PingFederateAdminError(
            f"PingFederate client {action} failed (status_code={response.status_code})"
        )

    logger.info("PingFederate client '%s' %sd successfully", client_id, action)


async def create_pingfederate_service_account_client(
    client_id: str,
    group_names: list[str],
    description: str | None = None,
) -> dict[str, Any]:
    """
    Create or update an OAuth2 client_credentials client in PingFederate.

    Idempotent: if the client already exists in PingFederate, its grant
    types/redirect URIs/secret are reset to the values below. The client
    secret is regenerated on every call.

    Note on groups: PingFederate's client_credentials access tokens do NOT
    carry group claims by default. The registry stores M2M client groups in
    the ``idp_m2m_clients`` MongoDB collection, and the auth-server enriches
    M2M tokens from that collection at validation time. This function does
    NOT attach groups inside PingFederate; it only creates the OAuth client
    and returns the credentials. The caller (``management_routes.py``) is
    responsible for writing the groups into ``idp_m2m_clients``.

    Args:
        client_id: OAuth client_id to create/update.
        group_names: Groups to attach to this M2M client (used by caller for
            MongoDB write; not used inside this function).
        description: Optional human-readable description (becomes PF client name).

    Returns:
        Dict with keys:
        - client_id: str (echoes input)
        - client_secret: str (newly generated)
        - groups: list[str] (echoes input -- caller persists)

    Raises:
        ValueError: client_id fails validation, the ``PF_ADMIN_PASS`` secret is
            not configured, or the configured ``PF_ADMIN_CA_BUNDLE`` is missing.
        PingFederateAdminError: PF admin API call failed.
    """
    _validate_client_id(client_id)

    client_secret = _generate_client_secret()
    payload = _build_client_payload(
        client_id=client_id,
        client_secret=client_secret,
        description=description,
    )

    try:
        client = shared_plain_async_client(verify=_get_pf_verify())
        await _create_or_update_client(client, client_id, payload)
    except (PingFederateAdminError, ValueError):
        # ValueError signals a configuration error (e.g. missing PF_ADMIN_PASS)
        # and must surface unchanged so the caller gets an actionable message
        # rather than an opaque PingFederateAdminError.
        raise
    except HTTPStatusError as exc:
        logger.error(
            "PingFederate admin API HTTP error for client '%s': %s",
            client_id,
            type(exc).__name__,
        )
        raise PingFederateAdminError(
            f"PingFederate admin API HTTP error ({type(exc).__name__})"
        ) from exc
    except RequestError as exc:
        logger.error(
            "PingFederate admin API request error for client '%s': %s",
            client_id,
            type(exc).__name__,
        )
        raise PingFederateAdminError(
            f"PingFederate admin API request error ({type(exc).__name__})"
        ) from exc
    except Exception as exc:
        logger.error(
            "PingFederate admin API unexpected error for client '%s': %s",
            client_id,
            type(exc).__name__,
        )
        raise PingFederateAdminError(
            f"PingFederate admin API unexpected error ({type(exc).__name__})"
        ) from exc

    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "groups": list(group_names),
    }
