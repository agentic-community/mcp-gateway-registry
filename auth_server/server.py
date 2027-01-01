"""
Simplified Authentication server that validates JWT tokens against Amazon Cognito.
Configuration is passed via headers instead of environment variables.
"""

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import socket

# Import shared scopes loader and repository factory from registry common module
import sys
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache, wraps
from pathlib import Path
from string import Template
from typing import Any
from urllib.parse import unquote, urlparse

import boto3
import httpx
import jwt
import requests
import uvicorn
import yaml
from botocore.exceptions import ClientError
from fastapi import APIRouter, Cookie, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse

# Import metrics middleware
from internal_request_token import (
    VALIDATE_RESPONSE_HEADER_BUDGET,
    InternalTokenTooLargeError,
    mint_generic_proxy_token,
    mint_mcp_proxy_token,
    mint_registry_ui_token,
    verify_generic_proxy_token,
    verify_mcp_proxy_token,
)
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from jsonrpc_body import (
    AmbiguousJsonRpcBodyError,
    parse_jsonrpc_body,
)
from jwt.api_jwk import PyJWK
from mcp_apps_domain import RESOURCES_READ_METHOD as MCP_APPS_RESOURCES_READ_METHOD
from mcp_apps_domain import claude_ui_domain as mcp_apps_claude_ui_domain
from mcp_apps_domain import rewrite_ui_domains as mcp_apps_rewrite_ui_domains
from mcp_apps_domain import trusted_connector_url as mcp_apps_trusted_connector_url
from mcp_private_results import (
    mark_results_private,
    should_mark_private,
)
from metrics_middleware import add_auth_metrics_middleware
from starlette.background import BackgroundTask

try:
    from auth_path_stats import flush_loop as auth_path_flush_loop
    from auth_path_stats import flush_once as auth_path_flush_once
    from observability.mcp_tracing import (
        THREAD_CLASSIFY_BYTES,
        AuthorizationOutcome,
        ForwardOutcome,
        McpSpanContext,
        authorization_outcome_for_status,
        current_trace_claim,
        parse_trace_claim,
    )
    from observability.meters import (
        audit_integrity_degraded_total,
        record_generic_proxy_request,
        record_generic_proxy_slot_rejected,
        record_generic_proxy_stream_outcome,
        record_mcp_upstream_duration,
        redirect_rejected_total,
        token_mint_total,
        zero_init_metrics,
    )
except ImportError:
    from auth_server.auth_path_stats import flush_loop as auth_path_flush_loop
    from auth_server.auth_path_stats import flush_once as auth_path_flush_once
    from auth_server.observability.mcp_tracing import (
        THREAD_CLASSIFY_BYTES,
        AuthorizationOutcome,
        ForwardOutcome,
        McpSpanContext,
        authorization_outcome_for_status,
        current_trace_claim,
        parse_trace_claim,
    )
    from auth_server.observability.meters import (
        audit_integrity_degraded_total,
        record_generic_proxy_request,
        record_generic_proxy_slot_rejected,
        record_generic_proxy_stream_outcome,
        record_mcp_upstream_duration,
        redirect_rejected_total,
        token_mint_total,
        zero_init_metrics,
    )
try:
    from egress_obo import (
        OboConfigError,
        OboConsentRequired,
        OboExchangeError,
        OboReauthRequired,
        OboUnsupportedIdpError,
        obo_exchange,
    )
except ImportError:
    from auth_server.egress_obo import (
        OboConfigError,
        OboConsentRequired,
        OboExchangeError,
        OboReauthRequired,
        OboUnsupportedIdpError,
        obo_exchange,
    )

# Import provider factory
from providers.base import normalize_groups_claim
from providers.cognito import resolve_cognito_domain_prefix
from providers.factory import get_auth_provider
from providers.keycloak import _extract_keycloak_groups
from pydantic import (
    BaseModel,
    Field,
    StrictStr,
    ValidationInfo,
    field_validator,
)

sys.path.insert(0, "/app")
# Import MCP audit logging components
from registry.audit import models as audit_models
from registry.audit.mcp_logger import MCPLogger
from registry.audit.models import Identity, MCPServer, TokenMintAuditRecord
from registry.audit.request_id import new_audit_request_id, sanitize_correlation_id
from registry.audit.service import AuditLogger, NonDurableAuditError, enforce_durable_audit_sink
from registry.audit.sink import emit_audit_event
from registry.common.log_redaction import redact_url
from registry.common.mcp_protocol import (
    DENIED_BY_SCOPES,
    DENIED_NO_SCOPES,
    DENIED_ORIGIN,
    META_CLIENT_CAPABILITIES_KEY,
    access_denied_error,
    is_modern_request,
    request_meta,
    shape_result,
)
from registry.common.request_origin import (
    origin_of_url,
    origin_refusal,
)
from registry.common.response_redaction import (
    REDACTED,
    StreamRedactor,
    header_value_secrets,
    redact,
    secret_forms,
)
from registry.common.scopes_loader import reload_scopes_config
from registry.common.secret_key import validate_secret_key, validate_signing_secret
from registry.common.session_cookie import (
    SessionCookieAttributes,
    join_cookie_fields,
    session_cookie_attributes,
    session_cookie_values,
    single_session_cookie,
)
from registry.common.tool_grants import (
    has_wildcard,
    normalize_name_list,
    normalize_server_name,
    server_names_match,
    tool_call_allowed,
)
from registry.core.config import settings
from registry.egress_auth.fallback_key import is_fallback_shaped, username_fallback_key
from registry.egress_auth.service import canonical_auth_method
from registry.egress_auth.session_vault_user import session_vault_user_id

# Configure logging using shared module (RotatingFileHandler + optional MongoDB)
from registry.exceptions import UrlValidationError
from registry.repositories.factory import get_scope_repository, get_server_repository
from registry.utils.logging_setup import setup_logging as _setup_logging
from registry.utils.outbound_trace_context import outbound_trace_context_allowed
from registry.utils.request_utils import get_client_ip
from registry.utils.url_guard import (
    PROXY_PROFILE,
    decoded_subpath_reject_reason,
    guarded_async_client,
    is_builtin_airegistry_tools_outbound_url,
    path_escapes_base,
)

# Let setup_logging resolve the file path from settings.log_dir /
# {service_name}.log. Honors APP_LOG_DIR overrides and the new
# /var/log/containers/ai-registry default introduced by issue #987.
_auth_log_file = _setup_logging(service_name="auth-server")
logger = logging.getLogger(__name__)
logger.info(f"Auth-server logging configured. Writing to file: {_auth_log_file}")

# Import JWT constants from shared internal auth module.
#
# The issuer is shared (the same auth server issues both user and internal
# tokens). The AUDIENCE is deliberately NOT shared: user tokens use
# ``_USER_JWT_AUDIENCE`` ("mcp-registry") below, while internal service tokens
# use ``_INTERNAL_JWT_AUDIENCE`` ("mcp-internal"). Historically this file
# borrowed ``_INTERNAL_JWT_AUDIENCE`` for user tokens too, which collapsed the
# trust boundary between user and internal tokens (Security Finding 1). Keep
# these two audiences distinct.
from registry.auth.internal import (
    _INTERNAL_JWT_ISSUER as JWT_ISSUER,
)
from registry.auth.internal import validate_internal_auth

# Audience for end-user access tokens. MUST stay distinct from
# registry.auth.internal._INTERNAL_JWT_AUDIENCE ("mcp-internal").
_USER_JWT_AUDIENCE: str = "mcp-registry"

# Spellings accepted for ENTRA_ENABLED, matching the registry's Pydantic bool
# parsing so both services agree on whether Entra is active.
_ENTRA_ENABLED_TRUE: frozenset[str] = frozenset({"true", "1", "yes", "on", "t", "y"})
_ENTRA_ENABLED_FALSE: frozenset[str] = frozenset({"false", "0", "no", "off", "f", "n", ""})

# MCP access-token lifetimes are operator-configurable via the registry Settings
# (MCP_TOKEN_MAX_TTL_HOURS / MCP_TOKEN_DEFAULT_TTL_HOURS), defaulting to 24h max
# and 8h default. `settings` already clamps the max to a hardcoded 7-day absolute
# ceiling (see registry.core.config.MCP_TOKEN_ABSOLUTE_MAX_TTL_HOURS) and floors
# both at 1h, so no unbounded or non-positive lifetime is possible regardless of
# config. Sourced from the settings singleton at import (same pattern as
# MAX_TOKENS_PER_USER_PER_HOUR below). Issue #1477.
MAX_TOKEN_LIFETIME_HOURS = settings.mcp_token_max_ttl_hours
DEFAULT_TOKEN_LIFETIME_HOURS = settings.mcp_token_default_ttl_hours

# Maximum length (in characters) of the full Entra logout URL before we drop the
# optional id_token_hint. Entra ID rejects overly long logout requests with the
# documented error AADSTS90015 ("QueryStringTooLong"), which happens for users in
# many groups whose ID token JWT is large. Entra rejects against the entire
# request URL, so we measure scheme+host+path+query, not the query string alone.
# Microsoft does not publish the exact threshold, so this is a conservative
# empirical value chosen to stay well under observed failures. Entra still
# processes the logout without the hint (the only difference is a possible
# account-selection prompt for multi-account users).
MAX_LOGOUT_URL_LENGTH: int = 2000

# Recognized transport route tails for legacy URL parsing and direct proxy
# routing; a trusted registered path can itself end in one of these names.
MCP_TRANSPORT_ENDPOINTS: frozenset[str] = frozenset({"mcp", "sse", "messages"})

# Rate limiting for token generation (simple in-memory counter)
user_token_generation_counts: dict[str, int] = {}
MAX_TOKENS_PER_USER_PER_HOUR = int(os.environ.get("MAX_TOKENS_PER_USER_PER_HOUR", "100"))


# MCP tools/list filter configuration (Issue #1026).
#
# Prefer the canonical registry.core.config.settings fields when they
# exist; fall back to env vars so this module stays importable during
# the rollout window in which the Settings class may not yet carry the
# new fields (parallel agent work).
def _endpoint_is_localhost(url: str) -> bool:
    """Return True if the URL host is 127.0.0.1, ::1, or localhost."""
    from urllib.parse import urlsplit

    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def _log_otel_state() -> None:
    """Emit a single startup log line describing OTel SDK + legacy-flag state.

    Issue #1122: lets operators see at a glance whether OTel emission is
    active, which OTLP endpoint is configured, the export interval, and
    whether the legacy HTTP POST path is also enabled. Also warns if the
    OTLP endpoint uses HTTP to a non-localhost host.
    """
    from opentelemetry import metrics

    provider = metrics.get_meter_provider()
    provider_name = type(provider).__name__
    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    legacy = os.getenv("METRICS_LEGACY_HTTP_POST", "false").lower() == "true"
    interval_ms = os.getenv("OTEL_METRIC_EXPORT_INTERVAL_MS", "15000")

    if "NoOp" in provider_name or "Default" in provider_name or "Proxy" in provider_name:
        logger.warning(
            "OTel metrics DISABLED (provider=%s). Set OTEL_EXPORTER_OTLP_ENDPOINT "
            "or OTEL_EXPORTER_PROMETHEUS_HOST to enable. Legacy HTTP POST: %s.",
            provider_name,
            legacy,
        )
        return

    logger.info(
        "OTel metrics enabled (provider=%s, endpoint=%s, interval_ms=%s, legacy_http_post=%s)",
        provider_name,
        otlp_endpoint,
        interval_ms,
        legacy,
    )

    if otlp_endpoint.startswith("http://") and not _endpoint_is_localhost(otlp_endpoint):
        logger.warning(
            "OTEL_EXPORTER_OTLP_ENDPOINT uses http:// to a non-localhost host (%s). "
            "Telemetry will be UNENCRYPTED in transit. Use https:// in production.",
            otlp_endpoint,
        )


def _read_mcp_filter_enabled() -> bool:
    try:
        value = getattr(settings, "mcp_tools_list_filter_enabled", None)
        if value is not None:
            return bool(value)
    except Exception:  # nosec B110 - settings attr optional; falls back to env
        pass
    raw = os.getenv("MCP_TOOLS_LIST_FILTER_ENABLED", "true").lower()
    return raw in ("true", "1", "yes")


# Validator ``method`` values for a bearer JWT that /validate verified with an
# IdP that has an OBO exchange path. Only these sign ``obo_subject_sha256`` into
# the hop token, so only these may be served from the OBO token cache.
_OBO_SUBJECT_VERIFIED_METHODS: frozenset[str] = frozenset({"entra", "keycloak", "oidc"})

# Validator ``method`` an Okta bearer reports. An Okta user access token puts the
# user's editable login in ``sub`` and the immutable user id in ``uid``, so the
# egress vault key for this method comes from _okta_user_id only.
_OKTA_BEARER_METHOD: str = "okta"

# Login providers that speak OpenID Connect, so every login returns the
# account's ``sub``. A login through one of them that maps no subject is refused
# (see _require_login_subject), as is any login whose token response carried an
# id_token: the session would otherwise key the egress vault on the username,
# which the IdP may let another account hold later.
_OIDC_LOGIN_PROVIDERS: frozenset[str] = frozenset(
    {
        "keycloak",
        "cognito",
        "entra",
        "okta",
        "auth0",
        "pingfederate",
        "oidc",
    }
)


def _trusted_egress_user_claim(validation_result: dict) -> str | None:
    """The ``egress_user`` claim, but ONLY from a token this gateway minted.

    ``egress_user`` is an identity-keying claim: it names the human whose egress
    vault bucket a vend reads, and it is the only place the real OIDC ``sub``
    appears on a self-signed USER token (whose own ``sub`` is the login username
    -- see ``generate_user_token``). Trust it only when the token is
    ``self_signed``, where provenance is guaranteed. A JWT / M2M / other-issuer
    token could otherwise carry an attacker-chosen ``egress_user`` and point the
    vend -- or an audit record's durable identity -- at a victim.

    Gateway-built paths (session cookie, federation, network-trusted) never set
    the claim, so the gate is a no-op for them.

    Shared by ``_canonical_egress_user`` (the vault key) and
    ``_audit_identity_claims`` (the audit record's durable identity) so the two
    resolve the same human from the same claim under ONE trust gate -- duplicating
    the gate is how such gates drift apart.
    """
    if validation_result.get("method") != AUTH_METHOD_SELF_SIGNED:
        return None
    return (validation_result.get("data") or {}).get("egress_user") or None


def _okta_user_id(validation_result: dict) -> str | None:
    """The immutable account id of a raw Okta bearer, or None for any other token.

    An Okta user access token carries the user's login (editable, often an
    email, and movable to another user) in ``sub``, the immutable user id in
    ``uid``, and the client it was issued to in ``cid``; the Okta id_token, and
    so the cookie session, carries that user id as ``sub``. A client-credentials
    token has no ``uid`` and is issued to itself, so its ``sub`` equals its
    ``cid`` (the client id the Okta provider reports as ``client_id``).

    For an Okta bearer this returns ``uid`` when it is a non-empty string, else
    ``sub`` when it is a non-empty string equal to ``cid`` (a machine token),
    else ``""``: a user token without a usable ``uid`` has no key, and falling
    back to its ``sub`` would key the vault on the login. Read only when the
    Okta provider validated the token (``method == "okta"``), so no other
    issuer can choose the identity this returns.

    Shared by ``_canonical_egress_user`` (the vault key) and
    ``_audit_identity_claims`` (the audit subject) so both apply one rule.

    Args:
        validation_result: A validator result with ``method`` and ``data``.

    Returns:
        None when the token is not an Okta bearer; otherwise its account id, or
        ``""`` when it carries none.
    """
    if validation_result.get("method") != _OKTA_BEARER_METHOD:
        return None
    data = validation_result.get("data") or {}
    okta_user_id = data.get("uid")
    if isinstance(okta_user_id, str) and okta_user_id:
        return okta_user_id
    subject = data.get("sub")
    if isinstance(subject, str) and subject and subject == data.get("cid"):
        return subject
    return ""


def _canonical_egress_user(validation_result: dict) -> str:
    """The stable per-user id the egress vault keys on, for ONE human identity.

    Must resolve to the SAME value on the consent-write path (browser cookie
    session) and the vend path (bearer token), or the user's vaulted token is
    written under one id and looked up under another -> permanent vend miss.

    Uses the IdP's immutable account id, which for every OIDC provider except
    Okta is the ``sub`` claim, present in BOTH id_tokens and access tokens. This
    avoids ``preferred_username``, which some IdPs (notably Entra) omit from
    ACCESS tokens, so the browser id_token (has it) and a DCR client's bearer
    access token (lacks it) would otherwise key differently. It also avoids every
    name an IdP lets an account change or lets a later account reuse: a Cognito
    username is freed when its user is deleted, and an Okta login is editable. A
    key built on one of those hands the old account's vaulted tokens to whoever
    holds the name next.

    Resolution (first hit wins):
      0. A session cookie (``method == "session_cookie"``): the key the login
         stored on the session, read through ``session_vault_user_id``
         (``registry/egress_auth/session_vault_user.py``) and nothing else. The
         registry's raw cookie path (``enhanced_auth``) and the token mint read
         the session through the same function, so no other session field (its
         ``provider`` or ``username``, which each service projects on its own)
         can split the consent write from the vend. The stored key is the
         account id, or for a non-OIDC login that mapped none, the namespaced
         username fallback key computed at login (see
         ``_login_vault_user_id``). A session without a stored key keys on
         nothing, whatever its ``subject``.
      1. ``data.egress_user`` -- the explicit canonical egress id stamped onto a
         gateway-issued self-signed USER token (see ``generate_user_token``). That
         token's ``sub`` is the login username -- NOT the OIDC sub -- so without
         this claim a Cursor/Claude bearer minted from a browser login would key
         the vault on the username while the cookie-consent path keyed on the OIDC
         sub, and the vend would miss the vaulted token ("0 tools"). Checked FIRST
         so it wins over the self-signed token's username ``sub`` -- but ONLY when
         the token is ``self_signed`` (minted by this gateway); it is ignored on
         any other method so an external issuer cannot inject a vault key.
      1b. On a ``self_signed`` token WITHOUT ``egress_user``, resolution STOPS and
         returns ``""``. Steps 2-4 below would resolve the login username (that
         token's ``sub`` is the username by construction, and on Keycloak the
         login username is the user's email), which is a DIFFERENT identifier
         namespace from the OIDC sub the consent path wrote. Crossing namespaces
         silently keys the vault on a second, parallel identity for the same
         human -> the vend reads an empty bucket and every per-user egress server
         returns 0 tools with nothing logged. Fail closed instead; the caller
         re-mints a token that carries the claim.
      1c. Okta (``method == "okta"``): resolution STOPS at ``_okta_user_id``:
         ``data.uid`` when it is a non-empty string, else ``data.sub`` only on a
         client-credentials token (``sub == cid``, the client id), else ``""``.
         An Okta user access token's ``sub`` is the user's login, which an
         administrator can edit or move to another user; ``uid`` is the
         immutable user id, the same value the Okta id_token (and so the
         session) carries as ``sub``. A user token without a usable ``uid``
         therefore has no key and the vend refuses it. ``uid`` is read for this
         method only, never for another issuer.
      2. ``data.sub`` -- the raw IdP subject. Bearer paths expose the verified
         claims here.
      3. ``data.subject`` -- a ``subject`` claim on a bearer with no ``sub``.
      4. top-level ``sub`` -- direct-token paths that surface it there (the
         ``SimplifiedCognitoValidator`` boto3 branch, whose ``data`` holds the
         GetUser response rather than claims).
      5. No account id: ``""``. The provider validators accept a bearer with
         no ``sub`` (a Keycloak client without the ``basic`` scope issues one),
         and the only name left on it is the login (``preferred_username``),
         which an admin can rename and a later account can take. Keying on it
         would let a PAT stored under that name reach the next holder, so such
         a bearer owns no bucket and the vend and registry routes refuse it.
         Only a session gets a username fallback key, computed once at login
         for a non-OIDC provider (those providers have no bearer path), and a
         token ``/internal/tokens`` mints from that session carries it.

    An IdP account id (steps 1c-4) that starts with the fallback-key prefix
    (``is_fallback_shaped``) keys nothing: a provider whose ``subject_claim``
    names a user-chosen value could otherwise return ``name:github:alice`` and
    read that fallback user's connections. Two values are exempt because the
    gateway wrote them: a session's stored key (the login refused a
    fallback-shaped subject before storing it), and the ``egress_user`` of a
    ``self_signed`` token (step 1), which only ``generate_user_token`` stamps,
    from the session's stored key or from a body value it refuses when
    fallback-shaped.
    """
    data = validation_result.get("data") or {}
    method = validation_result.get("method")
    if method == "session_cookie":
        return session_vault_user_id(data)
    if method == AUTH_METHOD_SELF_SIGNED:
        # No ``egress_user`` on a token this gateway minted itself means the claim
        # was never stamped (a token minted before the claim existed, or a mint
        # path that failed to resolve it). The remaining candidates below are the
        # LOGIN USERNAME for this token type, not the OIDC sub (a different
        # identifier namespace), so returning one of them would silently key the
        # vault on a second identity for the same human. Fail closed.
        # The claim is read through _trusted_egress_user_claim so the trust gate
        # stays in one place, shared with the audit identity path. A
        # fallback-shaped value is kept: only generate_user_token writes this
        # claim, and it stamps a fallback key only from the session that owns it.
        return _trusted_egress_user_claim(validation_result) or ""
    okta_user_id = _okta_user_id(validation_result)
    if okta_user_id is not None:
        account_id = okta_user_id
    else:
        account_id = data.get("sub") or data.get("subject") or validation_result.get("sub") or ""
    return "" if is_fallback_shaped(account_id) else account_id


# Upper bound on a single audit identity value. Two reasons: these values are
# signed into the mcp-proxy token, which rides back as the /validate response
# header nginx copies (an oversized response header fails the request with
# "upstream sent too big header"), and they land in audit records read by
# operators. No real identifier comes close -- a UPN, an OIDC sub, and a GUID
# pair are all well under this -- so a value that exceeds it is malformed, and
# truncating beats either dropping the record or inflating every request.
_MAX_AUDIT_CLAIM_LEN: int = 256

# The audit display identity when no claim identified the caller. Named because
# `_audit_identity_display` produces it and the mcp-proxy OBO hop tests for it to
# avoid preferring it over a verified principal; a literal in both places is how
# the two drift apart.
AUDIT_IDENTITY_ANONYMOUS: str = "anonymous"


def _claim_str(value: object) -> str | None:
    """Coerce a raw JWT/session claim to a bounded, non-empty ``str``, or ``None``.

    The audit record models type these fields as ``str``, and Pydantic does not
    coerce -- so a claim arriving as a non-string (a Keycloak multivalued mapper
    emitting a JSON array, a numeric directory id) raises ValidationError inside
    the BEST-EFFORT audit emit, which swallows it and silently drops the entire
    record while the request itself succeeds. That is audit evasion by claim
    shape. Claim types come from the IdP, not from us, so they are not ours to
    assume: normalize here so an unusable shape degrades ONE field to ``None``
    instead of losing the event.

    A list/tuple resolves to its first usable member (the multivalued-claim
    case). ``bool`` is rejected outright: ``True`` is not an identifier, and
    ``isinstance(True, int)`` would otherwise stringify it to ``"True"``.
    Anything longer than ``_MAX_AUDIT_CLAIM_LEN`` is truncated.

    A string is stripped before the emptiness test, so an all-whitespace claim
    resolves to ``None`` rather than being stored as an identity value: `"   "`
    is truthy, and a record whose principal name is three spaces identifies
    nobody while looking like it does. Surrounding whitespace is not part of any
    identifier, so trimming it also makes an equality lookup match.

    Every lossy outcome increments ``audit_integrity_degraded_total`` with
    ``reason="claim_dropped"`` so the degradation is rate-alertable instead of
    silent. Counted ONLY when a value that was actually PRESENT is coerced away
    (bool, unusable type) or truncated; an ABSENT claim (``None`` / ``""`` /
    empty list / whitespace only) is normal for every IdP that omits it and
    increments nothing, which is what keeps the series alertable. A list's
    unusable MEMBERS account for themselves via the recursive call, so the
    container never double-counts.
    """
    if isinstance(value, str):
        trimmed = value.strip()
        if len(trimmed) > _MAX_AUDIT_CLAIM_LEN:
            audit_integrity_degraded_total.add(1, {"reason": "claim_dropped"})
            return trimmed[:_MAX_AUDIT_CLAIM_LEN]
        return trimmed or None
    if isinstance(value, bool):
        audit_integrity_degraded_total.add(1, {"reason": "claim_dropped"})
        return None
    if isinstance(value, int | float):
        coerced_number = str(value)
        if len(coerced_number) > _MAX_AUDIT_CLAIM_LEN:
            audit_integrity_degraded_total.add(1, {"reason": "claim_dropped"})
        return coerced_number[:_MAX_AUDIT_CLAIM_LEN]
    if isinstance(value, list | tuple):
        for item in value:
            coerced = _claim_str(item)
            if coerced:
                return coerced
        return None
    if value is not None:
        audit_integrity_degraded_total.add(1, {"reason": "claim_dropped"})
    return None


def _audit_identity_display(validation_result: dict) -> str:
    """The human-readable identity to record in AUDIT logs, for ONE human.

    This is the counterpart to ``_canonical_egress_user``: that function resolves
    the STABLE, provider-agnostic ``sub`` used to key the egress vault and bind
    the OBO principal; this one resolves the most human-READABLE identity so an
    operator reading an audit record knows who to contact without a reverse
    lookup against the IdP. The two are intentionally separate -- do NOT route
    auth/vault/OBO decisions through this value.

    Resolution (first hit wins), per the audit-identity policy
    (email -> preferred_username -> upn -> sub):
      1. ``data.email`` / top-level ``email`` -- the self-signed token bakes in
         an ``email`` claim (see the /internal/tokens mint) and the validated
         claims are surfaced under ``data``; the session path carries it too.
      2. ``data.preferred_username`` -- present on browser id_tokens; a readable
         login handle when the IdP omits ``email``.
      3. ``data.upn`` -- the Entra User Principal Name (``user@example.com``).
         Entra ACCESS tokens (the OBO ingress token) omit both ``email`` and
         ``preferred_username`` but carry ``upn``, so without this the OBO/Entra
         audit identity fell through to the opaque ``sub``. Checked before
         ``username`` because on the bearer/OBO path ``username`` is itself the
         ``sub`` (the Entra provider resolves ``preferred_username or sub``).
      4. ``username`` -- the resolved username from validation; on the session
         path this is already the human handle, on the self-signed path it is
         the ``sub`` (opaque) -- which is why the readable claims come first.
      5. ``data.sub`` / top-level ``sub`` -- opaque last resort.
      6. ``"anonymous"`` -- nothing identified the caller.

    Every candidate goes through ``_claim_str``, so a non-string claim degrades
    to the next candidate rather than failing the audit record's validation.

    Forward-only: this changes what NEW audit records store. Historical
    ``sub``-only rows are not backfilled (no durable sub->email map exists).
    """
    data = validation_result.get("data") or {}
    for candidate in (
        data.get("email"),
        validation_result.get("email"),
        data.get("preferred_username"),
        data.get("upn"),
        validation_result.get("username"),
        data.get("sub"),
        validation_result.get("sub"),
    ):
        resolved = _claim_str(candidate)
        if resolved:
            return resolved
    return AUDIT_IDENTITY_ANONYMOUS


def _audit_identity_claims(validation_result: dict) -> dict:
    """Durable + IdP identity claims to enrich an AUDIT identity record.

    Companion to ``_audit_identity_display`` (the readable USER string) and
    ``_canonical_egress_user`` (the vault key). Surfaces the correlation and
    identity claims an operator needs to trace an actor -- ``sub`` for
    protocol-level correlation, ``oid``+``tid`` for a durable tenant-scoped id,
    ``upn`` for contact, and ``appid``/``azp`` for the calling app -- WITHOUT
    routing any auth/vault/OBO decision through them (that stays on ``sub`` via
    ``_canonical_egress_user``). This exists because the reported Entra OBO gap
    was not only a display bug: the audit record also lacked the stable
    ``oid``/``tid`` needed to correlate an opaque ``sub`` back to a user.

    ``subject`` resolves the SAME id as ``_canonical_egress_user`` whenever the
    vault key is an IdP id: the gated ``egress_user`` claim -> ``data.sub`` ->
    ``data.subject`` -> top-level ``sub``, except that an Okta bearer's subject
    is ``_okta_user_id`` alone (None when that finds no key, never the login).
    It never falls back to ``username``, because a field named ``subject`` must
    not hold a display name, so a caller the vault keys on its username gets
    ``None`` here. (A gateway-minted token without ``egress_user``, which the
    vault refuses, still records its own ``sub``.) Every hop after the first
    matters and none is cosmetic:

    * ``egress_user`` (only from a gateway-minted token, see
      ``_trusted_egress_user_claim``) is where the real OIDC ``sub`` lives on a
      self-signed USER token, whose own ``sub`` is the LOGIN USERNAME (see
      ``generate_user_token``). Without this hop, every record from the
      bearer-minted-from-browser-login path stored a username in a field
      documented as an opaque OIDC ``sub`` -- duplicating ``username``, and
      failing an exact-match lookup by the real ``sub``.
    * The Okta ``uid`` is the user id on a raw Okta bearer, whose own ``sub`` is
      the user's editable login. Without this hop the audit record of an Okta
      bearer named the login while the vault keyed the same caller on ``uid``.
    * ``data.subject`` is where the cookie session persists the OIDC sub (see
      ``resolve_session``), so without it every browser-originated record stored
      a null durable identity.

    Resolving the same id as the vault key is what lets an operator join an audit
    record to the egress-consent record for the same human.

    ``canonical_id`` is the durable identity: Entra ``oid@tid`` when both are
    present (an immutable object id scoped to its tenant), otherwise the
    ``sub``. The composed pair goes through ``_claim_str`` like every other
    field: two already-capped halves would otherwise compose to twice the cap,
    and the mcp-proxy hop re-caps what it reads back
    (``_audit_identity_from_token``) -- so an uncapped value here would land as
    one string on the ``mcp_server_access`` record and a TRUNCATED one on the
    ``token_mint`` record, breaking the cross-stream join this field exists for.

    ``principal_name`` is the readable handle, resolved ``upn`` ->
    ``preferred_username`` -> ``email`` (``data`` first, then the top-level copy
    the providers surface). ``upn`` wins because it IS the principal name on
    Entra; ``email`` is last because it is a contact address that may be an alias
    rather than the login identity. It is included because Entra **v2.0** access
    tokens carry neither ``upn`` nor ``preferred_username`` -- only ``email`` --
    so without it this field is null for every v2.0 deployment even though a
    readable handle demonstrably exists.

    Deliberately NOT captured: the ``name`` claim (the user's full display
    name). ``principal_name`` already makes the actor contactable, so storing a
    person's name would add a PII category to every audit record for no
    investigative gain -- GDPR Art. 25(2) data protection by default. ``app_id``
    likewise comes ONLY from the token's ``appid``/``azp``, never from the
    resolved ``client_id``, which is the gateway's own id (or the literal
    ``"user-generated"`` sentinel) on paths where the token names no client.

    Every value resolves to ``None`` when the claim is absent, and the matching
    record fields are optional, so records for IdPs/tokens that omit these keys
    are unchanged (forward-only).
    """
    data = validation_result.get("data") or {}
    # Gated to Okta-validated tokens: their subject is the Okta account id only.
    okta_user_id = _okta_user_id(validation_result)
    if okta_user_id is not None:
        sub = _claim_str(okta_user_id)
    else:
        sub = (
            # Gated to gateway-minted tokens; see _trusted_egress_user_claim.
            _claim_str(_trusted_egress_user_claim(validation_result))
            or _claim_str(data.get("sub"))
            or _claim_str(data.get("subject"))
            or _claim_str(validation_result.get("sub"))
        )
    oid = _claim_str(data.get("oid"))
    tid = _claim_str(data.get("tid"))
    return {
        "subject": sub,
        "canonical_id": _claim_str(f"{oid}@{tid}") if oid and tid else sub,
        "principal_name": (
            _claim_str(data.get("upn"))
            or _claim_str(data.get("preferred_username"))
            or _claim_str(data.get("email"))
            or _claim_str(validation_result.get("email"))
        ),
        "object_id": oid,
        "tenant_id": tid,
        "app_id": _claim_str(data.get("appid")) or _claim_str(data.get("azp")),
    }


def _audit_provider(validation_result: dict) -> str | None:
    """The IdP name to record on an audit identity.

    Most provider ``validate_token`` implementations do not return a ``provider``
    key at all -- they return ``method`` (e.g. ``"entra"``) -- so reading
    ``validation_result["provider"]`` alone left ``identity.provider`` null on
    every bearer-authenticated record even though the IdP was known (observed in
    production). Resolution:

      1. top-level ``provider`` -- when a validator does surface it.
      2. ``data.provider`` -- the cookie session persists it at login (see
         ``create_session``), and the PingFederate fallback path sets it.
      3. ``settings.auth_provider`` -- the gateway's configured IdP, which is the
         truth for every token this deployment accepts from an IdP.

    Step 3 is skipped for a ``self_signed`` token. Those are minted by the
    gateway itself (the Connect button, a Cursor/Claude bearer), not issued by
    the configured IdP, so attributing one to ``entra`` would name an IdP that
    never saw the request -- the same misattribution issue #1642 is about. A
    self-signed token still reports its IdP when the session it was minted from
    recorded one, via step 2.

    Returns ``None`` only when nothing identifies the IdP, keeping the field
    optional rather than inventing a value.
    """
    data = validation_result.get("data") or {}
    resolved = _claim_str(validation_result.get("provider")) or _claim_str(data.get("provider"))
    if resolved:
        return resolved
    if validation_result.get("method") == AUTH_METHOD_SELF_SIGNED:
        return None
    return _claim_str(settings.auth_provider)


def _registry_token_provider(
    validation_result: dict,
) -> str:
    """The login provider to stamp on the registry token, for display only.

    ``canonical_auth_method`` turns every IdP into ``oauth2``, so the registry
    cannot tell from ``auth_method`` which provider issued a bearer caller's
    account id. This keeps the name:

      1. A session cookie: the provider the login stored on the session.
      2. A ``self_signed`` token: its ``provider`` claim, which the token mint
         copied from the caller's context.
      3. An IdP bearer: ``method``, which each provider's ``validate_token``
         sets to its own name (``keycloak``, ``entra``, ``okta``, ...).

    Nothing authorizes on the result; the registry records it next to a new
    asset's owner id.

    Args:
        validation_result: The verified result of this ``/validate`` request.

    Returns:
        The provider name, or ``""`` when none is known.
    """
    data = validation_result.get("data") or {}
    method = validation_result.get("method")
    if method in ("session_cookie", AUTH_METHOD_SELF_SIGNED):
        return _claim_str(data.get("provider")) or ""
    return _claim_str(method) or ""


def _audit_identity_token_claim(validation_result: dict, request_id: str) -> dict:
    """Compact audit identity to sign into an internal hop token.

    Bundles the readable display value with the durable claims, dropping empty
    entries so the claim -- and the response header nginx copies -- stays small.
    Read back with ``_audit_identity_from_token`` (identity) and
    ``_audit_request_id_from_token`` (``rid``).

    ``request_id`` is THIS /validate's audit request id -- the one the
    ``mcp_server_access`` record is keyed on. Signing it as ``rid`` is what makes
    the two audit streams joinable: the mcp-proxy hop needs its own unique
    ``request_id`` for the ``(request_id, log_type)`` index, so it records the
    value read back here as the mint record's ``correlation_id`` instead. Capped
    like every other claim.
    """
    claim: dict = {"display": _audit_identity_display(validation_result)}
    claim.update(
        {key: value for key, value in _audit_identity_claims(validation_result).items() if value}
    )
    rid = _claim_str(request_id)
    if rid:
        claim["rid"] = rid
    return claim


def _audit_identity_from_token(claims: dict) -> tuple[str, dict]:
    """Split a VERIFIED ``audit_identity`` hop claim into (display, claim fields).

    Returns ``("", {})`` when the claim is absent or malformed; the caller then
    falls back to the verified ``sub`` principal -- never to identity read from
    the raw ingress header, which on a cookie-authenticated request was never
    signature-checked. Absent is expected mid-rolling-deploy, where an in-flight
    token can predate the claim; degrading to an opaque-but-true identity is the
    safe direction.

    Only the canonical keys are accepted and each is re-normalized: this token is
    gateway-minted, but the audit record's fields are still typed, so a malformed
    value must degrade that field rather than drop the whole record.
    """
    raw = (claims or {}).get("audit_identity")
    if not isinstance(raw, dict):
        return "", {}
    # Enumerate the key set from the builder itself (an empty result is the
    # all-None shape), so the two cannot drift apart.
    canonical_keys = _audit_identity_claims({})
    return (
        _claim_str(raw.get("display")) or "",
        {key: _claim_str(raw.get(key)) for key in canonical_keys},
    )


def _audit_request_id_from_token(claims: dict) -> str | None:
    """The /validate ``request_id`` signed as ``rid`` into the hop claim.

    ``None`` when the hop token predates the claim (rolling deploy) or carries a
    malformed value: the mint record then keeps its pre-join ``correlation_id``
    (``None``) rather than failing, and only loses the join.

    Deliberately NOT folded into ``_audit_identity_from_token``: that function's
    second element is splatted into the audit record as identity FIELDS, and
    ``rid`` is a correlation id, not an identity claim.
    """
    raw = (claims or {}).get("audit_identity")
    if not isinstance(raw, dict):
        return None
    return _claim_str(raw.get("rid"))


# The request target's path ends at the first raw "?" (query) or "#" (fragment).
_REQUEST_TARGET_PATH_END = re.compile(r"[?#]")


def _raw_request_path(
    original_url: str | None,
) -> str:
    """Return the path of ``X-Original-URL`` as the client sent it, not yet decoded.

    nginx builds the header as ``$scheme://$host$request_uri``. ``$host`` comes
    from the client's Host header, and nginx accepts ``?``, ``#``, ``@`` and
    ``\\`` there (verified against nginx 1.26.3), so a URL parser can mistake
    part of the request target for a query or fragment: ``urlsplit`` reads
    ``http://gw?x/agent/a/`` as path ``""``. nginx refuses a Host containing
    ``/``, so the request target starts at the first ``/`` after ``://``. The
    path then ends at the first raw ``?`` or ``#``, as nginx's own does. ``;``
    is an ordinary character.

    Args:
        original_url: The ``X-Original-URL`` (or ``X-Virtual-Original-URL``)
            header value from nginx.

    Returns:
        The raw path, or ``""`` when the value is missing or not of that form.
    """
    if not original_url:
        return ""
    _, separator, rest = original_url.partition("://")
    target_start = rest.find("/")
    if not separator or target_start < 0:
        return ""
    target = rest[target_start:]
    return _REQUEST_TARGET_PATH_END.split(target, maxsplit=1)[0]


def _canonical_request_path(
    original_url: str | None,
) -> str:
    """Return the path nginx routed this request on, derived from ``X-Original-URL``.

    nginx picks a location using the normalized ``$uri``, and forwards the raw
    ``$request_uri`` to ``/validate`` in ``X-Original-URL``. Code that classifies
    a request by its path reads this function's result so it agrees with nginx.
    For example, nginx routes ``/api/..%2fagent/x/`` to the ``/agent/x/``
    location, and this function returns ``/agent/x/`` for it.

    This matches nginx (verified against nginx 1.26.3):

    - The path is the request target after ``$host`` (see ``_raw_request_path``),
      ending at the first raw ``?`` or ``#``. ``;`` is an ordinary character.
    - Percent escapes are decoded exactly once, so ``%2f`` is a separator and
      ``%2e%2e`` is a dot segment, while ``%252e`` stays the literal ``%2e``.
    - Runs of slashes are merged and ``.``/``..`` segments are resolved.
    - A trailing slash is kept, including the one a trailing dot segment leaves
      behind (``/api/x/..`` is ``/api/``).

    A path that climbs above the root is clamped to ``/`` here. nginx refuses
    such a request with 400 before any location runs, so it never reaches
    ``/validate``.

    Args:
        original_url: The ``X-Original-URL`` header value from nginx.

    Returns:
        The canonical absolute path, or ``"/"`` when the URL is missing or empty.
    """
    raw_path = _raw_request_path(original_url)
    path = normalize_request_path(raw_path)
    decoded = unquote(raw_path)
    if not path.endswith("/") and decoded.endswith(("/", "/.", "/..")):
        path += "/"
    return path


def _registered_proxy_url_matches(
    original_url: str,
    registered_path: str,
    route_mode: str,
) -> bool:
    """Match the scope-bearing URL to the nginx-selected registration.

    Mirrors the routing decision nginx already made instead of re-deriving a
    narrower one. A generated direct location is the prefix
    ``location <root>/<registered>/`` (see ``NginxConfigService._create_location_block``),
    so every URL it serves -- ``/mcp``, ``/mcp/``, ``/sse``, ``/messages/?session_id=..``
    -- starts with ``<root>/<registered>/``. Anything else did not come through
    that location and fails closed. A virtual backend auth subrequest forces its
    URL to exactly ``<root>/<registered>/mcp``.

    The URL is compared in the form nginx routed on (see
    ``_canonical_request_path``). Otherwise ``//jira/mcp``, which nginx routes to
    ``/jira/``, would be refused here.

    Like nginx, this decodes only once, so a double-encoded dot segment
    (``/jira/%252e%252e/other/mcp``) still matches ``/jira/``. That is an
    authorization match only. The hop that sends the request enforces the
    path: ``/mcp-proxy`` requires the exact registered path plus one transport
    segment, and the generic hop refuses the sub-path with
    ``decoded_subpath_reject_reason``.
    """
    if not registered_path.startswith("/") or not registered_path.strip("/"):
        return False
    path = _canonical_request_path(original_url)
    base_path = f"{REGISTRY_ROOT_PATH.rstrip('/')}/{registered_path.strip('/')}"
    if route_mode == "virtual":
        return path == f"{base_path}/mcp"
    # A root-endpoint server (append_mcp_path=False) is served at its bare path by
    # an exact-match location, so the authorized URL carries no trailing slash.
    # Accepting the exact path cannot reopen the #1501 prefix hijack: a sibling
    # like /jira-other is neither equal to /jira nor prefixed by /jira/.
    return path == base_path or path.startswith(f"{base_path}/")


# Each marker header below vouches for one fixed set of registration headers: a
# template that sends the marker also sets or clears every header in its set, so
# /validate never sees a client's own copy. Older templates send a marker without
# knowing about headers added to its set later, and pass the client's copy of
# such a header through. So a registration header added later needs its OWN new
# marker header name, sent only by templates that set or clear it. Never add a
# header to an existing set.
#
# Header carrying the marker secret that the shared /validate blocks and the
# generated /_vs_auth_* locations force-set since 1.33.0. Templates older than
# that force-set X-Validate-Source-Secret but neither set nor clear the
# registration headers below, so behind such an nginx a client's copies reach
# /validate.
NGINX_BINDING_SECRET_HEADER = "X-Validate-Binding-Secret"  # nosec B105 - header name, not a secret  # pragma: allowlist secret
_NGINX_REGISTRATION_HEADERS: dict[str, str] = {
    "registered_path": "X-Registered-Server-Path",
    "route_mode": "X-Registered-Route-Mode",
    "resolved_version": "X-Resolved-Version",
    "virtual_original_url": "X-Virtual-Original-URL",
}

# Header carrying the marker secret that only templates which also set or clear
# X-Registered-Agent-Path force-set (the shared /validate blocks). Templates from
# 1.33.0 to 1.41.x send NGINX_BINDING_SECRET_HEADER but pass a client-supplied
# X-Registered-Agent-Path through, so the agent header needs this marker.
NGINX_AGENT_BINDING_SECRET_HEADER = "X-Validate-Agent-Binding-Secret"  # nosec B105 - header name, not a secret  # pragma: allowlist secret
_NGINX_AGENT_REGISTRATION_HEADERS: dict[str, str] = {
    # Set only by a generated A2A agent location (card and JSON-RPC): the
    # registered path of the agent whose location nginx selected.
    "agent_path": "X-Registered-Agent-Path",
}


def _nginx_registration(request: "Request") -> dict[str, str]:
    """The registration headers a CURRENT nginx template asserted on /validate.

    The MCP registration headers are honored only when
    ``NGINX_BINDING_SECRET_HEADER`` carries the marker secret, and the agent
    header only when ``NGINX_AGENT_BINDING_SECRET_HEADER`` does. Otherwise each
    value is ``""`` (an older nginx, a direct :8888 caller, or no marker
    configured), which is the behavior before that header existed. Reading these
    headers anywhere else would trust a client's own copy during an
    auth-server-first rollout or a registry rollback.
    """
    marker = settings.auth_server_nginx_marker_secret
    mcp_trusted = bool(marker) and secrets.compare_digest(
        request.headers.get(NGINX_BINDING_SECRET_HEADER, ""), marker
    )
    agent_trusted = bool(marker) and secrets.compare_digest(
        request.headers.get(NGINX_AGENT_BINDING_SECRET_HEADER, ""), marker
    )
    registration = {
        key: (request.headers.get(header, "") if mcp_trusted else "")
        for key, header in _NGINX_REGISTRATION_HEADERS.items()
    }
    for key, header in _NGINX_AGENT_REGISTRATION_HEADERS.items():
        registration[key] = request.headers.get(header, "") if agent_trusted else ""
    return registration


# A marker mismatch (for example during a rotation where only one service has the
# new value) refuses every mint, so the warning would otherwise fire on every
# request. Log each token kind at most once per interval, with a suppressed count.
_MARKER_MISMATCH_LOG_INTERVAL_SECONDS: float = 60.0
_marker_mismatch_log_state: dict[str, tuple[float, int]] = {}


def _warn_marker_mismatch(
    routing_header: str,
    token_kind: str,
) -> None:
    """Log a refused mint for a missing or mismatched nginx marker, rate-limited.

    Args:
        routing_header: The header that asked for the token (e.g. X-Registry-Api-Auth).
        token_kind: The token that was refused (e.g. "registry-ui").
    """
    now = time.monotonic()
    last, suppressed = _marker_mismatch_log_state.get(token_kind, (0.0, 0))
    if last and now - last < _MARKER_MISMATCH_LOG_INTERVAL_SECONDS:
        _marker_mismatch_log_state[token_kind] = (last, suppressed + 1)
        return
    _marker_mismatch_log_state[token_kind] = (now, 0)
    logger.warning(
        "/validate: %s present but nginx marker missing/mismatched; refusing to mint "
        "%s token (possible direct-:8888 bypass, or AUTH_SERVER_NGINX_MARKER_SECRET "
        "differs between registry and auth_server). %d similar refusals suppressed "
        "since the previous warning (%.0f s ago).",
        routing_header,
        token_kind,
        suppressed,
        now - last if last else 0.0,
    )


# The /validate 500 for an oversized internal token. validate_request's generic
# HTTPException handler re-raises it unchanged, so the refusal is logged once.
_TOKEN_TOO_LARGE_DETAIL: str = "Authorization token too large"


def _token_too_large(
    exc: InternalTokenTooLargeError,
    subject: str,
    client_id: str = "",
) -> HTTPException:
    """Log an oversized internal token and build the 500 /validate returns for it.

    A 500 (not a missing token, which the registry reports as 401) tells the
    operator this is a server-side size limit, not a bad credential. The message
    carries only sizes, counts, the hashed subject and the client id.

    Args:
        exc: The error ``_mint_internal_token`` raised.
        subject: The caller the token was for; logged hashed.
        client_id: The caller's OAuth client id or API-key id, when known.

    Returns:
        The HTTPException for the caller to raise.
    """
    logger.error(
        f"/validate: refusing an oversized internal token for user={hash_username(subject)} "
        f"client_id={client_id or '-'}: {exc}"
    )
    return HTTPException(
        status_code=500,
        detail=_TOKEN_TOO_LARGE_DETAIL,
        headers={"Connection": "close"},
    )


def _attach_mcp_proxy_token(
    request: "Request",
    response: "JSONResponse",
    subject: str,
    scopes: list[str],
    server_name: str,
    auth_method: str = "",
    egress_user: str = "",
    audit_identity: dict | None = None,
    obo_subject_sha256: str = "",
) -> None:
    """Mint and attach the X-Internal-Token for the /mcp-proxy hop.

    Only mints when nginx forwarded a resolved upstream (``X-Resolved-Upstream``)
    into this /validate subrequest -- i.e. this validation backs an MCP-proxy
    request, not a UI/API location. The token binds the resolved upstream so
    mcp_proxy can ignore the forgeable inbound headers. If minting fails (e.g.
    empty subject), no token is attached: mcp_proxy then rejects (fail-closed)
    rather than trusting unsigned headers.

    ``auth_method`` is the canonical egress principal method; pass
    ``canonical_auth_method(validation_result)`` at the call sites, NOT the raw
    ``validation_result["method"]``.

    ``audit_identity`` is the audit identity resolved from the VERIFIED claims
    (``_audit_identity_token_claim``); signing it here is what lets the
    mcp-proxy hop attribute its OBO token-mint record without trusting the raw
    ingress header. Omitted by the static-credential callers (federation-static /
    network-trusted), which authenticate a machine credential with no IdP claims.

    ``obo_subject_sha256`` is the digest of the bearer JWT this request's
    /validate verified with an OBO-capable IdP (``_OBO_SUBJECT_VERIFIED_METHODS``);
    empty otherwise. The mcp-proxy hop uses the OBO token cache only when its
    subject token matches it (see ``_obo_cache_subject_verified``).

    The token is minted ONLY if nginx force-set the matching
    ``X-Validate-Source-Secret`` on this subrequest, and never when no marker is
    configured (Settings refuses to start without one, so that branch only
    guards against a misconfigured test or embedding). This is the same gate the
    generic-proxy and registry-UI tokens use.
    """
    resolved_upstream = request.headers.get("X-Resolved-Upstream", "")
    if not resolved_upstream:
        return

    marker = settings.auth_server_nginx_marker_secret
    if not marker or not secrets.compare_digest(
        request.headers.get("X-Validate-Source-Secret", ""), marker
    ):
        _warn_marker_mismatch("X-Resolved-Upstream", "mcp-proxy")
        return
    registration = _nginx_registration(request)
    registered_path = registration["registered_path"]
    route_mode = registration["route_mode"]
    if route_mode not in ("", "direct", "virtual") or bool(route_mode) != bool(registered_path):
        return
    virtual_backend = route_mode == "virtual"
    if registered_path:
        # Generated nginx auth locations force-set these two headers, and the
        # shared /validate location clears client-supplied copies; both are
        # honored only behind a current template (see _nginx_registration).
        if not _registered_proxy_url_matches(
            request.headers.get("X-Original-URL", ""), registered_path, route_mode
        ) or server_name != registered_path.strip("/"):
            logger.warning("/validate: registered path differs from authorized scope")
            return
    if not server_name:
        return
    version_id = registration["resolved_version"]
    if version_id == INVALID_VERSION_SENTINEL:
        # A permanent misconfiguration, not an outage: name it for operators.
        logger.warning(
            "/validate: virtual mapping pins a version %s does not have; no mcp-proxy "
            "token minted (fix the tool mapping's backend_version)",
            server_name,
        )
        return
    try:
        response.headers["X-Internal-Token"] = mint_mcp_proxy_token(
            subject=subject,
            scopes=scopes,
            server_name=server_name,
            upstream_url=resolved_upstream,
            auth_method=auth_method,
            egress_user=egress_user,
            audit_identity=audit_identity,
            obo_subject_sha256=obo_subject_sha256,
            version_id=version_id,
            virtual_backend=virtual_backend,
            connector_url=(
                mcp_apps_trusted_connector_url(
                    request.headers, settings.auth_server_nginx_marker_secret
                )
                if route_mode == "direct"
                else ""
            ),
            # The /validate span's identity, so /mcp-proxy can link its span to it.
            trace_context=current_trace_claim(),
        )
    except ValueError as exc:
        logger.error(f"/validate: could not mint mcp-proxy token: {exc}")
    except InternalTokenTooLargeError as exc:
        raise _token_too_large(exc, subject) from exc


def _attach_generic_proxy_token(
    request: "Request",
    response: "JSONResponse",
    subject: str,
    scopes: list[str],
    entity_type: str,
    registered_path: str,
    http_method: str,
    streaming: bool = False,
    has_upstream_auth: bool = False,
) -> None:
    """Mint and attach the X-Internal-Token-Generic for the generic-proxy hop.

    Only mints when nginx forwarded a resolved generic upstream
    (``X-Resolved-Generic-Upstream``) into this /validate subrequest -- i.e. the
    request is for a proxied non-MCP entity, not an MCP-proxy or /api/ location.

    Keyed on ``X-Resolved-Generic-Upstream`` (a SEPARATE marker from the MCP
    hop's ``X-Resolved-Upstream``) so the two mints are mutually exclusive by
    disjoint trigger: a generic block never sets ``$backend_url``, so
    ``X-Resolved-Upstream`` is empty on generic requests and
    ``_attach_mcp_proxy_token`` short-circuits -- exactly one token per request,
    no stray MCP-audience token. Carries its own response header
    (``X-Internal-Token-Generic``) distinct from ``X-Internal-Token`` /
    ``X-Internal-Token-Registry`` so the three never collide.

    The token binds BOTH the entity_type and the FULL registered path (two
    claims) so it cannot be replayed cross-type or against a sibling entity. The
    upstream is pinned from the server-set marker (never a forgeable inbound
    header). If minting fails (e.g. empty subject), no token is attached: the
    generic hop then rejects (fail-closed).

    ``streaming`` (from the server-set ``X-Generic-Streaming`` marker) is bound
    into the token so the hop switches to a chunk-forwarding StreamingResponse
    only when the SIGNED claim says so -- a client cannot force streaming by
    spoofing a header. Separate concurrency, duration, and byte caps bound it.

    ``has_upstream_auth`` (from the server-set ``X-Generic-Has-Upstream-Auth``
    marker) is likewise bound in so the hop fetches + injects the entity's
    decrypted upstream headers only on the signed claim.

    SECURITY: the caller MUST ensure this is wired ONLY into the main 200-path,
    never the static-credential short-circuits (federation-static / network-
    trusted), which compute no cookie/Bearer discriminator and thus cannot run
    the CSRF gate. See validate_request.

    The token is minted ONLY when nginx force-set the matching
    ``X-Validate-Source-Secret`` on the subrequest. The marker secret is required
    at startup, so a direct auth-server caller cannot forge the resolved-upstream
    header and obtain a token that could trigger credential vending.
    """
    resolved_upstream = request.headers.get("X-Resolved-Generic-Upstream", "")
    if not resolved_upstream:
        return

    marker = settings.auth_server_nginx_marker_secret
    if not marker or not secrets.compare_digest(
        request.headers.get("X-Validate-Source-Secret", ""), marker
    ):
        _warn_marker_mismatch("X-Resolved-Generic-Upstream", "generic-proxy")
        return
    try:
        response.headers["X-Internal-Token-Generic"] = mint_generic_proxy_token(
            subject=subject,
            scopes=scopes,
            entity_type=entity_type,
            registered_path=registered_path,
            upstream_url=resolved_upstream,
            http_method=http_method,
            streaming=streaming,
            has_upstream_auth=has_upstream_auth,
        )
    except ValueError as exc:
        logger.error(f"/validate: could not mint generic-proxy token: {exc}")
    except InternalTokenTooLargeError as exc:
        raise _token_too_large(exc, subject) from exc


def _attach_registry_ui_token(
    request: "Request",
    response: "JSONResponse",
    subject: str,
    session_id: str,
    groups: list[str],
    auth_method: str,
    client_id: str,
    egress_user: str = "",
    provider: str = "",
) -> None:
    """Mint and attach the X-Internal-Token-Registry for the registry /api/ hop.

    Only mints when nginx forwarded the registry-API marker (``X-Registry-Api-Auth``)
    into this /validate subrequest -- i.e. this validation backs a registry /api/
    request, not an MCP-proxy or other location. Carries its own header
    (X-Internal-Token-Registry) distinct from the /mcp-proxy hop's X-Internal-Token,
    so the two never collide on a shared /validate response. The token is a thin
    identity assertion (sub/session_id/groups/auth_method/client_id); the registry
    resolves entitlements server-side. If minting fails (e.g. empty subject), no
    token is attached: the registry then rejects (fail-closed) rather than trusting
    unsigned headers.

    ``X-Registry-Api-Auth`` alone is a plain header, so the token is minted ONLY
    when nginx also force-set the matching ``X-Validate-Source-Secret``, the same
    gate the generic-proxy token uses. A direct auth-server caller gets no token.

    A session-backed caller's token carries no groups: the registry resolves
    them from the session store whenever ``session_id`` is set and never reads
    the claim, so encoding them would only grow the auth_request response.

    ``provider`` is the display-only login provider (``_registry_token_provider``);
    the registry stores it beside a new asset's owner id and never authorizes on it.
    """
    if not request.headers.get("X-Registry-Api-Auth"):
        return
    marker = settings.auth_server_nginx_marker_secret
    if not marker or not secrets.compare_digest(
        request.headers.get("X-Validate-Source-Secret", ""), marker
    ):
        _warn_marker_mismatch("X-Registry-Api-Auth", "registry-ui")
        return
    try:
        response.headers["X-Internal-Token-Registry"] = mint_registry_ui_token(
            subject=subject,
            session_id=session_id,
            groups=[] if session_id else groups,
            auth_method=auth_method,
            client_id=client_id,
            egress_user=egress_user,
            provider=provider,
        )
    except ValueError as exc:
        logger.error(f"/validate: could not mint registry-ui token: {exc}")
    except InternalTokenTooLargeError as exc:
        raise _token_too_large(exc, subject, client_id) from exc


def _enforce_validate_header_budget(
    response: "Response",
    subject: str,
) -> "Response":
    """Return ``response``, or a 500 if its headers would overflow nginx's buffer.

    Fails closed with a log line naming the large headers (names and sizes only,
    never values) and the hashed caller, so an oversized authorization response is
    diagnosable in the auth server log instead of only as an nginx error.

    Args:
        response: The /validate response about to be returned.
        subject: The validated caller; logged hashed.

    Returns:
        The same response when it fits, otherwise a 500 JSON response.
    """
    header_bytes = sum(len(name) + len(value) + 4 for name, value in response.headers.items())
    if header_bytes <= VALIDATE_RESPONSE_HEADER_BUDGET:
        return response
    large = {name: len(value) for name, value in response.headers.items() if len(value) > 1024}
    logger.error(
        "/validate: response headers for user=%s are %d bytes, over the %d-byte budget "
        "for nginx's /validate buffer; refusing. Large headers (bytes): %s",
        hash_username(subject),
        header_bytes,
        VALIDATE_RESPONSE_HEADER_BUDGET,
        large,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Authorization response too large"},
        headers={"Connection": "close"},
    )


# HTTP verbs that do not change server state. Used by the generic-hop CSRF gate
# (a state-changing verb under ambient cookie auth is refused) and by the
# verb->method mapping. OPTIONS is safe (preflight/discovery).
_SAFE_HTTP_VERBS: frozenset = frozenset({"GET", "HEAD", "OPTIONS"})

# Distinct wildcard token that grants HTTP verbs on a proxied entity. The legacy
# MCP wildcard ("*"/"all") deliberately does NOT satisfy an HTTP-verb request:
# an existing scope authored as methods:["*"] (meaning "all MCP methods") must
# NOT silently start authorizing DELETE/PUT/PATCH the instant an entity it covers
# is flipped is_proxied=true. HTTP verbs require explicit enumeration
# (["GET","HEAD"]) or this distinct token. See _method_is_http_verb / the
# verb-authz check in validate_server_tool_access.
_HTTP_VERB_WILDCARD: str = "http:*"


def _is_cookie_auth_method(auth_method: str) -> bool:
    """True if the validated auth method is browser/session-cookie based.

    Cookie/session auth is ambient (the browser attaches it automatically on
    cross-site requests), which is exactly the CSRF risk. Bearer-token callers
    are programmatic and set the header explicitly, so they are exempt.
    """
    return (auth_method or "").lower() in ("session_cookie", "cookie", "session")


# Response header that carries the JSON-RPC error body for a refused MCP request.
# nginx captures it with auth_request_set and @forbidden_error returns it as the
# 403 body (issue #2006). Only /validate sets it, so a client cannot supply it.
_MCP_ERROR_BODY_HEADER: str = "X-Mcp-Error-Body"

# Configured URLs whose origins count as the gateway's own (issue #1996). Each is
# a deployment setting, never the request's Host or X-Forwarded-* headers.
_GATEWAY_ORIGIN_URL_ENV_VARS: tuple[str, ...] = ("AUTH_SERVER_EXTERNAL_URL", "REGISTRY_URL")


def _gateway_trusted_origins() -> frozenset[str]:
    """Return the gateway's own origins, from configuration only.

    A cookie-authenticated MCP request must come from one of these. They come
    from AUTH_SERVER_EXTERNAL_URL, REGISTRY_URL and settings.registry_url, so a
    client-controlled Host or forwarded header cannot add one.
    """
    urls = [os.environ.get(name, "") for name in _GATEWAY_ORIGIN_URL_ENV_VARS]
    urls.append(getattr(settings, "registry_url", "") or "")
    origins = set()
    for url in urls:
        origin = origin_of_url(url)
        if origin:
            origins.add(origin)
    return frozenset(origins)


def _mcp_denied_headers(
    payload: object,
    reason: str,
    method: str,
    tool_name: str | None,
    server_name: str,
) -> dict[str, str]:
    """Headers for a 403 that tell nginx which JSON-RPC error body to return.

    Returns an empty dict when the payload is not a JSON-RPC request with an
    id, so nginx falls back to its plain 403 body.
    """
    server_path = "/" + (server_name or "").strip("/") + "/"
    error = access_denied_error(payload, reason, method, tool_name, server_path)
    if error is None:
        return {}
    # json.dumps escapes CR, LF and non-ASCII, so the value is header-safe.
    return {_MCP_ERROR_BODY_HEADER: json.dumps(error, separators=(",", ":"))}


def _refuse_cross_origin_cookie_request(
    request: Request,
    auth_method: str,
    original_url: str,
    original_method: str,
    request_payload: object,
    server_name: str | None,
) -> None:
    """Refuse a cookie-authenticated MCP request from another site (issue #1996).

    A browser attaches the session cookie to a request any site makes, so on
    MCP, agent and proxy routes a cookie-authenticated request must carry an
    Origin header naming the gateway's own origin (see origin_refusal for the
    rules). Bearer-token requests are not checked. Registry API routes keep
    their own CSRF token check.

    Raises:
        HTTPException: 403 when the request is refused.
    """
    if not _is_cookie_auth_method(auth_method):
        return
    if _is_registry_api_request(original_url):
        return
    origin_header = request.headers.get("Origin")
    refusal = origin_refusal(origin_header, original_method, _gateway_trusted_origins())
    if refusal is None:
        return
    method = ""
    tool_name = None
    if isinstance(request_payload, dict):
        method = str(request_payload.get("method") or "")
        params = request_payload.get("params")
        if method == "tools/call" and isinstance(params, dict):
            tool_name = params.get("name")
    logger.warning(
        "Refusing cookie-authenticated %s %s to %s: %s (Origin=%r)",
        original_method,
        method or "-",
        server_name or "-",
        refusal,
        (origin_header or "")[:200],
    )
    headers = {"Connection": "close"}
    headers.update(
        _mcp_denied_headers(
            request_payload, DENIED_ORIGIN, method or original_method, tool_name, server_name or ""
        )
    )
    raise HTTPException(
        status_code=403,
        detail="Cookie-authenticated request refused: Origin is not the gateway's own origin",
        headers=headers,
    )


def _expire_other_session_cookie_variant(
    response: Response,
    cookie: SessionCookieAttributes,
) -> None:
    """Expire the host-only session cookie when the login callback set one with a Domain.

    A browser keeps a host-only cookie and one with a Domain as two cookies, so
    after ``SESSION_COOKIE_DOMAIN`` changes from empty to a domain it would send
    both, and both services refuse a duplicated session cookie. The login takes
    its Domain from ``SESSION_COOKIE_DOMAIN``, so a host-only login has no
    configured domain whose cookie it could expire. A domain the deployment no
    longer names, or one another host under the parent domain set, is unknown
    here and stays.

    Args:
        response: The login callback response.
        cookie: The session cookie attributes the login set the cookie with.
    """
    for expiry in cookie.expiries_of_other_variants():
        response.delete_cookie(**expiry)


def _generic_write_csrf_refused(
    is_generic_request: bool,
    http_verb: str,
    auth_method: str,
    require_bearer: bool,
) -> bool:
    """Decide whether a generic-hop request must be refused as a CSRF risk.

    Returns True (refuse with 403, before any token mint) when ALL hold:
      - the request is for the generic hop (is_generic_request);
      - the CSRF control is enabled (require_bearer, from
        GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES, default true);
      - the HTTP verb is state-changing (not GET/HEAD/OPTIONS); AND
      - the caller authenticated with an ambient session cookie (not a Bearer
        token a programmatic client sets explicitly).

    A browser carrying only a session cookie therefore cannot make a
    cross-site DELETE/PUT/PATCH to a proxied resource; Bearer callers are exempt.
    """
    if not (is_generic_request and require_bearer):
        return False
    if (http_verb or "").upper() in _SAFE_HTTP_VERBS:
        return False
    return _is_cookie_auth_method(auth_method)


def _read_mcp_proxy_max_body_bytes() -> int:
    default_bytes = 2 * 1024 * 1024
    minimum_bytes = 1024
    try:
        value = getattr(settings, "mcp_proxy_max_body_bytes", None)
        if value is not None:
            candidate = int(value)
            return max(candidate, minimum_bytes)
    except (TypeError, ValueError) as e:
        logger.debug(f"settings.mcp_proxy_max_body_bytes parse failed, falling back to env: {e}")
    raw = os.getenv("MCP_PROXY_MAX_BODY_BYTES")
    if not raw:
        return default_bytes
    try:
        candidate = int(raw)
    except ValueError:
        logger.warning(f"Invalid MCP_PROXY_MAX_BODY_BYTES={raw!r}; using default {default_bytes}")
        return default_bytes
    return max(candidate, minimum_bytes)


def _read_propagate_trace_context() -> bool:
    """Whether a proxy hop sends the gateway's trace context to the backend.

    Applies to both hops that forward a user's request: /mcp-proxy and the
    generic proxy. Off by default: a trace id tells a third-party backend that the
    call exists in the operator's tracing system. Turn it on for backends that
    export spans into the same tracing backend. Calls the registry makes by itself
    never send trace context (see ``registry.utils.outbound_trace_context``).
    """
    return bool(getattr(settings, "propagate_trace_context_to_backends", False))


def _generic_backend_trace_context() -> AbstractContextManager[None]:
    """The trace-context decision for the generic proxy's upstream call.

    The guarded transport sends no trace context by default. When the operator set
    ``PROPAGATE_TRACE_CONTEXT_TO_BACKENDS``, this marks the call allowed, so the httpx
    instrumentation adds the gateway's ``traceparent``. The caller's own trace
    headers never cross the generic hop (they are not in the forwarded allowlist).
    """
    if _read_propagate_trace_context():
        return outbound_trace_context_allowed()
    return nullcontext()


def _with_gateway_traceparent(
    headers: dict[str, str],
    traceparent: str | None,
) -> dict[str, str]:
    """Replace the client's trace context with the gateway's own on the upstream request.

    The upstream's spans then hang under the gateway's call span, not under the
    client's. The client's ``tracestate`` described the client's trace, so it is
    dropped with its ``traceparent``. ``baggage`` is left as the client sent it.
    Nothing changes when the request is not being traced (``traceparent`` is None).

    Args:
        headers: The headers about to be sent upstream.
        traceparent: The gateway call span's ``traceparent`` value, or None.

    Returns:
        A new header dict.
    """
    if traceparent is None:
        return headers
    kept = {k: v for k, v in headers.items() if k.lower() not in ("traceparent", "tracestate")}
    kept["traceparent"] = traceparent
    return kept


def _read_mcp_proxy_timeout() -> float:
    """Read the upstream MCP proxy timeout in seconds.

    Resolution order:
    1. ``settings.mcp_proxy_timeout`` (registry Settings field / MCP_PROXY_TIMEOUT)
    2. ``MCP_PROXY_TIMEOUT`` environment variable (fallback when settings unset)
    3. Default: 30.0 seconds

    The minimum is 1 second to prevent accidental zero/negative values.
    """
    default_timeout = 30.0
    minimum_timeout = 1.0
    try:
        value = getattr(settings, "mcp_proxy_timeout", None)
        if value is not None:
            candidate = float(value)
            return max(candidate, minimum_timeout)
    except (TypeError, ValueError) as e:
        logger.debug(f"settings.mcp_proxy_timeout parse failed, falling back to env: {e}")
    raw = os.getenv("MCP_PROXY_TIMEOUT")
    if not raw:
        return default_timeout
    try:
        candidate = float(raw)
    except ValueError:
        logger.warning(f"Invalid MCP_PROXY_TIMEOUT={raw!r}; using default {default_timeout}")
        return default_timeout
    return max(candidate, minimum_timeout)


# Global scopes configuration (will be loaded during FastAPI startup)
SCOPES_CONFIG: dict[str, Any] = {}


def _log_scopes_loaded(scopes_config: dict) -> None:
    """Log the loaded scopes config, loudly when the collection is empty.

    An empty scopes collection means every authenticated user falls back to
    read-only access regardless of group membership. Scopes are not auto-seeded,
    so an empty config is almost always a skipped post-deployment step. Emit a
    WARNING with actionable remediation in that case (issue #1248); otherwise
    keep the existing INFO line unchanged.
    """
    group_mappings = scopes_config.get("group_mappings", {})
    if not group_mappings:
        logger.warning(
            "Loaded scopes configuration on startup with 0 group mappings. "
            "The scopes collection is EMPTY — all users will be read-only. "
            "Seed scopes via the post-deployment init (run-documentdb-init.sh) "
            "or load-scopes.py."
        )
    else:
        logger.info(
            f"Loaded scopes configuration on startup with {len(group_mappings)} group mappings"
        )


# Static token auth: use static API key instead of IdP JWT for Registry API
_registry_static_token_requested: bool = (
    os.environ.get("REGISTRY_STATIC_TOKEN_AUTH_ENABLED", "false").lower() == "true"
)

# Static API key for Registry API (must match Bearer token value when enabled).
#
# When set, this token is promoted to a legacy admin entry with unrestricted
# scopes (see _build_static_token_map), so it grants the highest privilege in
# the system. It must therefore clear the same strength bar as the application
# signing secret: presence is optional (an unset token simply means no legacy
# entry is created), but a value that IS present must be strong. Validating
# through the canonical signing-secret helper fails closed at startup on an
# empty/whitespace-only, too-short, or known-weak/placeholder value rather than
# silently accepting a weak admin credential.
REGISTRY_API_TOKEN: str = validate_signing_secret(
    os.environ.get("REGISTRY_API_TOKEN"),
    "REGISTRY_API_TOKEN",
    required=False,
)

# Issue #779: multiple static API keys with per-key groups.
_REGISTRY_API_KEYS_RAW: str = os.environ.get("REGISTRY_API_KEYS", "").strip()

# Issue #1127: user-to-group fallback via DocumentDB.
# When a user JWT validated by one of these providers carries an empty
# groups claim, look the user up in the idp_user_groups collection and use
# the groups stored there. CSV, case-insensitive; default covers
# PingFederate which does not always emit a groups claim.
_IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS_RAW: str = os.environ.get(
    "IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS", "pingfederate"
)
IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS: list[str] = [
    p.strip().lower()
    for p in _IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS_RAW.split(",")
    if p.strip()
]

# Validate configuration: static token auth requires at least one token source
if _registry_static_token_requested and not REGISTRY_API_TOKEN and not _REGISTRY_API_KEYS_RAW:
    logging.error(
        "REGISTRY_STATIC_TOKEN_AUTH_ENABLED=true but neither REGISTRY_API_TOKEN "
        "nor REGISTRY_API_KEYS is set. Static token auth is DISABLED. "
        "Set at least one of these or disable the feature. "
        "Falling back to standard IdP JWT validation."
    )
    REGISTRY_STATIC_TOKEN_AUTH_ENABLED: bool = False
else:
    REGISTRY_STATIC_TOKEN_AUTH_ENABLED = _registry_static_token_requested


# ---------------------------------------------------------------------------
# Multi-key static token config model and parser (Issue #779)
# ---------------------------------------------------------------------------

_KEY_NAME_PATTERN: re.Pattern = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_RESERVED_KEY_NAMES: frozenset = frozenset(
    {
        "legacy",
        "network-user",
        "network-trusted",
    }
)

_STATIC_TOKEN_MAP: dict[str, dict] = {}


class _RegistryApiKeyEntry(BaseModel):
    """Config entry parsed from REGISTRY_API_KEYS."""

    name: str = Field(
        ...,
        description="Key name (log-safe identifier)",
    )
    key: str = Field(
        ...,
        min_length=32,
        description=(
            "The Bearer token value. Minimum 32 chars matches the default "
            "output of python3 -c 'import secrets; print(secrets.token_urlsafe(32))'."
        ),
    )
    groups: list[str] = Field(
        ...,
        min_length=1,
        description="Groups this key is mapped to",
    )

    @field_validator("name")
    @classmethod
    def _validate_name(
        cls,
        v: str,
    ) -> str:
        if not _KEY_NAME_PATTERN.match(v):
            raise ValueError(f"Invalid key name '{v}': must match ^[a-z0-9][a-z0-9_-]{{0,63}}$")
        if v in _RESERVED_KEY_NAMES:
            raise ValueError(
                f"Key name '{v}' is reserved (legacy/internal). Pick a different name."
            )
        return v

    @field_validator("key")
    @classmethod
    def _validate_key(
        cls,
        v: str,
    ) -> str:
        # A keyed entry grants the scopes mapped from its groups (which may
        # include admin), so the key bypasses IdP JWT validation and must clear
        # the same weak-value bar as every other privilege-granting credential.
        # The min_length=32 Field constraint alone accepts a >=32-char known
        # placeholder (e.g. the .env.example value); route the key through the
        # canonical validator to reject well-known literals too. Pydantic
        # validators must raise ValueError, so re-wrap the validator's
        # RuntimeError -- the error then flows through _parse_registry_api_keys'
        # fail-closed path (invalid REGISTRY_API_KEYS disables the feature).
        try:
            return validate_signing_secret(v, "REGISTRY_API_KEYS key", required=True)
        except RuntimeError as e:
            raise ValueError(str(e)) from e


def _repair_stripped_json(
    raw: str,
) -> str:
    """Re-quote a JSON-like string where docker-compose stripped double quotes.

    Converts e.g. {name:{key:val,groups:[g1]}} back to valid JSON by adding
    double quotes around all bare identifiers and values.
    """
    result = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch in "{}[],:":
            result.append(ch)
            i += 1
        elif ch in " \t\n\r":
            i += 1
        else:
            # Read a bare token (everything until a structural char)
            j = i
            while j < len(raw) and raw[j] not in "{}[],:":
                j += 1
            token = raw[i:j].strip()
            result.append(f'"{token}"')
            i = j
    return "".join(result)


def _parse_registry_api_keys(
    raw: str,
) -> list[_RegistryApiKeyEntry]:
    """Parse REGISTRY_API_KEYS env var into validated entries.

    Returns:
        List of entries. Empty list if raw is empty.

    Raises:
        ValueError: on malformed JSON, duplicate name, duplicate key value,
            reserved name, or validation failure on any entry.
    """
    if not raw:
        return []

    try:
        doc = json.loads(raw)
    except json.JSONDecodeError:
        # Docker Compose strips double quotes from .env values containing JSON.
        # Attempt to recover by re-quoting bare identifiers:
        #   {name:{key:val,...}} -> {"name":{"key":"val",...}}
        repaired = _repair_stripped_json(raw)
        try:
            doc = json.loads(repaired)
            logging.warning(
                "REGISTRY_API_KEYS was not valid JSON (docker-compose may have "
                "stripped quotes). Auto-repaired successfully."
            )
        except json.JSONDecodeError as e2:
            raise ValueError(f"REGISTRY_API_KEYS is not valid JSON: {e2}") from e2

    if not isinstance(doc, dict):
        raise ValueError("REGISTRY_API_KEYS must be a JSON object")

    entries: list[_RegistryApiKeyEntry] = []
    seen_names: set[str] = set()
    seen_keys: set[str] = set()

    for name, value in doc.items():
        if name in seen_names:
            raise ValueError(f"Duplicate key name in REGISTRY_API_KEYS: {name}")

        if not isinstance(value, dict):
            raise ValueError(f"Entry for '{name}' must be an object")

        try:
            entry = _RegistryApiKeyEntry(name=name, **value)
        except Exception as e:
            raise ValueError(f"Invalid entry '{name}': {e}") from e

        if entry.key in seen_keys:
            raise ValueError(f"Duplicate key value across entries (conflicts around name '{name}')")

        seen_names.add(entry.name)
        seen_keys.add(entry.key)
        entries.append(entry)

    return entries


async def _build_static_token_map() -> None:
    """Build _STATIC_TOKEN_MAP from env config. Fail-closed on any error."""
    global REGISTRY_STATIC_TOKEN_AUTH_ENABLED, _STATIC_TOKEN_MAP

    if not REGISTRY_STATIC_TOKEN_AUTH_ENABLED:
        return

    token_map: dict[str, dict] = {}

    try:
        parsed = _parse_registry_api_keys(_REGISTRY_API_KEYS_RAW)
    except ValueError as e:
        logging.error(
            "Failed to parse REGISTRY_API_KEYS: %s. Static-token auth DISABLED.",
            e,
        )
        REGISTRY_STATIC_TOKEN_AUTH_ENABLED = False
        return

    for entry in parsed:
        scopes = await map_groups_to_scopes(entry.groups)
        if not scopes:
            logging.warning(
                "Static key '%s' has no scope mappings for groups %s. "
                "Requests using this key will get 403 on all protected endpoints.",
                entry.name,
                entry.groups,
            )
        token_map[entry.name] = {
            "key_bytes": entry.key.encode("utf-8"),
            "groups": list(entry.groups),
            "scopes": scopes,
        }

    if REGISTRY_API_TOKEN:
        # Legacy entry uses the well-known admin scopes directly to avoid a DB
        # roundtrip. The list must include the UI scope name "mcp-registry-admin"
        # so the registry resolves admin UI permissions through the standard path
        # (the hard-coded admin branch was removed in #779).
        token_map["legacy"] = {
            "key_bytes": REGISTRY_API_TOKEN.encode("utf-8"),
            "groups": ["mcp-registry-admin"],
            "scopes": [
                "mcp-registry-admin",
                "mcp-servers-unrestricted/read",
                "mcp-servers-unrestricted/execute",
            ],
            "username_override": "network-user",
            "client_id_override": "network-trusted",
        }

    _STATIC_TOKEN_MAP = token_map

    if not _STATIC_TOKEN_MAP:
        logging.warning(
            "Static-token auth ENABLED but no keys loaded. "
            "Check REGISTRY_API_TOKEN / REGISTRY_API_KEYS. "
            "All bearer tokens will fall through to JWT validation."
        )
    else:
        logging.info(
            "Static-token auth: loaded %d key(s): %s",
            len(_STATIC_TOKEN_MAP),
            sorted(_STATIC_TOKEN_MAP.keys()),
        )


# Get ROOT_PATH for path-based routing (auth server's own path, e.g. /auth-server)
ROOT_PATH = os.environ.get("ROOT_PATH", "").rstrip("/")

# REGISTRY_ROOT_PATH is the registry's base path (e.g. /registry) used for matching
# X-Original-URL paths that come from the registry's nginx. Falls back to ROOT_PATH
# for backward compatibility when both services share the same root path.
REGISTRY_ROOT_PATH = os.environ.get("REGISTRY_ROOT_PATH", ROOT_PATH).rstrip("/")

# Registry API path patterns that use static token auth when enabled
# REGISTRY_ROOT_PATH is prepended so pattern matching works when hosted on a base path (e.g. /registry/api/)
REGISTRY_API_PATTERNS: list = [
    f"{REGISTRY_ROOT_PATH}/api/",
    f"{REGISTRY_ROOT_PATH}/v0.1/",
]

# Federation static token auth: scoped token for federation endpoints only
_federation_static_token_requested: bool = (
    os.environ.get("FEDERATION_STATIC_TOKEN_AUTH_ENABLED", "false").lower() == "true"
)

FEDERATION_STATIC_TOKEN: str = os.environ.get("FEDERATION_STATIC_TOKEN", "")

if _federation_static_token_requested and not FEDERATION_STATIC_TOKEN:
    logging.error(
        "FEDERATION_STATIC_TOKEN_AUTH_ENABLED=true but FEDERATION_STATIC_TOKEN is not set. "
        "Federation static token auth is DISABLED. Set FEDERATION_STATIC_TOKEN or disable the feature. "
        "Falling back to standard IdP JWT validation."
    )
    FEDERATION_STATIC_TOKEN_AUTH_ENABLED: bool = False
else:
    FEDERATION_STATIC_TOKEN_AUTH_ENABLED = _federation_static_token_requested

MIN_FEDERATION_TOKEN_LENGTH: int = 32

# The federation static token bypasses IdP JWT validation, so it must be held to
# the same strength bar as every other signing/marker secret: a short OR
# well-known placeholder value must never be armed for authentication. The
# operator explicitly enabled the feature, so the token is required=True here.
# This is an optional feature, so on a weak/invalid token we degrade gracefully
# (disable the feature) rather than crash the whole process -- mirroring the
# missing-token branch above. Failing closed means the weak token is NOT armed.
if FEDERATION_STATIC_TOKEN_AUTH_ENABLED:
    try:
        FEDERATION_STATIC_TOKEN = validate_signing_secret(
            FEDERATION_STATIC_TOKEN,
            "FEDERATION_STATIC_TOKEN",
            required=True,
        )
    except RuntimeError as e:
        logging.error(
            "FEDERATION_STATIC_TOKEN_AUTH_ENABLED=true but FEDERATION_STATIC_TOKEN is weak: %s "
            "Federation static token auth is DISABLED. Set a strong FEDERATION_STATIC_TOKEN or "
            "disable the feature. Falling back to standard IdP JWT validation.",
            e,
        )
        FEDERATION_STATIC_TOKEN_AUTH_ENABLED = False

# Federation endpoint path patterns (scoped access for federation static token)
# REGISTRY_ROOT_PATH is prepended so pattern matching works when hosted on a base path
FEDERATION_API_PATTERNS: list = [
    f"{REGISTRY_ROOT_PATH}/api/federation/",
    f"{REGISTRY_ROOT_PATH}/api/peers/",
    "/api/peers",  # exact match for list peers (no trailing slash)
]

# Utility functions for GDPR/SOX compliance


def is_request_https(request) -> bool:
    """
    Detect if the original request was HTTPS.

    Priority order:
    1. X-Cloudfront-Forwarded-Proto header (CloudFront deployments)
    2. x-forwarded-proto header (ALB/custom domain deployments)
    3. Request URL scheme (direct access)

    Args:
        request: FastAPI Request object

    Returns:
        True if the original request was HTTPS
    """
    # Check CloudFront header first (ALB won't overwrite this)
    cloudfront_proto = request.headers.get("x-cloudfront-forwarded-proto", "")
    if cloudfront_proto.lower() == "https":
        return True

    # Fall back to standard x-forwarded-proto
    x_forwarded_proto = request.headers.get("x-forwarded-proto", "")
    if x_forwarded_proto.lower() == "https":
        return True

    # Finally check request scheme
    return request.url.scheme == "https"


def mask_sensitive_id(value: str) -> str:
    """Mask sensitive IDs showing only first and last 4 characters."""
    if not value or len(value) <= 8:
        return "***MASKED***"
    return f"{value[:4]}...{value[-4:]}"


def hash_username(username: str) -> str:
    """Hash username for privacy compliance."""
    if not username:
        return "anonymous"
    return f"user_{hashlib.sha256(username.encode()).hexdigest()[:8]}"


def anonymize_ip(ip_address: str) -> str:
    """Anonymize IP address by masking last octet for IPv4."""
    if not ip_address or ip_address == "unknown":
        return ip_address
    if "." in ip_address:  # IPv4
        parts = ip_address.split(".")
        if len(parts) == 4:
            return f"{'.'.join(parts[:3])}.xxx"
    elif ":" in ip_address:  # IPv6
        # Mask last segment
        parts = ip_address.split(":")
        if len(parts) > 1:
            parts[-1] = "xxxx"
            return ":".join(parts)
    return ip_address


def mask_token(token: str) -> str:
    """Mask a token/credential for logging, emitting no part of the value.

    Even a short prefix is credential material: for opaque tokens (API keys,
    PATs, session ids) the leading characters are real key-space, so nothing
    from the value is ever emitted -- only a fixed marker. Distinguishing an
    empty value aids diagnostics without disclosing anything.
    """
    if not token:
        return "***EMPTY***"
    return "***MASKED***"


def _normalize_redirect_uri(url: str) -> str:
    """Normalize an absolute redirect URI for exact-match comparison.

    Lower-cases the scheme and host, drops a default port, and strips a
    trailing slash from the path so that cosmetically different but equivalent
    URIs compare equal. Query and fragment are preserved as-is because they can
    be security-relevant. Returns the input unchanged when it is not an
    absolute http(s) URL (nothing to normalize).
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return url
    host = parsed.hostname.lower()
    default_port = 443 if parsed.scheme == "https" else 80
    if parsed.port and parsed.port != default_port:
        netloc = f"{host}:{parsed.port}"
    else:
        netloc = host
    path = parsed.path.rstrip("/")
    normalized = f"{parsed.scheme.lower()}://{netloc}{path}"
    if parsed.query:
        normalized = f"{normalized}?{parsed.query}"
    if parsed.fragment:
        normalized = f"{normalized}#{parsed.fragment}"
    return normalized


@lru_cache(maxsize=8)
def _parse_allowed_redirect_uris(raw: str) -> frozenset[str]:
    """Parse+normalize a raw allowlist string into a frozenset (cached by input).

    Keyed on the raw string so repeated calls with the same value skip
    re-parsing. Because ``_get_allowed_redirect_uris`` re-reads the environment
    on every call and passes the current value as the cache key, a runtime
    change to OAUTH2_ALLOWED_REDIRECT_URIS is a cache miss that recomputes from
    the new value -- the stale entry is never looked up again, so no explicit
    cache invalidation (``cache_clear``) is needed. ``maxsize`` only bounds the
    number of distinct raw strings ever seen (one in practice). An empty/blank
    string yields an empty set.
    """
    stripped = raw.strip()
    if not stripped:
        return frozenset()
    return frozenset(
        _normalize_redirect_uri(entry.strip()) for entry in stripped.split(",") if entry.strip()
    )


def _get_allowed_redirect_uris() -> frozenset[str]:
    """Return the configured exact-match redirect URI allowlist.

    Read from OAUTH2_ALLOWED_REDIRECT_URIS (comma-separated absolute URIs).
    Each entry is normalized so comparison is stable. An empty/unset value
    yields an empty set, which signals the caller to fall back to the weaker
    cookie-domain heuristic (documented as the non-hardened mode).
    """
    return _parse_allowed_redirect_uris(os.environ.get("OAUTH2_ALLOWED_REDIRECT_URIS", ""))


def _evaluate_redirect(
    url: str,
    request: Request | None = None,
) -> tuple[bool, str]:
    """Decide whether a login/logout redirect target is safe, with a reason.

    Single source of truth for the redirect decision. Returns
    ``(allowed, reason)`` where ``reason`` is a short, low-cardinality label
    suitable for a metric and for a redacted log line:
      - ``empty``            -- no URL supplied
      - ``backslash``        -- contains a backslash (legacy-browser bypass)
      - ``protocol_relative``-- ``//host`` off-site redirect
      - ``relative``         -- same-origin relative path (ALLOWED)
      - ``scheme``           -- non-http(s) absolute scheme
      - ``allowlist_match``  -- exact match against the allowlist (ALLOWED)
      - ``not_in_allowlist`` -- allowlist configured, no match
      - ``cookie_domain``    -- legacy cookie-domain heuristic decision

    Precedence (fail closed):
      1. Relative URLs (no scheme and no netloc) are always safe -- they are
         same-origin by construction.
      2. Non-http(s) absolute URLs are always rejected.
      3. If an exact-match allowlist is configured
         (OAUTH2_ALLOWED_REDIRECT_URIS), the absolute URL is permitted ONLY
         when it exactly matches a normalized allowlist entry. This is the
         hardened path: a subdomain of the cookie domain that is not on the
         list is rejected.
      4. If no allowlist is configured, fall back to the legacy cookie-domain
         heuristic for backward compatibility. This is the weaker mode;
         configuring the allowlist is the recommended posture.
    """
    if not url:
        return False, "empty"
    # A backslash is not a valid path separator, but some legacy browsers
    # rewrite it to "/" before following a redirect, turning "/\evil.com" into
    # the protocol-relative "//evil.com" (an off-site redirect). urlparse treats
    # it as a relative path, so reject it explicitly before the same-origin
    # shortcut below (fail closed).
    if "\\" in url:
        return False, "backslash"
    # Reject protocol-relative ("//evil.com") before urlparse: a browser follows
    # it off-site. urlparse classifies it as netloc (not path), so catching it
    # here also gives an accurate reason label instead of the generic "scheme".
    if url.startswith("//"):
        return False, "protocol_relative"
    parsed = urlparse(url)
    if not parsed.scheme and not parsed.netloc:
        return True, "relative"
    if parsed.scheme not in ("http", "https"):
        return False, "scheme"

    allowlist = _get_allowed_redirect_uris()
    if allowlist:
        if _normalize_redirect_uri(url) in allowlist:
            return True, "allowlist_match"
        return False, "not_in_allowlist"

    # The login sets the session cookie on settings.session_cookie_domain, which
    # also loads .env; os.environ would miss a domain set only there.
    cookie_domain = (settings.session_cookie_domain or "").strip()
    allowed = _is_redirect_within_cookie_domain(url, cookie_domain, request)
    return allowed, "cookie_domain"


def _redact_redirect_uri(url: str) -> str:
    """Reduce a (rejected, untrusted) redirect URL to scheme+host for logging.

    A rejected redirect_uri is untrusted and its path/query/fragment may carry
    tokens or PII, so never log it whole. Returns just ``scheme://host`` for an
    absolute http(s) URL, or a coarse placeholder otherwise.
    """
    try:
        parsed = urlparse(url)
    except Exception:  # pragma: no cover - urlparse is very tolerant
        return "<unparseable>"
    if parsed.scheme in ("http", "https") and parsed.hostname:
        return f"{parsed.scheme}://{parsed.hostname}"
    if url.startswith("//"):
        return "//<host>"
    return "<non-absolute>"


def _is_redirect_uri_allowed(
    url: str,
    request: Request | None = None,
) -> bool:
    """Return whether a login/logout redirect target is safe.

    Thin bool wrapper over ``_evaluate_redirect`` (the single source of truth),
    kept for call sites and tests that only need the yes/no decision.
    """
    allowed, _reason = _evaluate_redirect(url, request)
    return allowed


def _is_redirect_within_cookie_domain(
    url: str,
    cookie_domain: str,
    request: Request | None = None,
) -> bool:
    """Check if an absolute redirect URL is safe to redirect to.

    An absolute URL is safe when either:
      - its (scheme, host) matches the inbound request's origin (same-origin
        is always safe because the browser already trusts that host), or
      - its host is within SESSION_COOKIE_DOMAIN, which defines the
        cross-subdomain trust boundary for deployments that share the session
        cookie across hosts (e.g. ".example.com" covers the apex and any
        subdomain).

    SESSION_COOKIE_DOMAIN is optional: .env.example documents the empty default
    for single-domain deployments, so this helper must not reject same-origin
    redirects when it is unset.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    hostname = (parsed.hostname or "").lower()

    if request is not None:
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
        forwarded_host = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        request_scheme = forwarded_proto or request.url.scheme
        # Compare hostnames only, never host:port. urlparse(url).hostname above
        # already strips the port, and request.url.hostname is port-less too, but
        # a raw X-Forwarded-Host may carry a port (e.g. "localhost:7860" from the
        # registry's server-to-server logout hop). Normalize the forwarded value
        # the same way so a same-origin redirect isn't falsely rejected.
        if forwarded_host:
            request_host = (urlparse(f"//{forwarded_host}").hostname or "").lower()
        else:
            request_host = (request.url.hostname or "").lower()
        if request_host and parsed.scheme == request_scheme and hostname == request_host:
            return True

    # Trust the deployment's own configured external host. On the internal
    # server-to-server logout hop (issue #1503), the registry reaches auth-server
    # over the cluster network, so the request origin auth-server reconstructs is
    # the internal scheme/host (e.g. http/loopback), NOT the public URL — the
    # same-origin match above then fails for a legitimate https public
    # redirect_uri and the redirect is wrongly dropped (Cognito then rejects the
    # logout with "Required parameters missing"). The redirect_uri's host being
    # the deployment's OWN declared public host is safe by definition (it is not
    # user-controlled here; it is derived from the registry's trusted-host
    # allowlist), so accept it regardless of the reconstructed request scheme.
    configured_host = _configured_external_host()
    if configured_host and hostname == configured_host:
        return True

    if not cookie_domain:
        return False
    apex = cookie_domain.lstrip(".").lower()
    return hostname == apex or hostname.endswith(f".{apex}")


def _configured_external_host() -> str:
    """Return the deployment's own public host from configured external URLs.

    Prefers ``AUTH_SERVER_EXTERNAL_URL`` (the public URL, distinct from the
    internal ``registry_url``/service URL), falling back to ``REGISTRY_URL``.
    Returns a lower-cased hostname (no scheme/port) or "" if none is configured.
    This is the deployment's own declared host, used to approve a same-origin
    redirect_uri even when the request reaches auth-server over the internal
    network (where the reconstructed request scheme/host is not the public one).
    """
    for env_name in ("AUTH_SERVER_EXTERNAL_URL", "REGISTRY_URL"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            host = (urlparse(raw).hostname or "").lower()
            if host:
                return host
    return ""


def _is_safe_redirect_url(
    url: str,
    allowed_hosts: set[str] | None = None,
) -> bool:
    """Validate that a redirect URL is safe (relative or same-origin).

    Prevents open redirect attacks by ensuring the URL is either:
    - A relative path (no scheme or netloc)
    - An absolute URL with an allowed hostname and safe scheme (http/https)

    Args:
        url: The URL to validate.
        allowed_hosts: Set of allowed hostnames. If None, only relative URLs are allowed.

    Returns:
        True if the URL is safe to redirect to, False otherwise.
    """
    if not url:
        return False
    parsed = urlparse(url)
    # Allow relative URLs (no scheme and no netloc)
    if not parsed.scheme and not parsed.netloc:
        return True
    # Block non-http(s) schemes (e.g., javascript:, data:, etc.)
    if parsed.scheme not in ("http", "https"):
        return False
    # If allowed_hosts is provided, check hostname
    if allowed_hosts is not None:
        return parsed.hostname in allowed_hosts
    # No allowed_hosts and URL is absolute — reject by default
    return False


def _mask_sensitive_dict(
    data: dict,
    sensitive_keys: tuple = ("access_token", "refresh_token", "token", "secret", "password"),
) -> dict:
    """
    Recursively mask sensitive fields in a dictionary for safe logging.

    Args:
        data: Dictionary to process
        sensitive_keys: Tuple of key names to mask

    Returns:
        New dictionary with sensitive fields masked
    """
    if not isinstance(data, dict):
        return data

    masked: dict[str, Any] = {}
    for key, value in data.items():
        key_lower = key.lower()
        if any(sensitive in key_lower for sensitive in sensitive_keys):
            if isinstance(value, str) and value:
                masked[key] = mask_token(value)
            else:
                masked[key] = "***MASKED***"
        elif isinstance(value, dict):
            masked[key] = _mask_sensitive_dict(value, sensitive_keys)
        elif isinstance(value, list):
            masked[key] = [
                _mask_sensitive_dict(item, sensitive_keys) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            masked[key] = value
    return masked


# Substrings that mark a header name (case-insensitive) as credential-bearing.
# Matching is fail-closed: any header whose name contains one of these markers
# has its value masked, so a new credential header (e.g. ``X-Auth-Credential``,
# ``X-Api-Key``) forwarded on the auth subrequest is never logged in plaintext.
#
# KEEP IN SYNC with ``registry.common.log_redaction.SENSITIVE_HEADER_SUBSTRINGS``
# -- this is a duplicate because the auth server is a separate deployable and
# cannot import the registry package. ``test_header_substrings_match_shared_redactor``
# (tests/auth_server/unit/test_server.py) fails if the two lists drift apart.
_SENSITIVE_HEADER_SUBSTRINGS: tuple[str, ...] = (
    "authorization",
    "cookie",
    "token",
    "secret",
    "credential",
    "x-mcp-connector-",
    "password",
    "api-key",
    "apikey",
    "auth",
    "jwt",
    "bearer",
    "session",
    "key",
)


def _is_sensitive_header_name(name: str) -> bool:
    """Return True when a header name should be masked before logging."""
    lowered = name.lower()
    return any(marker in lowered for marker in _SENSITIVE_HEADER_SUBSTRINGS)


def mask_headers(headers: dict) -> dict:
    """Mask sensitive headers for logging compliance.

    Uses fail-closed substring matching so any credential-bearing header is
    masked, not just a fixed allowlist a new header name could slip past.
    """
    masked = {}
    for key, value in headers.items():
        key_lower = key.lower()
        if key_lower in ["x-user-pool-id", "x-client-id"]:
            masked[key] = mask_sensitive_id(value)
        elif _is_sensitive_header_name(key):
            if "bearer" in str(value).lower():
                # Extract token part and mask it
                parts = str(value).split(" ", 1)
                if len(parts) == 2:
                    masked[key] = f"Bearer {mask_token(parts[1])}"
                else:
                    masked[key] = mask_token(value)
            else:
                masked[key] = "***MASKED***"
        else:
            masked[key] = value
    return masked


def safe_identity_summary(claims: dict) -> dict:
    """Return a non-sensitive summary of an id_token claim set / user-info dict.

    id_token claims and userInfo responses carry PII (email, name, full group
    membership) and must never be logged verbatim. This produces a compact,
    log-safe view: the stable ``sub`` identifier (masked), a masked
    ``preferred_username`` when present, the count of groups/roles, and the set
    of claim NAMES only (never their values).

    Args:
        claims: Decoded id_token claims or a userInfo response dict.

    Returns:
        A dict safe to log at any level, containing only identifiers and counts.
    """
    if not isinstance(claims, dict):
        return {"claims": "unavailable"}

    groups = claims.get("groups")
    if not isinstance(groups, list):
        groups = claims.get("roles")
    group_count = len(groups) if isinstance(groups, list) else 0

    summary: dict = {
        "sub": mask_sensitive_id(str(claims["sub"])) if claims.get("sub") else None,
        "group_count": group_count,
        "claim_names": sorted(str(k) for k in claims),
    }
    preferred = claims.get("preferred_username")
    if preferred:
        summary["preferred_username"] = mask_sensitive_id(str(preferred))
    return summary


async def map_groups_to_scopes(groups: list[str]) -> list[str]:
    """
    Map identity provider groups to MCP scopes by querying DocumentDB directly.

    Args:
        groups: List of group names from identity provider (Cognito, Keycloak, etc.)

    Returns:
        List of MCP scopes
    """
    if not isinstance(groups, list) or not all(isinstance(group, str) for group in groups):
        logger.warning(
            "map_groups_to_scopes received a non-array groups value (%s); "
            "treating as no groups (fail closed)",
            type(groups).__name__,
        )
        return []

    scopes = []

    # Resolve all groups to scopes in a single query. Issuing one query per
    # group serialized a DB round-trip per group on every authenticated
    # request, which dominated latency for users with many groups on a remote
    # cluster. get_group_mappings_bulk collapses that into one $in query.
    try:
        scope_repo = get_scope_repository()
        scopes = await scope_repo.get_group_mappings_bulk(groups)
        logger.debug(f"Mapped {len(groups)} groups to scopes: {scopes}")
    except Exception as e:
        logger.error(f"Error querying group mappings from DocumentDB: {e}", exc_info=True)
        # Fall back to in-memory config if DocumentDB query fails
        group_mappings = SCOPES_CONFIG.get("group_mappings", {})
        for group in groups:
            if group in group_mappings:
                group_scopes = group_mappings[group]
                scopes.extend(group_scopes)
                logger.debug(f"Mapped group '{group}' to scopes (fallback): {group_scopes}")

    # Remove duplicates while preserving order
    seen = set()
    unique_scopes = []
    for scope in scopes:
        if scope not in seen:
            seen.add(scope)
            unique_scopes.append(scope)

    logger.info(f"Final mapped scopes: {unique_scopes}")
    return unique_scopes


async def validate_session_cookie(cookie_value: str) -> dict[str, Any]:
    """
    Validate session cookie using itsdangerous serializer.

    Args:
        cookie_value: The session cookie value

    Returns:
        Dict containing validation results matching JWT validation format:
        {
            'valid': True,
            'username': str,
            'scopes': List[str],
            'method': 'session_cookie',
            'groups': List[str]
        }

    Raises:
        ValueError: If cookie is invalid or expired
    """
    # Use global signer initialized at startup
    global signer
    if not signer:
        logger.warning("Global signer not configured for session cookie validation")
        raise ValueError("Session cookie validation not configured")

    try:
        # The cookie carries only an opaque session_id; the full record lives
        # server-side. SESSION_MAX_AGE_SECONDS bounds the signature's age, as
        # in the registry, and with the __Host- prefix the salt names the
        # cookie, so a value signed for another cookie name is refused.
        payload = signer.loads(
            cookie_value,
            max_age=settings.session_max_age_seconds,
            salt=settings.session_cookie_signing_salt,
        )

        # Reject legacy dict-payload cookies (forces re-login post-rollout).
        if not isinstance(payload, str):
            raise ValueError("Legacy session cookie format; please re-login")

        from session_store import resolve_session

        session_data = await resolve_session(payload)
        if not session_data or not session_data.get("username"):
            raise ValueError("Session not found or expired")

        username = session_data["username"]
        groups = session_data.get("groups", [])
        scopes = await map_groups_to_scopes(groups)

        logger.info(f"Session cookie validated for user: {hash_username(username)}")

        return {
            "valid": True,
            "username": username,
            "scopes": scopes,
            "method": "session_cookie",
            "groups": groups,
            "client_id": "",  # Not applicable for session
            "data": session_data,
        }
    except SignatureExpired:
        logger.warning("Session cookie has expired")
        raise ValueError("Session cookie has expired")
    except BadSignature:
        logger.warning("Invalid session cookie signature")
        raise ValueError("Invalid session cookie")
    except ValueError:
        raise
    except Exception as e:
        logger.error(f"Session cookie validation error: {e}")
        raise ValueError(f"Session cookie validation failed: {e}")


def parse_server_and_tool_from_url(original_url: str) -> tuple[str | None, str | None]:
    """
    Parse server name and tool name from the original URL and request payload.

    Args:
        original_url: The original URL from X-Original-URL header

    Returns:
        Tuple of (server_name, tool_name) or (None, None) if parsing fails
    """
    try:
        parsed_url = urlparse(original_url)
        path = parsed_url.path.strip("/")

        # The path should be in format: /server_name/...
        # Extract the first path component as server name
        path_parts = path.split("/") if path else []
        server_name = path_parts[0] if path_parts else None

        logger.debug(f"Parsed server name '{server_name}' from URL path: {path}")
        return server_name, None  # Tool name would need to be extracted from request payload

    except Exception as e:
        logger.error(f"Failed to parse server/tool from URL {original_url}: {e}")
        return None, None


def _classify_rate_limit_target(
    server_name: str | None,
    a2a_agent_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Classify the request target into a (entity_type, name) pair for Limit B.

    v1 recognizes two coarse target kinds:
    - A2A agent requests -> ("a2a_agent", agent_path).
    - MCP server requests -> ("mcp_server", server_name).

    Fine-grained tool/skill targets are a later phase (they need the JSON-RPC
    payload) and are not classified here. Returns (None, None) when the request
    is neither, so the caller simply skips the target gate.

    ``a2a_agent_path`` is the agent ``/validate`` already authorized (see
    ``_resolve_a2a_agent_path``), or None when it decided the request is not an
    agent call. The URL is not parsed again here: an MCP server registered under
    ``/agent/`` is an MCP request, and the limit counts against the same agent
    or server the authorization check used.
    """
    if a2a_agent_path:
        return "a2a_agent", a2a_agent_path
    if server_name:
        return "mcp_server", server_name
    return None, None


def _resolve_rate_limit_caller(
    validation_result: dict,
) -> tuple[str | None, str | None]:
    """Resolve the (username, client_id) the rate limiter keys on.

    The rate limiter classifies a caller as an AGENT when ``client_id`` is set,
    else a USER, and keys the per-caller counter on that identity. But
    ``validation_result['client_id']`` is NOT a reliable agent signal, and the
    right discriminator is **provider-specific**:

    - Keycloak / Entra / Auth0: a user (browser / password-grant) token carries
      the OAuth client only as ``azp`` (copied into ``validation_result``), while
      a machine (``client_credentials``) token additionally carries a top-level
      ``client_id`` **claim** and a ``service-account-*`` subject. So the agent
      signal is a top-level ``client_id`` claim (or a ``service-account-*``
      ``preferred_username``).
    - Cognito: BOTH user access tokens and M2M tokens carry a ``client_id``
      claim, so ``client_id`` cannot discriminate. A Cognito user access token
      carries a ``username`` claim; a Cognito M2M (``client_credentials``) token
      does not. So the agent signal on Cognito is the ABSENCE of ``username``.

    Using ``client_id`` alone would misclassify every human as an agent (picking
    the group's agent limit, and bucketing all web users under one shared client
    counter) -- on Keycloak for password-grant tokens, and on Cognito for every
    user access token.

    Returns (username, client_id) to pass to ``RateLimiter.check``: for a user,
    ``(username, None)``; for an agent, ``(username_or_None, client_id)`` so the
    limiter's agent branch is taken and keys on the client.
    """
    username = validation_result.get("username")
    client_id = validation_result.get("client_id")
    method = validation_result.get("method")
    claims = validation_result.get("data") or {}
    if not isinstance(claims, dict):
        claims = {}

    token_client_id = claims.get("client_id")

    if method == "cognito":
        # Cognito: M2M (client_credentials) access token has no end-user
        # ``username`` claim; a user access token always does.
        is_machine = bool(token_client_id) and "username" not in claims
    else:
        # Keycloak / Entra / Auth0 (and any OIDC provider that copies azp into
        # client_id): only a client_credentials token carries a top-level
        # client_id claim or a service-account-* subject.
        preferred = claims.get("preferred_username") or ""
        is_machine = bool(token_client_id) or preferred.startswith("service-account-")

    if is_machine:
        return username, (token_client_id or client_id)

    # Human user: key on username; drop the azp/client_id so the limiter's user
    # branch is taken.
    return username, None


async def _enforce_rate_limit(
    validation_result: dict,
    server_name: str | None,
    a2a_agent_path: str | None = None,
) -> None:
    """Enforce caller + target rate limits; raise HTTPException(429) if over a limit.

    Keys strictly on the validated-token identity (``client_id`` or ``username`` from
    ``validation_result``) -- NEVER a client-supplied header. No-op unless
    ``RATE_LIMITING_ENABLED`` is set. Any unexpected limiter error is swallowed
    (the limiter itself already fails open per-gate); rate limiting must never
    turn into a 500 on the auth path.
    """
    # Dual import context (matches the observability/egress_obo pattern above):
    # the deployed container runs server.py with /app as the module root (top-level
    # import), while the repo-root/test context sees the auth_server package.
    try:
        from rate_limiting_config import RATE_LIMITING_ENABLED, get_rate_limiter
    except ImportError:
        from auth_server.rate_limiting_config import RATE_LIMITING_ENABLED, get_rate_limiter

    if not RATE_LIMITING_ENABLED:
        return

    # Username / client_id from the validated token only, never a client header.
    # The limiter resolves the caller's RATE-LIMIT groups from the memberships
    # collection keyed on these; the token's authz "groups" claim is deliberately
    # NOT passed here (no IdP emits rate-limit groups, and mixing them into authz
    # groups could change scopes).
    # Resolve the caller identity the limiter keys on. client_id is set ONLY for a
    # genuine machine (client_credentials) token, so a human is classified as a
    # user -- see _resolve_rate_limit_caller for why validation_result['client_id']
    # (azp-derived) cannot be used directly.
    username, client_id = _resolve_rate_limit_caller(validation_result)
    if not username and not client_id:
        return

    target_entity_type, target_name = _classify_rate_limit_target(server_name, a2a_agent_path)

    # Scope: rate limiting applies to DATA-PLANE calls only (an MCP server or A2A
    # agent target). Control-plane /api/* requests have no classified target, so
    # they are exempt -- caller limits never throttle the dashboard/login/config UI.
    if not target_entity_type:
        return

    # Admin bypass: an operator must not be able to lock themselves out. Admins
    # skip caller gates (target gates still protect a weak backend).
    is_admin = bool(validation_result.get("is_admin", False))

    try:
        decision = await get_rate_limiter().check(
            username=username,
            client_id=client_id,
            is_admin=is_admin,
            target_entity_type=target_entity_type,
            target_name=target_name,
        )
    except Exception as exc:
        # The limiter fails open internally; this is a last-resort guard so an
        # unexpected error here can never 500 the /validate path.
        logger.warning(f"rate-limit enforcement skipped due to error: {exc}")
        return

    if not decision.allowed:
        if decision.quarantined:
            # A hard quarantine block, NOT a throttle: return a plain 403 with NO
            # X-RateLimit-Throttled marker, so nginx @forbidden_error returns a plain
            # 403 (never a 429 rewrite). Quarantine is an access decision, not a rate.
            raise HTTPException(
                status_code=403,
                detail={"error": "quarantined", "axis": decision.axis},
            )
        # NOTE: /validate is nginx's internal auth_request subrequest, never a
        # client-facing endpoint. nginx's auth_request module only forwards 401
        # and 403 from the subrequest; any other status (including 429) is turned
        # into a 500 at the parent location ("auth request unexpected status").
        # So a throttle is signalled as a 403 carrying X-RateLimit-* headers (incl.
        # the X-RateLimit-Throttled marker); the @forbidden_error named location in
        # nginx captures those headers and rewrites the response into a real 429 +
        # Retry-After for the client. Returning 429 here would surface as 500.
        raise HTTPException(
            status_code=403,
            detail={
                "error": "rate_limit_exceeded",
                "axis": decision.axis,
                "retry_after": decision.retry_after,
            },
            headers=decision.headers(),
        )


def _normalize_server_name(name: str) -> str:
    """
    Normalize server name by removing leading and trailing slashes for comparison.

    This handles cases where a server is registered with a leading or trailing
    slash but accessed without one (or vice versa). Scope configs from the UI
    store server names with a leading slash (e.g. '/cloudflare-docs') while the
    URL extraction produces names without one (e.g. 'cloudflare-docs').

    Args:
        name: Server name to normalize

    Returns:
        Normalized server name (without leading or trailing slashes)
    """
    return normalize_server_name(name)


def _server_names_match(name1: str, name2: str) -> bool:
    """
    Compare two server names, normalizing for trailing slashes.
    Supports wildcard matching with '*'.

    Args:
        name1: First server name (can be '*' for wildcard)
        name2: Second server name

    Returns:
        True if names match (ignoring trailing slashes) or if name1 is '*', False otherwise
    """
    # Shared with the registry's tool access listing (issue #2102).
    return server_names_match(name1, name2)


async def _resolve_server_path(server_name: str) -> str:
    """Map the proxy's server identifier to a registered server path.

    The proxy passes a bare name (e.g. "airegistry-tools") while servers are
    stored under an _id like "/airegistry-tools/". The repository matches both
    trailing-slash forms, so a leading slash is all that is needed here.
    """
    if not server_name:
        raise LookupError("empty server identifier")
    return "/" + server_name.strip("/")


async def _get_blocked_tools(server_name: str) -> set[str]:
    """Fresh, fail-closed read of the blocked-tool set for a server."""
    path = await _resolve_server_path(server_name)
    return await get_server_repository().get_blocked_tools(path)


# Synthetic per-server "connect" tool (issue #1860). While a user has not yet
# connected an oauth_user server's provider account, tools/list returns this one
# tool so chat clients, which only call tools they can see, have a way to reach
# the consent URL. The mcp-proxy hop answers every call to this name itself and
# never forwards it upstream, so on a direct route it is authorized like
# tools/list (access to the server) rather than as an individual tool.
CONNECT_TOOL_PREFIX: str = "connect_mcpgw_"
# MCP tool names are limited to 128 characters of [A-Za-z0-9_.-].
_TOOL_NAME_MAX_LENGTH: int = 128
_TOOL_NAME_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9_.-]")


def _connect_tool_name(server_path: str) -> str:
    """Return the synthetic connect tool's name for one registered server.

    Args:
        server_path: The registered server path, with or without slashes.

    Returns:
        ``connect_mcpgw_<server>`` with characters MCP does not allow in a tool
        name replaced by ``_``, truncated to the MCP length limit.
    """
    safe_path = _TOOL_NAME_UNSAFE_CHARS.sub("_", server_path.strip("/"))
    return (CONNECT_TOOL_PREFIX + safe_path)[:_TOOL_NAME_MAX_LENGTH]


def _is_connect_tool_call(
    server_path: str,
    method: str | None,
    tool_name: object,
) -> bool:
    """True when the request calls this server's synthetic connect tool.

    The comparison is against the one exact name derived for ``server_path``:
    no prefix matching, so another server's connect name or any name that only
    starts with the prefix is an ordinary tool.
    """
    if method != "tools/call" or not isinstance(tool_name, str):
        return False
    return tool_name == _connect_tool_name(server_path)


def _scope_check_target(
    server_path: str,
    method: str,
    tool_name: str | None,
    direct_route: bool,
) -> tuple[str, str | None]:
    """Return the method and tool a request must be authorized for.

    A call to the server's synthetic connect tool on a DIRECT route is checked
    as ``tools/list``: the caller still needs access to the server, but not a
    grant for a tool the backend does not have. This is safe only because every
    direct-route MCP request passes through the mcp-proxy hop, which answers
    the connect tool locally. Virtual routes never get the exemption: nginx
    proxies a virtual route's non-egress backends straight to the backend.

    Args:
        server_path: The registered server path being authorized.
        method: The JSON-RPC method of the request.
        tool_name: ``params.name`` of a ``tools/call``, else None.
        direct_route: True only when nginx asserted a direct route (or the
            signed hop token says the route is not virtual).

    Returns:
        ``(method, tool_name)`` to pass to ``validate_server_tool_access``.
    """
    if direct_route and _is_connect_tool_call(server_path, method, tool_name):
        logger.info(
            "Authorizing synthetic connect tool for server='%s' as tools/list",
            server_path,
        )
        return "tools/list", None
    return method, tool_name


# MCP methods that any scope with access to a server allows, whatever its methods
# list says. server/discover (MCP 2026-07-28) only reports the server's protocol
# versions and capabilities. A client notification acknowledges or cancels and
# returns no data. Neither reveals or changes anything the server-level grant
# does not already cover. Never applied to HTTP verbs (the generic-proxy hop).
_SERVER_ACCESS_METHODS: frozenset[str] = frozenset({"server/discover"})
_SERVER_ACCESS_METHOD_PREFIX: str = "notifications/"


def _granted_by_server_access(
    method: str,
    is_http_verb: bool,
) -> bool:
    """Whether any access to a server is enough for this MCP method."""
    if is_http_verb or not isinstance(method, str):
        return False
    return method in _SERVER_ACCESS_METHODS or method.startswith(_SERVER_ACCESS_METHOD_PREFIX)


async def validate_server_tool_access(
    server_name: str,
    method: str,
    tool_name: str,
    user_scopes: list[str],
    is_http_verb: bool = False,
) -> bool:
    """
    Validate if the user has access to the specified server method/tool based on scopes.

    Args:
        server_name: Name of the MCP server
        method: Name of the method being accessed (e.g., 'initialize', 'notifications/initialized', 'tools/list')
        tool_name: Name of the specific tool being accessed (optional, for tools/call)
        user_scopes: List of user scopes from token
        is_http_verb: True when ``method`` is an HTTP verb from the generic-proxy
            hop (GET/POST/...), False for MCP method tokens. When True, the legacy
            ``"*"``/``"all"`` methods wildcard does NOT grant (that wildcard means
            "all MCP methods" only); an HTTP verb requires explicit enumeration
            (``["GET","HEAD"]``) or the distinct ``"http:*"`` token. This blocks a
            silent privilege escalation where an existing ``methods:["*"]`` scope
            would start authorizing DELETE/PUT the instant its entity is proxied.

    Returns:
        True if access is allowed, False otherwise
    """
    if method == "tools/call" and tool_name:
        try:
            blocked = await _get_blocked_tools(server_name)
        except Exception as exc:
            # Fail closed: if block state is indeterminate, deny the call.
            logger.error(f"blocked-tool lookup failed for {server_name}: {exc}")
            logger.info(f"Access denied (block lookup): server='{server_name}' tool='{tool_name}'")
            return False
        if tool_name in blocked:
            logger.info(f"Access denied (blocked tool): server='{server_name}' tool='{tool_name}'")
            return False

    try:
        # Verbose per-request trace. Kept at DEBUG (never INFO): this runs on the
        # hot /validate path for every MCP proxy request, and user_scopes /
        # scope_config carry the full authorization policy. The single audit
        # record is the one INFO "Access granted/denied" line emitted at each
        # return point below.
        logger.debug("=== VALIDATE_SERVER_TOOL_ACCESS START ===")
        logger.debug(f"Requested server: '{server_name}'")
        logger.debug(f"Requested method: '{method}'")
        logger.debug(f"Requested tool: '{tool_name}'")
        logger.debug(f"User scopes: {user_scopes}")

        # Query DocumentDB directly for server access rules
        scope_repo = get_scope_repository()

        # Check each user scope to see if it grants access
        for scope in user_scopes:
            logger.debug(f"--- Checking scope: '{scope}' ---")

            # Query DocumentDB for this scope's server access rules
            scope_config = await scope_repo.get_server_scopes(scope)

            if not scope_config:
                logger.debug(f"Scope '{scope}' not found in DocumentDB")
                continue

            logger.debug(f"Scope '{scope}' config: {scope_config}")

            # The scope_config is directly a list of server configurations
            # since the permission type is already encoded in the scope name
            for server_config in scope_config:
                logger.debug(f"  Examining server config: {server_config}")
                server_config_name = server_config.get("server")
                logger.debug(
                    f"  Server name in config: '{server_config_name}' vs requested: '{server_name}'"
                )

                if _server_names_match(server_config_name, server_name):
                    logger.debug("  Server name matches")

                    if _granted_by_server_access(method, is_http_verb):
                        logger.info(
                            f"Access granted: server='{server_name}' method='{method}' "
                            f"tool='{tool_name}' (any server access)"
                        )
                        return True

                    # Check methods first
                    # A bare string is a one-item list, never a substring test.
                    allowed_methods = normalize_name_list(server_config.get("methods"))
                    logger.debug(f"  Allowed methods for server '{server_name}': {allowed_methods}")
                    logger.debug(f"  Checking if method '{method}' is in allowed methods...")

                    # Wildcard support — SPLIT value spaces (privilege-escalation guard).
                    # For an HTTP verb (generic-proxy hop), the legacy "*"/"all"
                    # wildcard does NOT grant: it means "all MCP methods" only. An
                    # HTTP verb needs explicit enumeration or the distinct "http:*"
                    # token, so an existing methods:["*"] scope cannot silently start
                    # authorizing DELETE/PUT when its entity is flipped is_proxied.
                    if is_http_verb:
                        has_wildcard_methods = _HTTP_VERB_WILDCARD in allowed_methods
                    else:
                        has_wildcard_methods = "all" in allowed_methods or "*" in allowed_methods

                    # HTTP verbs are canonically upper-case (nginx $request_method is
                    # upper, and /validate upper-cases defensively). Match them
                    # case-INSENSITIVELY against the stored methods so a scope authored
                    # as lower-case "get" still authorizes a GET — a read-side backstop
                    # that covers every write path and pre-existing data, not just the
                    # editor. MCP method tokens (tools/list, ...) stay case-sensitive.
                    if is_http_verb:
                        method_in_allowed = method.upper() in {m.upper() for m in allowed_methods}
                    else:
                        method_in_allowed = method in allowed_methods

                    # for all methods except tools/call we are good if the method is allowed
                    # for tools/call we need to do an extra validation to check if the tool
                    # itself is allowed or not
                    if (method_in_allowed or has_wildcard_methods) and method != "tools/call":
                        logger.debug(f"  Method '{method}' found in allowed methods")
                        logger.debug(f"scope '{scope}' allows access to {server_name}.{method}")
                        logger.info(
                            f"Access granted: server='{server_name}' method='{method}' "
                            f"tool='{tool_name}'"
                        )
                        return True

                    # An HTTP verb (generic hop) matches ONLY the methods list —
                    # never the tools list. Falling through to the tools check
                    # would let a `tools:["*"]` or backward-compat tools entry
                    # authorize an HTTP verb, reopening the same escalation the
                    # methods-wildcard split above closes. Move to the next config.
                    if is_http_verb:
                        logger.info(
                            "  HTTP verb '%s' not in methods; skipping tools fallback "
                            "(verbs match methods only)",
                            method,
                        )
                        continue

                    # Check tools if method not found in methods
                    allowed_tools = normalize_name_list(server_config.get("tools"))
                    logger.debug(f"  Allowed tools for server '{server_name}': {allowed_tools}")

                    # Check if all tools are allowed (wildcard support)
                    has_wildcard_tools = has_wildcard(allowed_tools)

                    # For tools/call, check if the specific tool is allowed
                    if method == "tools/call" and tool_name:
                        logger.debug(
                            f"  Checking if tool '{tool_name}' is in allowed tools for tools/call..."
                        )
                        if tool_call_allowed(allowed_tools, tool_name):
                            logger.debug(f"  Tool '{tool_name}' found in allowed tools")
                            logger.debug(
                                f"scope '{scope}' allows access to {server_name}.{method} for tool {tool_name}"
                            )
                            logger.info(
                                f"Access granted: server='{server_name}' method='{method}' "
                                f"tool='{tool_name}'"
                            )
                            return True
                        else:
                            logger.debug(f"  Tool '{tool_name}' NOT found in allowed tools")
                    else:
                        # Backward compatibility: a scope may list a method name in
                        # its tools list. Only an explicitly named method counts.
                        # A wildcard tools list ("*" / "all") grants every TOOL for
                        # tools/call; it must not grant every METHOD, or the methods
                        # list stops restricting anything. HTTP verbs already skip
                        # this branch (above).
                        logger.debug(f"  Checking if method '{method}' is in allowed tools...")
                        # A body-less request (opening an HTTP+SSE stream) is
                        # authorized as its URL tail (mcp / sse / messages), which
                        # no methods list names. Wildcard-tool scopes allowed it
                        # through this branch before, so keep exactly that case.
                        transport_open = has_wildcard_tools and method in MCP_TRANSPORT_ENDPOINTS
                        if transport_open or method in allowed_tools:
                            logger.debug(f"  Method '{method}' found in allowed tools")
                            logger.debug(f"scope '{scope}' allows access to {server_name}.{method}")
                            logger.info(
                                f"Access granted: server='{server_name}' method='{method}' "
                                f"tool='{tool_name}'"
                            )
                            return True
                        else:
                            logger.debug(f"  Method '{method}' NOT found in allowed tools")
                else:
                    logger.debug("  Server name does not match")

        logger.info(f"Access denied: server='{server_name}' method='{method}' tool='{tool_name}'")
        return False

    except Exception as e:
        logger.error(f"Error validating server/tool access: {e}")
        logger.info(f"Access denied: server='{server_name}' method='{method}' tool='{tool_name}'")
        return False  # Deny access on error


async def _scopes_with_server_entry(
    server_name: str,
    user_scopes: list[str],
) -> list[str]:
    """Return the caller's scopes that carry a ``server_access`` entry for a server.

    Diagnostics only -- this never affects an authorization decision. It answers
    "did the scope lookup find anything at all for this server", which is what
    separates a configuration error (no entry in any scope, so every tool is
    filtered out) from a correctly empty allowlist (an entry exists but grants no
    tools). Those two are indistinguishable in the response: both produce a valid
    JSON-RPC result with an empty tools array.

    Uses the bulk lookup, so this costs one round-trip regardless of how many
    scopes the caller has. The per-tool checks in the caller already issue one
    lookup per scope per tool, so this is negligible next to them.

    Args:
        server_name: Registered server name (the scope key, no transport suffix).
        user_scopes: Scopes resolved for the caller.

    Returns:
        The matching scope names, in the order the caller's scopes were given.
        Empty when no scope carries an entry for this server. Never raises.
    """
    matched: list[str] = []
    # The whole body is guarded: the caller documents "never raises", and this
    # runs purely for a log line, so a lookup or shape surprise must never turn
    # a successful tools/list into a 500.
    try:
        scope_repo = get_scope_repository()
        scope_rules = await scope_repo.get_server_scopes_bulk(user_scopes)
        if not isinstance(scope_rules, dict):
            return []
        for scope in user_scopes:
            entries = scope_rules.get(scope)
            if not isinstance(entries, list):
                continue
            for server_config in entries:
                if not isinstance(server_config, dict):
                    continue
                if _server_names_match(server_config.get("server"), server_name):
                    matched.append(scope)
                    break
    except Exception as exc:
        logger.debug(f"_scopes_with_server_entry: scope lookup failed: {exc}")
        return []
    return matched


def _mark_filtered_list_private(
    result: dict,
) -> None:
    """Mark a per-user filtered tools/list result as not shareable.

    MCP 2026-07-28 lets a server say whether a shared cache may store a list
    (cacheScope "public") or not ("private"). The gateway filters tools/list by
    the caller's scopes and blocked tools, so whatever the upstream said, the
    filtered list belongs to this caller alone. Results without cacheScope
    (handshake-era servers) are left as they are.

    Args:
        result: The JSON-RPC result object, modified in place.
    """
    if "cacheScope" in result:
        result["cacheScope"] = "private"


async def filter_tools_list_response(
    server_name: str,
    user_scopes: list[str],
    tools_list: list[dict],
) -> list[dict]:
    """
    Filter an upstream tools/list result array down to the tools the
    caller is allowed to see.

    For each tool, delegates to validate_server_tool_access using method
    "tools/call" so the allowlist source of truth matches what actually
    happens when the tool is invoked. Admin / wildcard handling is
    inherited from validate_server_tool_access (server: "*" or "all", or
    tools: ["*"] / ["all"]).

    Args:
        server_name: The registered server name from the signed proxy token,
            not a URL-derived transport suffix (a registered name can end /mcp).
        user_scopes: Scopes resolved for the caller.
        tools_list: The raw tools array from the upstream JSON-RPC result.

    Returns:
        A new list containing only the tool dicts the caller is allowed
        to see. Malformed entries (non-dict, missing "name") are dropped
        silently. Never raises.
    """
    before_count = len(tools_list) if isinstance(tools_list, list) else 0
    kept: list[dict] = []

    if not isinstance(tools_list, list):
        logger.info(f"filter_tools_list_response: server={server_name} before=0 after=0")
        return kept

    for tool in tools_list:
        if not isinstance(tool, dict):
            continue
        tool_name = tool.get("name")
        if not tool_name or not isinstance(tool_name, str):
            continue
        try:
            allowed = await validate_server_tool_access(
                server_name,
                "tools/call",
                tool_name,
                user_scopes,
            )
        except Exception as exc:
            # Fail closed on unexpected errors; drop the tool silently.
            logger.error(
                f"filter_tools_list_response: validation error for "
                f"server={server_name} tool={tool_name}: {exc}"
            )
            continue
        if allowed:
            kept.append(tool)

    after_count = len(kept)

    # Which scope entry actually matched. Without this the before/after counts
    # alone cannot tell a correct filter from a scope-key mismatch (issue #1647).
    matched_scopes = await _scopes_with_server_entry(server_name, user_scopes)
    logger.info(
        f"filter_tools_list_response: server={server_name} "
        f"scopes_matched={matched_scopes} "
        f"before={before_count} after={after_count}"
    )

    # An empty result stays empty -- authorization always fails closed. But
    # "no scope entry exists for this server" is a configuration error, not an
    # empty allowlist, and the two are indistinguishable to the client: both
    # yield a valid JSON-RPC result with zero tools, so the connector looks
    # healthy and nothing surfaces to the user. Say so loudly instead.
    if before_count and not after_count and not matched_scopes:
        logger.error(
            f"filter_tools_list_response: server={server_name} has no server_access entry "
            f"in any of the caller's {len(user_scopes)} scope(s), so all {before_count} "
            f"upstream tools were filtered out. The client receives a healthy-looking "
            f"response with zero tools. This is a configuration error, not an empty "
            f"allowlist: add a server_access entry for '{server_name}' to the caller's "
            f"scope document, and check that it uses the registered server name without "
            f"a transport suffix (e.g. 'myserver', not 'myserver/mcp')."
        )

    return kept


def _is_sse_content_type(content_type: str) -> bool:
    """Whether a response is Server-Sent Events."""
    return "text/event-stream" in (content_type or "").lower()


def _should_filter_tools_list(
    filter_enabled: bool,
    incoming_method: str,
    status_code: int,
    content_type: str,
) -> bool:
    """Whether this upstream response's tool list must be filtered.

    SSE counts. Streamable-http upstreams answer tools/list with
    text/event-stream, and this gate used to require application/json, so for
    those servers the tool-level filter silently never ran and the unfiltered
    list was forwarded (true since #1026). Narrowing the content types here
    re-opens that hole, so this is asserted directly in the unit tests.
    """
    if not filter_enabled or incoming_method != "tools/list":
        return False
    if not 200 <= status_code < 300:
        return False
    lowered = (content_type or "").lower()
    return "application/json" in lowered or _is_sse_content_type(lowered)


async def _filter_sse_tools_list_body(
    body_text: str,
    server_name: str,
    user_scopes: list[str],
) -> str | None:
    """Filter the tools array carried inside an SSE tools/list response.

    Streamable-http upstreams answer tools/list with ``text/event-stream``
    ("event: message" then a "data:" line holding the JSON-RPC payload) rather
    than plain JSON. The filter used to require ``application/json``, so for
    those upstreams it never ran and the unfiltered tool list was forwarded.

    Rewrites each ``data:`` payload that carries ``result.tools`` and leaves the
    SSE framing byte-identical otherwise, so session semantics are unaffected.

    Args:
        body_text: The decoded SSE response body.
        server_name: Registered server name, transport suffix already stripped.
        user_scopes: The caller's scopes.

    Returns:
        The rewritten body, or None when a ``data:`` payload could not be parsed.
        None means the caller MUST fail closed: this is known to be a tools/list
        response, so forwarding a body we could not inspect would leak the very
        tools the filter exists to withhold.
    """
    out: list[str] = []
    filtered_any = False

    for line in body_text.split("\n"):
        stripped = line.lstrip()
        if not stripped.startswith("data:"):
            out.append(line)
            continue

        payload = stripped[len("data:") :].strip()
        if not payload:
            out.append(line)
            continue

        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            logger.error(
                f"_filter_sse_tools_list_body: server={server_name} could not parse an "
                f"SSE data payload ({exc}); failing closed rather than forwarding an "
                f"unfiltered tools list"
            )
            return None

        result = parsed.get("result") if isinstance(parsed, dict) else None
        if not (isinstance(result, dict) and isinstance(result.get("tools"), list)):
            out.append(line)
            continue

        result["tools"] = await filter_tools_list_response(
            server_name,
            user_scopes,
            result["tools"],
        )
        _mark_filtered_list_private(result)
        parsed["result"] = result
        filtered_any = True
        indent = line[: len(line) - len(stripped)]
        # Keep a CRLF upstream's "\r", which split("\n") leaves on the line.
        ending = "\r" if line.endswith("\r") else ""
        out.append(f"{indent}data: {json.dumps(parsed)}{ending}")

    if not filtered_any:
        # No tools array anywhere: an error result or a notification frame. There
        # is nothing to withhold, so forward it untouched.
        logger.debug(f"_filter_sse_tools_list_body: server={server_name} carried no tools array")
    return "\n".join(out)


def validate_scope_subset(user_scopes: list[str], requested_scopes: list[str]) -> bool:
    """
    Validate that requested scopes are a subset of user's current scopes.

    Args:
        user_scopes: List of scopes the user currently has
        requested_scopes: List of scopes being requested for the token

    Returns:
        True if requested scopes are valid (subset of user scopes), False otherwise
    """
    if not requested_scopes:
        return True  # Empty request is valid

    user_scope_set = set(user_scopes)
    requested_scope_set = set(requested_scopes)

    is_valid = requested_scope_set.issubset(user_scope_set)

    if not is_valid:
        invalid_scopes = requested_scope_set - user_scope_set
        logger.warning(f"Invalid scopes requested: {invalid_scopes}")

    return is_valid


def check_rate_limit(username: str) -> bool:
    """
    Check if user has exceeded token generation rate limit.

    Args:
        username: Username to check

    Returns:
        True if under rate limit, False if exceeded
    """
    current_time = int(time.time())
    current_hour = current_time // 3600

    # Clean up old entries (older than 1 hour)
    keys_to_remove = []
    for key in user_token_generation_counts.keys():
        stored_hour = int(key.split(":")[1])
        if current_hour - stored_hour > 1:
            keys_to_remove.append(key)

    for key in keys_to_remove:
        del user_token_generation_counts[key]

    # Check current hour count
    rate_key = f"{username}:{current_hour}"
    current_count = user_token_generation_counts.get(rate_key, 0)

    if current_count >= MAX_TOKENS_PER_USER_PER_HOUR:
        logger.warning(
            f"Rate limit exceeded for user {hash_username(username)}: {current_count} tokens this hour"
        )
        return False

    # Increment counter
    user_token_generation_counts[rate_key] = current_count + 1
    return True


# The auth-path flush task, held so the lifespan can cancel it on shutdown and so
# the loop is not garbage-collected mid-flight.
_auth_path_flush_task: asyncio.Task | None = None
# OBO exchanged-token cache; built in the lifespan only when
# EGRESS_OBO_CACHE_ENABLED is true. None -> the OBO hop runs the stateless
# obo_exchange (cache off, init failure, or a test harness without the lifespan).
_obo_cache = None


def _build_obo_cache():
    """Build the OBO token cache when enabled; None when off or on any init error.

    Construction never crashes startup: an error leaves the OBO hop stateless.
    """
    if not settings.egress_obo_cache_enabled:
        return None
    try:
        try:
            from obo_token_cache import OboTokenCache
        except ImportError:
            from auth_server.obo_token_cache import OboTokenCache
        from registry.egress_auth.factory import get_egress_lease_manager
        from registry.egress_auth.service import _InProcessLeaseManager
        from registry.secrets.factory import get_secret_store

        lease_mgr = get_egress_lease_manager()
        if isinstance(lease_mgr, _InProcessLeaseManager):
            logger.warning(
                "OBO token cache: cross-replica lease manager unavailable; "
                "single-flight is per-replica only (a cold-miss herd across "
                "auth-server replicas may issue one exchange per replica)."
            )
        cache = OboTokenCache(
            store=get_secret_store(),
            lease_manager=lease_mgr,
            max_ttl_s=settings.egress_obo_cache_max_ttl_seconds,
            skew_s=settings.egress_obo_cache_expiry_skew_seconds,
        )
    except Exception as exc:
        logger.error(
            "OBO token cache init failed (%s); OBO exchange runs stateless", exc, exc_info=True
        )
        return None
    logger.info(
        "OBO token cache ENABLED (max_ttl=%ss, skew=%ss)",
        settings.egress_obo_cache_max_ttl_seconds,
        settings.egress_obo_cache_expiry_skew_seconds,
    )
    return cache


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for FastAPI application."""
    # Log OTel SDK + metrics emission state (issue #1122)
    _log_otel_state()

    # Materialize the counter series so dashboards and alerts bind at deploy
    # rather than at first failure (issue #1735).
    zero_init_metrics()

    # Carry the per-auth-path request counts to the registry's telemetry
    # heartbeat. Started here, not via @app.on_event: Starlette ignores on_event
    # once a lifespan is provided.
    global _auth_path_flush_task
    _auth_path_flush_task = asyncio.create_task(auth_path_flush_loop())

    # Startup: Load scopes configuration
    global SCOPES_CONFIG
    try:
        SCOPES_CONFIG = await reload_scopes_config()
        _log_scopes_loaded(SCOPES_CONFIG)
    except Exception as e:
        logger.error(f"Failed to load scopes configuration on startup: {e}", exc_info=True)
        # Fall back to empty config
        SCOPES_CONFIG = {"group_mappings": {}}

    # Surface the redirect-validation posture once at startup so operators can
    # tell whether the hardened exact-match allowlist is active (PR #1475).
    if _get_allowed_redirect_uris():
        logger.info("OAuth redirect validation: exact-match allowlist active")
    else:
        logger.info(
            "OAUTH2_ALLOWED_REDIRECT_URIS not set; using legacy cookie-domain "
            "redirect validation. Configure the allowlist for the hardened posture."
        )

    # Resolve forward-proxy egress configuration now (issue #1832), so a bad
    # EGRESS_FORWARD_PROXY_CA_BUNDLE path fails the process here rather than
    # surfacing as a certificate error on the first proxied runtime hop. The
    # auth-server needs this as much as the registry: the egress-credential-
    # injected tool call and the OBO token exchange both run here.
    from registry.utils.url_guard import validate_forward_proxy_config

    validate_forward_proxy_config()

    # Build multi-key static token map (Issue #779).
    # Runs after scopes are loaded so map_groups_to_scopes can resolve groups.
    await _build_static_token_map()

    # Run the legacy-scope audit. This used to be registered via the
    # deprecated @app.on_event("startup") API, but FastAPI/Starlette never
    # invokes on_event handlers once a custom `lifespan` is passed to
    # FastAPI() (as above) -- it was silently dead code, so this audit never
    # actually ran on boot.
    try:
        await _audit_legacy_scopes_on_startup()
    except Exception as exc:
        logger.error(f"Legacy scope audit errored during startup: {exc}", exc_info=True)

    # Prime the MCP/token-mint audit logger at startup so the durable-sink
    # guard runs at boot. Without this the guard would only fire lazily on the
    # first audited request; priming here makes the auth-server refuse to start
    # (NonDurableAuditError) when audit logging is enabled but no durable sink is
    # available, matching the registry process's fail-closed startup behavior.
    get_mcp_logger()
    # Set the generic-proxy feature latch (egress self-check). MUST run in the
    # lifespan, NOT via @app.on_event("startup"): Starlette ignores on_event
    # handlers when a lifespan handler is provided, so an on_event hook would
    # never run and the latch would stay None -> the /proxy/ hop fail-closes to
    # 503 even with the feature flag on. Never raises (fail-closed on error).
    try:
        await initialize_generic_proxy_feature()
    except Exception as e:
        logger.error("Generic-proxy feature init failed during startup (%s)", type(e).__name__)

    # Build the optional OBO exchanged-token cache (None when off or on error).
    global _obo_cache
    _obo_cache = _build_obo_cache()

    yield

    # Shutdown: close the pooled egress HTTP clients (built lazily on first use).
    try:
        from registry.utils.url_guard import aclose_shared_clients

        await aclose_shared_clients()
    except Exception as e:  # noqa: BLE001 - best-effort teardown
        logger.error(f"Error closing pooled egress clients: {e}", exc_info=True)
    logger.info("Shutting down auth server")
    # Drop the OBO cache with the app: it holds the SecretStore/lease-manager
    # handles, and a stale instance must not outlive the lifespan that built it.
    _obo_cache = None

    # Stop the periodic flush, then flush once more: a graceful stop would
    # otherwise drop whatever accumulated since the last tick.
    if _auth_path_flush_task is not None:
        _auth_path_flush_task.cancel()
        try:
            await _auth_path_flush_task
        except asyncio.CancelledError:
            pass
    await auth_path_flush_once()


# Create FastAPI app
app = FastAPI(
    title="Simplified Auth Server",
    description="Authentication server for validating JWT tokens against Amazon Cognito with header-based configuration",
    version="0.1.0",
    lifespan=lifespan,
    root_path=ROOT_PATH,
)

# Issue #1122: programmatic FastAPI auto-instrumentation (HTTP semantic
# conventions). See registry/main.py for the full rationale. Skipped when
# the opentelemetry-instrument wrapper has already instrumented the app to
# avoid the "already instrumented" warning and any double-instrumentation
# side effects observed on ECS.
try:
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    if getattr(app, "_is_instrumented_by_opentelemetry", False):
        logger.info(
            "FastAPI already instrumented by opentelemetry-instrument; skipping programmatic instrument_app"
        )
    else:
        FastAPIInstrumentor.instrument_app(app)
        logger.info("Programmatic FastAPI auto-instrumentation enabled (issue #1122)")
except ImportError:
    logger.debug("opentelemetry-instrumentation-fastapi not installed; HTTP auto-metrics disabled")
except Exception as exc:
    logger.warning("FastAPI auto-instrumentation failed: %s", exc)


# Router for service-to-service /internal/* endpoints.
#
# Every route registered on this router inherits the
# ``validate_internal_auth`` dependency, so no /internal/* handler can
# accidentally ship without the internal-JWT gate — a new handler just
# needs ``@internal_router.post("/foo")`` and the signed-Bearer check
# is already in place before the handler body runs.
#
# Individual handlers additionally declare ``caller: str = Depends(
# validate_internal_auth)`` so (a) the caller identity is available for
# audit logging and (b) the Authorization header shows up in OpenAPI.
# The dependency is cached per-request by FastAPI, so declaring it
# twice (router-level gate + handler-level injection) does not
# re-validate the JWT.
internal_router = APIRouter(
    prefix="/internal",
    dependencies=[Depends(validate_internal_auth)],
)


# Add metrics collection middleware
add_auth_metrics_middleware(app)


class TokenValidationResponse(BaseModel):
    """Response model for token validation"""

    valid: bool
    scopes: list[str] = []
    error: str | None = None
    method: str | None = None
    client_id: str | None = None
    username: str | None = None


# Resource-binding enforcement helpers. Single source of truth
# lives in ``registry.auth.resource_binding``; both the registry's pre-mint
# check and the auth-server's /validate guard call the same functions so
# they can never disagree on what is blocked or how a URL classifies.
from registry.auth.resource_binding import (
    INVALID_VERSION_SENTINEL,
    RESOURCE_ID_CLAIM,
    RESOURCE_TYPE_CLAIM,
    RESOURCE_TYPES,
    TOKEN_KIND_CLAIM,
    ResourceType,
    TokenKind,
    check_resource_token_allowed,
    classify_request_url,
    is_resource_token_introspection_path,
    normalize_request_path,
    normalize_resource_id,
)

# String identifier used in ``validation_result['method']`` for tokens
# minted and verified by this server (as opposed to external IdP tokens
# like Cognito/Keycloak). Used by the resource-binding enforcement block
# to scope the legacy-token deprecation warning to our own tokens only.
# Centralized so a future rename of the value cannot silently break the
# warning gating.
AUTH_METHOD_SELF_SIGNED: str = "self_signed"  # nosec B105 - identifier, not a credential


class ResourceBinding(BaseModel):
    """Identifies a single resource that a JWT should be bound to.

    A resource-bound token is scoped to exactly one (type, id) pair. The auth
    server refuses to mint a binding for a resource the user cannot access,
    and the edge guards refuse requests where the token's binding does not
    match the resource being accessed.
    """

    type: ResourceType = Field(
        ..., description="Resource type. One of: " + ", ".join(RESOURCE_TYPES)
    )
    # StrictStr refuses non-string input (int, bool, list) rather than
    # Pydantic v2's default lax coercion, which would silently turn
    # ``{"id": 123}`` into ``"123"``. Resource ids are compared
    # byte-for-byte against URL paths at the edge; a coerced numeric id
    # would silently mint a token nobody can actually use.
    id: StrictStr = Field(..., min_length=1, description="Resource identifier (path or slug)")

    @field_validator("id")
    @classmethod
    def _normalize_id(cls, v: str, info: ValidationInfo) -> str:
        # Reject path traversal, URL-encoded payloads, and control
        # characters (null byte, CR, LF, tabs, etc.) before any
        # normalization. Control characters in particular can cause
        # truncation in C-backed URL parsers downstream and should never
        # appear in a legitimate resource id.
        if ".." in v or "%" in v:
            raise ValueError("Resource id must not contain '..' or percent-encoded characters")
        if any(ord(c) < 0x20 or ord(c) == 0x7F for c in v):
            raise ValueError("Resource id must not contain control characters")
        stripped = v.strip()
        if not stripped:
            raise ValueError("Resource id cannot be empty")
        # The skill API uses /api/skills/<slug>, while persisted skill ids are
        # /skills/<slug>. Both accepted request forms must mint the same claim.
        normalized = normalize_resource_id(stripped)
        if info.data.get("type") == ResourceType.SKILL and not normalized.startswith("skills/"):
            normalized = f"skills/{normalized}"
        return normalized


class GenerateTokenRequest(BaseModel):
    """Request model for token generation"""

    user_context: dict[str, Any]
    requested_scopes: list[str] = []
    expires_in_hours: int = DEFAULT_TOKEN_LIFETIME_HOURS
    description: str | None = None
    resource: ResourceBinding | None = None
    correlation_id: str | None = None


class GenerateTokenResponse(BaseModel):
    """Response model for token generation"""

    access_token: str
    refresh_token: str | None = None
    token_type: str = "Bearer"  # nosec B105 - OAuth2 standard token type per RFC 6750
    expires_in: int
    refresh_expires_in: int | None = None
    scope: str
    issued_at: int
    description: str | None = None


class SimplifiedCognitoValidator:
    """
    Simplified Cognito token validator that doesn't rely on environment variables
    """

    def __init__(self, region: str = "us-east-1"):
        """
        Initialize with minimal configuration

        Args:
            region: Default AWS region
        """
        self.default_region = region
        self._cognito_clients: dict[str, Any] = {}  # Cache boto3 clients by region
        self._jwks_cache: dict[str, Any] = {}  # Cache JWKS by user pool

    def _get_cognito_client(self, region: str):
        """Get or create boto3 cognito client for region"""
        if region not in self._cognito_clients:
            self._cognito_clients[region] = boto3.client("cognito-idp", region_name=region)
        return self._cognito_clients[region]

    def _get_jwks(self, user_pool_id: str, region: str) -> dict:
        """
        Get JSON Web Key Set (JWKS) from Cognito with caching
        """
        cache_key = f"{region}:{user_pool_id}"

        if cache_key not in self._jwks_cache:
            try:
                issuer = f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"
                jwks_url = f"{issuer}/.well-known/jwks.json"

                response = requests.get(jwks_url, timeout=10)
                response.raise_for_status()
                jwks = response.json()

                self._jwks_cache[cache_key] = jwks
                logger.debug(
                    f"Retrieved JWKS for {cache_key} with {len(jwks.get('keys', []))} keys"
                )

            except Exception as e:
                logger.error(f"Failed to retrieve JWKS from {jwks_url}: {e}")
                raise ValueError(f"Cannot retrieve JWKS: {e}")

        return self._jwks_cache[cache_key]

    def validate_jwt_token(
        self, access_token: str, user_pool_id: str, client_id: str, region: str = None
    ) -> dict:
        """
        Validate JWT access token

        Args:
            access_token: The bearer token to validate
            user_pool_id: Cognito User Pool ID
            client_id: Expected client ID
            region: AWS region (uses default if not provided)

        Returns:
            Dict containing token claims if valid

        Raises:
            ValueError: If token is invalid
        """
        if not region:
            region = self.default_region

        try:
            # Decode header to get key ID
            unverified_header = jwt.get_unverified_header(access_token)
            kid = unverified_header.get("kid")

            if not kid:
                raise ValueError("Token missing 'kid' in header")

            # Get JWKS and find matching key
            jwks = self._get_jwks(user_pool_id, region)
            signing_key: Any = None

            for key in jwks.get("keys", []):
                if key.get("kid") == kid:
                    # Handle different versions of PyJWT
                    try:
                        # For newer versions of PyJWT
                        from jwt.algorithms import RSAAlgorithm

                        signing_key = RSAAlgorithm.from_jwk(key)
                    except (ImportError, AttributeError):
                        try:
                            # For older versions of PyJWT
                            from jwt.algorithms import get_default_algorithms

                            algorithms = get_default_algorithms()
                            signing_key = algorithms["RS256"].from_jwk(key)
                        except (ImportError, AttributeError):
                            # For PyJWT 2.0.0+ (from_jwk exists at runtime; stubs lag)
                            signing_key = PyJWK.from_jwk(json.dumps(key)).key  # type: ignore[attr-defined]
                    break

            if not signing_key:
                raise ValueError(f"No matching key found for kid: {kid}")

            # Set up issuer for validation
            issuer = f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"

            # Validate and decode token
            claims = jwt.decode(
                access_token,
                signing_key,
                algorithms=["RS256"],
                issuer=issuer,
                options={
                    "verify_aud": False,  # M2M tokens might not have audience
                    "verify_exp": True,  # Always check expiration
                    "verify_iat": True,  # Check issued at time
                },
            )

            # Additional validations
            token_use = claims.get("token_use")
            if token_use not in ["access", "id"]:  # Allow both access and id tokens
                raise ValueError(f"Invalid token_use: {token_use}")

            # For M2M tokens, check client_id
            token_client_id = claims.get("client_id")
            if token_client_id and token_client_id != client_id:
                logger.warning("Token issued for different client than expected")
                # Don't fail immediately - could be user token with different structure

            logger.info("Successfully validated JWT token for client/user")
            return claims

        except jwt.ExpiredSignatureError:
            error_msg = "Token has expired"
            logger.warning(error_msg)
            raise ValueError(error_msg)
        except jwt.InvalidTokenError as e:
            error_msg = f"Invalid token: {e}"
            logger.warning(error_msg)
            raise ValueError(error_msg)
        except Exception as e:
            error_msg = f"JWT validation error: {e}"
            logger.error(error_msg)
            raise ValueError(f"Token validation failed: {e}")

    def validate_with_boto3(self, access_token: str, region: str = None) -> dict:
        """
        Validate token using boto3 GetUser API (works for user tokens)

        Args:
            access_token: The bearer token to validate
            region: AWS region

        Returns:
            Dict containing user information if valid

        Raises:
            ValueError: If token is invalid
        """
        if not region:
            region = self.default_region

        try:
            cognito_client = self._get_cognito_client(region)
            response = cognito_client.get_user(AccessToken=access_token)

            # Extract user attributes
            user_attributes = {}
            for attr in response.get("UserAttributes", []):
                user_attributes[attr["Name"]] = attr["Value"]

            result = {
                "username": response.get("Username"),
                "user_attributes": user_attributes,
                "user_status": response.get("UserStatus"),
                "token_use": "access",  # boto3 method implies access token
                "auth_method": "boto3",
            }

            logger.info(
                f"Successfully validated token via boto3 for user {hash_username(result['username'])}"
            )
            return result

        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            error_message = e.response["Error"]["Message"]

            if error_code == "NotAuthorizedException":
                error_msg = "Invalid or expired access token"
                logger.warning(f"Cognito error {error_code}: {error_message}")
                raise ValueError(error_msg)
            elif error_code == "UserNotFoundException":
                error_msg = "User not found"
                logger.warning(f"Cognito error {error_code}: {error_message}")
                raise ValueError(error_msg)
            else:
                logger.error(f"Cognito error {error_code}: {error_message}")
                raise ValueError(f"Token validation failed: {error_message}")

        except Exception as e:
            logger.error(f"Boto3 validation error: {e}")
            raise ValueError(f"Token validation failed: {e}")

    def validate_self_signed_token(self, access_token: str) -> dict:
        """
        Validate self-signed JWT token generated by this auth server.

        Args:
            access_token: The JWT token to validate

        Returns:
            Dict containing validation results

        Raises:
            ValueError: If token is invalid
        """
        try:
            # Decode and validate JWT using shared SECRET_KEY
            claims = jwt.decode(
                access_token,
                SECRET_KEY,
                algorithms=["HS256"],
                issuer=JWT_ISSUER,
                audience=_USER_JWT_AUDIENCE,
                options={
                    "verify_exp": True,
                    "verify_iat": True,
                    "verify_iss": True,
                    "verify_aud": True,
                },
                leeway=30,  # 30 second leeway for clock skew
            )

            # Validate token_use
            token_use = claims.get("token_use")
            if token_use != "access":  # nosec B105 - OAuth2 token type validation per RFC 6749, not a password
                raise ValueError(f"Invalid token_use: {token_use}")

            # Extract scopes from space-separated string
            scope_string = claims.get("scope", "")
            scopes = scope_string.split() if scope_string else []

            # Extract groups from claims (fail closed on a non-array claim).
            groups = normalize_groups_claim(claims.get("groups"), source="self-signed groups")

            logger.info(
                f"Successfully validated self-signed token for user: {claims.get('sub')}, "
                f"groups: {groups}"
            )

            return {
                "valid": True,
                "method": AUTH_METHOD_SELF_SIGNED,
                "data": claims,
                "client_id": claims.get("client_id", "user-generated"),
                "username": claims.get("sub", ""),
                "expires_at": claims.get("exp"),
                "scopes": scopes,
                "groups": groups,
                "token_type": "user_generated",
            }

        except jwt.ExpiredSignatureError:
            error_msg = "Self-signed token has expired"
            logger.warning(error_msg)
            raise ValueError(error_msg)
        except jwt.InvalidTokenError as e:
            error_msg = f"Invalid self-signed token: {e}"
            logger.warning(error_msg)
            raise ValueError(error_msg)
        except Exception as e:
            error_msg = f"Self-signed token validation error: {e}"
            logger.error(error_msg)
            raise ValueError(f"Self-signed token validation failed: {e}")

    def validate_token(
        self, access_token: str, user_pool_id: str, client_id: str, region: str = None
    ) -> dict:
        """
        Comprehensive token validation with fallback methods.
        Now supports both Cognito tokens and self-signed tokens.

        Args:
            access_token: The bearer token to validate
            user_pool_id: Cognito User Pool ID
            client_id: Expected client ID
            region: AWS region

        Returns:
            Dict containing validation results and token information. On the
            Cognito branches (``method`` ``jwt`` or ``boto3``) the top-level
            ``sub`` is the account's immutable Cognito ``sub``: the token claim,
            or the GetUser ``sub`` attribute. The login callback stores it as the
            session subject and the egress vault keys on it; ``username`` is the
            Cognito username, which Cognito frees for reuse when the user is
            deleted, so it must never stand in for ``sub``.

        Raises:
            ValueError: If every method fails, including when JWT verification
                fails and the boto3 GetUser response has no non-empty ``sub``
                attribute.
        """
        if not region:
            region = self.default_region

        # First try self-signed token validation (faster)
        try:
            # Quick check if it might be our token by attempting to decode without verification
            unverified_claims = jwt.decode(access_token, options={"verify_signature": False})
            if unverified_claims.get("iss") == JWT_ISSUER:
                logger.debug("Token appears to be self-signed, validating...")
                return self.validate_self_signed_token(access_token)
        except Exception as e:
            # Not our token or malformed, continue to Cognito validation
            logger.debug(f"Token is not self-signed or malformed, falling back to Cognito: {e}")

        # Try JWT validation with Cognito
        try:
            jwt_claims = self.validate_jwt_token(access_token, user_pool_id, client_id, region)

            # Extract scopes and other info
            scopes: list[str] = []
            if "scope" in jwt_claims:
                scopes = jwt_claims["scope"].split() if jwt_claims["scope"] else []

            return {
                "valid": True,
                "method": "jwt",
                "data": jwt_claims,
                "client_id": jwt_claims.get("client_id") or "",
                "sub": jwt_claims.get("sub") or "",
                "username": jwt_claims.get("cognito:username") or jwt_claims.get("username") or "",
                "expires_at": jwt_claims.get("exp"),
                "scopes": scopes,
                "groups": normalize_groups_claim(
                    jwt_claims.get("cognito:groups"), source="cognito jwt groups"
                ),
            }

        except ValueError as jwt_error:
            logger.debug(f"JWT validation failed: {jwt_error}, trying boto3")

            # Try boto3 validation as fallback
            try:
                boto3_data = self.validate_with_boto3(access_token, region)
                user_attributes = boto3_data.get("user_attributes", {})
                cognito_sub = user_attributes.get("sub")
                if not isinstance(cognito_sub, str) or not cognito_sub:
                    # The sub is the egress vault key; the username Cognito
                    # returns beside it is reusable after a delete. Refuse
                    # rather than return a result that keys on the username.
                    raise ValueError("GetUser response has no 'sub' attribute")

                return {
                    "valid": True,
                    "method": "boto3",
                    "data": boto3_data,
                    "client_id": "",  # boto3 method doesn't provide client_id
                    "username": boto3_data.get("username") or "",
                    "sub": cognito_sub,
                    "user_attributes": user_attributes,
                    "scopes": [],  # boto3 method doesn't provide scopes
                    "groups": [],
                }

            except ValueError as boto3_error:
                logger.debug(f"Boto3 validation failed: {boto3_error}")
                raise ValueError(
                    f"All validation methods failed. JWT: {jwt_error}, Boto3: {boto3_error}"
                )


# Create global validator instance
validator = SimplifiedCognitoValidator()


def _is_registry_api_request(
    original_url: str,
) -> bool:
    """Check if the request is for the Registry API (vs MCP Gateway).

    Registry API requests include:
    - /api/* - Core registry operations
    - /v0.1/* - Anthropic registry API and A2A agent API

    Args:
        original_url: The X-Original-URL header value from nginx.

    Returns:
        True if this is a registry API request, False if MCP gateway request.
    """
    if not original_url:
        return False
    path = _canonical_request_path(original_url)
    return any(path.startswith(pattern) for pattern in REGISTRY_API_PATTERNS)


def _get_a2a_agent_path(
    original_url: str | None,
) -> str | None:
    """Return the agent path for an A2A reverse-proxy request, or None.

    Recognizes URLs of the form ``{root}/agent/{agent_path}/...``
    and returns the agent path with a leading slash (e.g. "/flight-booking-agent"),
    matching the agent's registered path and the ``invoke_agent`` scope
    resources. Agent paths may be multi-segment (e.g. "/lob1/travel"); the trailing
    agent-card discovery suffix is stripped so the card and JSON-RPC requests
    resolve to the same agent path. Returns None for any non-agent request so the
    caller falls back to MCP handling. The URL is read in the form nginx routed
    on (see ``_canonical_request_path``).

    Args:
        original_url: The X-Original-URL header value from nginx.

    Returns:
        The agent path (leading slash, one or more segments) or None.
    """
    if not original_url:
        return None

    path = _canonical_request_path(original_url).strip("/")

    registry_prefix = REGISTRY_ROOT_PATH.strip("/")
    if registry_prefix and (path == registry_prefix or path.startswith(f"{registry_prefix}/")):
        path = path[len(registry_prefix) :].lstrip("/")

    parts = path.split("/") if path else []
    if len(parts) < 2 or parts[0] != "agent":
        return None

    agent_segments = parts[1:]
    # Drop the agent-card discovery suffix so /agent/x/.well-known/agent-card.json
    # and /agent/x/ both resolve to the same agent path.
    if agent_segments[-2:] == [".well-known", "agent-card.json"]:
        agent_segments = agent_segments[:-2]

    if not agent_segments or not all(agent_segments):
        return None

    return "/" + "/".join(agent_segments)


# A registered agent path as nginx_service renders it into X-Registered-Agent-Path:
# a leading slash, then one or more segments of the characters
# _NGINX_AGENT_PATH_SAFE allows. A "." or ".." segment is excluded separately,
# since nginx never selects a location containing one.
_REGISTERED_AGENT_PATH = re.compile(r"(?:/[A-Za-z0-9._-]+)+")


def _resolve_a2a_agent_path(
    original_url: str | None,
    nginx_agent_path: str,
    nginx_mcp_route: bool = False,
) -> str | None:
    """Return the agent a request must be authorized to invoke, or None.

    When nginx selected a generated agent location, it says so in
    ``X-Registered-Agent-Path`` (read only with the agent binding marker; see
    ``_nginx_registration``). The caller then needs ``invoke_agent`` on that
    agent, including for a sub-path of its route (``/agent/x/v1/message:send``),
    which nginx sends to the same backend. The canonical URL is also expected to
    lie inside ``{root}/agent/{path}/``; a request outside it gets a 403. This
    keeps the authorized agent and the agent nginx sends the request to the same.

    When nginx instead asserted an MCP registration (a direct or virtual MCP
    location), the request is handled as an MCP call, even if its path starts
    with ``/agent/``: an MCP server can be registered under that prefix, and
    its requests get the MCP scope check.

    With neither assertion (an nginx template that predates the agent header,
    or a location that asserts nothing) the agent comes from the canonical URL.

    Args:
        original_url: The X-Original-URL header value from nginx.
        nginx_agent_path: The trusted ``X-Registered-Agent-Path`` value, or
            ``""`` when nginx did not assert an agent route.
        nginx_mcp_route: True when nginx asserted a trusted MCP registration
            (``X-Registered-Server-Path`` or ``X-Registered-Route-Mode``).

    Returns:
        The agent path (leading slash) to authorize, or None for a non-agent
        request.

    Raises:
        HTTPException: 403 when nginx asserted an agent route and the asserted
            path is malformed, the URL does not lie inside that route, or nginx
            also asserted an MCP registration.
    """
    if not nginx_agent_path:
        return None if nginx_mcp_route else _get_a2a_agent_path(original_url)

    route = f"{REGISTRY_ROOT_PATH.rstrip('/')}/agent{nginx_agent_path}/"
    path = _canonical_request_path(original_url)
    if (
        not original_url
        or nginx_mcp_route
        or not _REGISTERED_AGENT_PATH.fullmatch(nginx_agent_path)
        or any(segment in (".", "..") for segment in nginx_agent_path.split("/"))
        or not path.startswith(route)
    ):
        logger.warning(
            "A2A request path is outside the route of agent %s that nginx selected",
            nginx_agent_path,
        )
        raise HTTPException(
            status_code=403,
            detail="Request path does not match the agent route",
            headers={"Connection": "close"},
        )
    return nginx_agent_path


# Admin scope/group markers that grant A2A invoke regardless of scope-doc shape.
# Backwards compatibility: scope docs seeded before the {agent, actions} schema
# (#1434) use the legacy nested {"agents": {"actions": [...]}} shape, which has no
# invoke_agent action at all, so an admin on such a doc would otherwise be denied
# invoke. Admins are allowed via these markers so operators need not re-seed their
# group definitions. Non-admins on the legacy shape must use the new
# {agent, actions} rule (or re-seed). Keyed only on the admin markers -- never on a
# broad server grant -- so an MCP server scope never gates agent invoke. The set
# matches the registry's own admin determination (registry/auth/dependencies.py
# _user_is_admin): both the "mcp-registry-admin" scope and the "registry-admins"
# bootstrap group/scope count as admin. Sourced from the shared single source of
# truth so this cannot drift from the other layers that gate on admin groups.
from registry.auth.privileged_constants import ADMIN_GROUP_MARKERS as _A2A_ADMIN_MARKERS


async def validate_a2a_agent_access(
    agent_path: str,
    user_scopes: list[str],
    user_groups: list[str] | None = None,
) -> bool:
    """Check per-agent A2A invocation access against structured agent scopes.

    Enforced at the ``/validate`` auth subrequest: it answers "may this caller
    invoke this agent?". Mirrors :func:`validate_server_tool_access` and uses the
    same rule shape as a server rule: each ``server_access`` entry is a per-agent
    dict ``{"agent": "<path or *>", "actions": [...]}`` -- ``agent`` is the
    identifier (like ``server``) and ``actions`` are its siblings (like
    ``methods``). A caller may invoke the agent if any of their scopes has a rule
    whose ``agent`` matches (exact path, or ``*``/``all`` wildcard) and whose
    ``actions`` include ``invoke_agent`` (or the ``all``/``*`` wildcard).

    Backwards compatibility: an admin (see ``_A2A_ADMIN_MARKERS``) is always
    allowed, so a deployment whose admin scope doc still uses the legacy nested
    ``{"agents": {...}}`` shape (which predates ``invoke_agent``) keeps working
    without re-seeding.

    Args:
        agent_path: Agent path with leading slash (e.g. "/travel").
        user_scopes: Scope names resolved for the caller (from group mappings).
        user_groups: IdP group names for the caller, used only for the admin
            marker check (some deployments carry the admin marker as a group).

    Returns:
        True if any scope grants ``invoke_agent`` on this agent, else False.
    """
    # Admin bypass (legacy-schema backwards compatibility -- see _A2A_ADMIN_MARKERS).
    markers = set(user_scopes or []) | set(user_groups or [])
    if markers & _A2A_ADMIN_MARKERS:
        logger.info(f"A2A invoke allowed for admin caller to agent {agent_path}")
        return True

    if not user_scopes:
        return False

    scope_repo = get_scope_repository()
    # Single round-trip for all caller scopes (this runs on the /validate auth
    # subrequest hot path); get_server_scopes_bulk uses an $in query rather than
    # one find_one per scope.
    try:
        scope_rules = await scope_repo.get_server_scopes_bulk(user_scopes)
    except Exception as exc:
        # Log the scope COUNT, not the scope list: the user's scopes are the
        # caller's full authorization policy and must not land in logs.
        logger.warning(f"A2A access: failed to resolve {len(user_scopes)} scope(s): {exc}")
        return False

    for scope_config in scope_rules.values():
        if not scope_config:
            continue

        for entry in scope_config:
            rule_agent = entry.get("agent")
            if not isinstance(rule_agent, str):
                continue
            # Agent identifier match: exact path, or a wildcard covering any agent.
            if rule_agent not in ("*", "all") and rule_agent != agent_path:
                continue
            actions = entry.get("actions", [])
            if not isinstance(actions, list):
                continue
            if "invoke_agent" in actions or "all" in actions or "*" in actions:
                return True
    return False


def _check_registry_static_token(
    bearer_token: str,
) -> dict | None:
    """Return the identity payload if the bearer matches a configured static
    key, else None.

    Each pair-wise comparison uses hmac.compare_digest so individual
    comparisons are constant-time. We iterate all configured entries without
    early return as belt-and-braces so total comparison time is independent
    of which entry (if any) matched. With small N this matters less than the
    per-comparison guarantee, but costs almost nothing.

    For the legacy REGISTRY_API_TOKEN entry (map key "legacy"), the returned
    username and client_id are overridden to "network-user" /
    "network-trusted" to preserve back-compat with pre-#779 audit log
    consumers.

    See issue #779.
    """
    bearer_bytes = bearer_token.encode("utf-8")
    matched_entry: dict | None = None
    matched_name: str | None = None

    for name, entry in _STATIC_TOKEN_MAP.items():
        if hmac.compare_digest(bearer_bytes, entry["key_bytes"]):
            if matched_entry is None:
                matched_entry = entry
                matched_name = name

    if matched_entry is None:
        return None

    username = matched_entry.get("username_override", matched_name)
    client_id = matched_entry.get("client_id_override", matched_name)

    return {
        "username": username,
        "client_id": client_id,
        "groups": list(matched_entry["groups"]),
        "scopes": list(matched_entry["scopes"]),
    }


def _is_federation_api_request(
    original_url: str,
) -> bool:
    """Check if the request is for federation or peer management APIs.

    Args:
        original_url: The X-Original-URL header value from nginx.

    Returns:
        True if this is a federation/peer API request.
    """
    if not original_url:
        return False
    path = _canonical_request_path(original_url)
    return any(path.startswith(pattern) for pattern in FEDERATION_API_PATTERNS)


def _server_advertises_per_server_prm() -> bool:
    """Whether the registry advertises a per-server PRM for the server being accessed.

    Mirrors the registry's ``server_needs_per_server_prm`` predicate on the
    audience-acceptance side, WITHOUT needing the server's ``egress_auth_mode``
    (which auth_server does not have in the validate path). The registry emits a
    per-server, connection-URL-resource PRM when:

    - the provider is Entra -- for EVERY server (issue #990): the bare-origin
      gateway-wide PRM is unmatchable to an Entra App ID URI, so plain servers
      also get a per-server resource. This holds regardless of egress being on.
    - OR egress auth is enabled -- covering ``obo_exchange`` (any provider but
      the generic ``oidc`` one, which accepts only the gateway-wide audience)
      and the ``oauth_user`` 3LO ingress leg, whose ingress tokens are
      audienced to the per-server resource.
    - OR ``PER_SERVER_PRM_ALL_PROVIDERS`` is on -- the registry then advertises a
      per-server PRM for every enabled server on every provider, so a client may
      obtain a token audienced to the per-server resource on any IdP that honors
      the RFC 8707 ``resource`` parameter. The registry and the auth server read
      the same setting, so set it on both.

    When true, the per-server resource URL is a legitimate ingress ``aud`` for
    THIS request's path and must be accepted at ``/validate``; otherwise the
    client completes discovery + token exchange against the per-server resource
    and is then rejected here (the egress-off Entra plain-server 401). The
    accepted audience is path-bound (built from this request's path below), so
    accepting it cannot widen access to a different server.
    """
    # `entra_forces_per_server_prm` is the shared source of truth mirrored by the
    # registry's `server_needs_per_server_prm` (keep the two in sync).
    from registry.auth.oauth_metadata import (
        entra_forces_per_server_prm,
        provider_uses_gateway_wide_audience,
    )

    provider = os.environ.get("AUTH_PROVIDER", "") or getattr(settings, "auth_provider", "") or ""
    if entra_forces_per_server_prm(provider):
        return True
    if getattr(settings, "per_server_prm_all_providers", False):
        return True
    if provider_uses_gateway_wide_audience(provider):
        # The registry keeps the gateway-wide PRM for oidc obo_exchange servers.
        return False
    return bool(getattr(settings, "egress_auth_enabled", False))


def _obo_extra_audiences(server_name_from_url: str | None) -> list[str]:
    """Per-server resource audiences to accept for the server being accessed.

    The ingress token's ``aud`` is the per-server resource URL the gateway
    advertised in its PRM (RFC 8707), e.g. ``https://gw/<server>/mcp``. We derive
    it from the request's server path (already parsed from X-Original-URL) and the
    gateway's public URL -- no static env list. Returns both the ``/mcp`` and
    bare-path forms to be robust to the server's ``append_mcp_path``. Returns []
    when there's no server context, no configured gateway URL, or the server does
    not advertise a per-server PRM (see ``_server_advertises_per_server_prm``).

    NOTE: this is gated on whether a per-server PRM is advertised, NOT on the
    egress feature. On Entra, plain (non-egress) servers get a per-server PRM too
    (issue #990), so their per-server-resource ``aud`` must be accepted even with
    egress disabled -- otherwise Entra plain-server IDE login mints the correct
    token and is then rejected at validation. The accepted audience is
    path-bound, so widening it here cannot reach a different server.
    """
    if not server_name_from_url:
        return []
    if not _server_advertises_per_server_prm():
        return []
    # The token's aud is the PUBLIC per-server resource the registry advertised
    # in its PRM, built from the PUBLIC gateway URL. On auth-server,
    # settings.registry_url may be the INTERNAL cluster URL, so the PUBLIC
    # AUTH_SERVER_EXTERNAL_URL is preferred. But if it is unset and the internal
    # URL differs from the public one, deriving the audience from only the first
    # candidate silently produces a non-matching audience -> a spurious 401.
    # Build a per-server resource for EACH distinct configured base URL and
    # accept any of them. This is safe: every candidate is bound to THIS
    # request's path, so it cannot widen access to a different server -- it only
    # tolerates ambiguity in which base URL the registry rendered the PRM from.
    base_urls = [
        os.environ.get("AUTH_SERVER_EXTERNAL_URL", ""),
        getattr(settings, "registry_url", ""),
        os.environ.get("REGISTRY_URL", ""),
    ]
    if not any(base_urls):
        return []
    try:
        from registry.auth.oauth_metadata import build_per_server_resource_url
    except Exception:
        return []
    # server_name_from_url is already the registered path, not a transport URL.
    path = "/" + server_name_from_url.strip("/")
    auds: list[str] = []
    seen: set[str] = set()
    for base_url in base_urls:
        if not base_url:
            continue
        try:
            for append_mcp in (True, False):
                aud = build_per_server_resource_url(base_url, path, append_mcp=append_mcp)
                if aud not in seen:
                    seen.add(aud)
                    auds.append(aud)
        except ValueError:
            continue
    return auds


def _virtual_parent_server_path(
    route_mode: str,
    virtual_original_url: str,
) -> str | None:
    """Parent virtual server path (e.g. ``virtual/test``) for a backing-grant hop.

    A virtual server's router authorizes each backing server through the
    generated internal ``/_vs_auth_*`` location, re-using the caller's ingress
    token. On an IdP with per-server PRMs (Entra), that token's ``aud`` is the
    VIRTUAL server's resource (``https://gw/virtual/<name>/mcp``), never the
    backing server's, so the backing hop must also accept the parent's audience.

    Returns ``None`` unless nginx asserted route mode ``virtual`` and the
    parent URL classifies as a virtual server. Both values come from
    ``_nginx_registration``, which honors them only behind the binding secret,
    so a client cannot widen audiences by forging the header. The accepted
    audience is bound to that one parent, and scope checks still run against
    the backing server's own grants.
    """
    if route_mode != "virtual" or not virtual_original_url:
        return None
    parent = classify_request_url(
        _raw_request_path(virtual_original_url), root_path=REGISTRY_ROOT_PATH
    )
    if parent is None or parent[0] != ResourceType.VIRTUAL_SERVER:
        return None
    return parent[1]


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "simplified-auth-server"}


def _mcp_trace_of(
    request: Request,
) -> McpSpanContext:
    """The request's span recorder, or a throwaway one when no wrapper made it."""
    recorder = getattr(request.state, "mcp_trace", None)
    return recorder if isinstance(recorder, McpSpanContext) else McpSpanContext()


@app.get("/validate")
async def validate_request(request: Request):
    """Authorize a request for nginx, and record the outcome on the request's span.

    The work is in ``_validate_request``. This wrapper only adds the MCP span
    attributes (see ``auth_server.observability.mcp_tracing``) and never changes
    the response or the exception.
    """
    mcp_trace = McpSpanContext()
    request.state.mcp_trace = mcp_trace
    try:
        response = await _validate_request(request)
    except HTTPException as exc:
        mcp_trace.authorization = authorization_outcome_for_status(exc.status_code)
        mcp_trace.finish(exc.status_code)
        raise
    except BaseException as exc:
        # Includes a cancelled request (client disconnect): the span still gets finished.
        mcp_trace.finish(500 if isinstance(exc, Exception) else None)
        raise
    # Some refusals are returned, not raised (a 401 JSONResponse), so the outcome comes
    # from the status the caller will see, not from the fact that the function returned.
    status = getattr(response, "status_code", 200)
    mcp_trace.authorization = (
        AuthorizationOutcome.ALLOWED if status < 300 else authorization_outcome_for_status(status)
    )
    mcp_trace.finish(status)
    return response


async def _validate_request(request: Request):
    """
    Validate a request by extracting configuration from headers and validating the bearer token.

    Expected headers:
    - Authorization: Bearer <token> (or X-Authorization), or the session cookie
    - X-Original-URL: <original_url> (optional, for scope validation)

    The configured provider validates a bearer token with its own settings. The
    request never chooses them: X-User-Pool-Id, X-Client-Id and X-Region are
    ignored, and nginx sends them empty.

    Returns:
        HTTP 200 with user info headers if valid, HTTP 401/403 if invalid

    Raises:
        HTTPException: If the token is missing or invalid, or the configured
            provider cannot validate tokens (500).
    """

    # Capture start time for MCP audit logging
    start_time = time.perf_counter()
    # The MCP-access audit record's unique key (request_id, log_type) must be
    # server-controlled. A client that chooses X-Request-ID could pre-seed a
    # collision so a later request of the same log_type is silently dropped by
    # the unique-index dedup. Mint a fresh server-side id for the key and keep the
    # client-supplied value only as a sanitized, NON-key correlation field.
    request_id = new_audit_request_id()
    audit_correlation_id = sanitize_correlation_id(
        request.headers.get("X-Correlation-ID") or request.headers.get("X-Request-ID")
    )
    mcp_session_id = request.headers.get("Mcp-Session-Id")
    # The audit request id is signed into the hop token as ``rid``, so putting it on
    # this span too is what lets a trace backend join the /validate and /mcp-proxy traces.
    _mcp_trace_of(request).describe(request_id=request_id)

    try:
        # Extract headers
        original_url = request.headers.get("X-Original-URL")
        # Registration headers count only when a current nginx template set them.
        registration = _nginx_registration(request)
        virtual_original_url = registration["virtual_original_url"]
        x_authorization = request.headers.get("X-Authorization")
        raw_authorization = request.headers.get("Authorization")

        # A2A agent-proxy trust model: on an /agent/... path the standard
        # Authorization header carries the *target agent's* credential, which the
        # calling agent obtained out-of-band (per the A2A spec) and which nginx
        # forwards end-to-end to the agent backend. The gateway credential must
        # travel in X-Authorization ONLY. So for agent paths we authenticate the
        # caller on X-Authorization and never fall back to Authorization -- a
        # fallback would authenticate on (and, since it is forwarded, leak) the
        # target-agent credential. For every non-agent path the historic
        # precedence (X-Authorization first, then Authorization) is preserved.
        # Resolved once, from nginx's routing decision when it asserted one, so
        # the token precedence, the invoke check and the rate limit all agree.
        a2a_agent_path = _resolve_a2a_agent_path(
            original_url,
            registration["agent_path"],
            nginx_mcp_route=bool(registration["registered_path"] or registration["route_mode"]),
        )
        is_a2a_request = a2a_agent_path is not None
        if x_authorization:
            authorization = x_authorization
        elif is_a2a_request:
            # No gateway credential on an agent path: fail closed as
            # unauthenticated rather than trusting the target-agent Authorization.
            authorization = None
        else:
            authorization = raw_authorization

        # Defense in depth: if a caller duplicates its gateway token into both
        # X-Authorization and Authorization on an agent path, the Authorization
        # copy would be forwarded to the registrant-controlled agent backend and
        # could be replayed against the registry. Refuse the request (fail closed)
        # rather than silently leaking the gateway credential. Compare the extracted
        # token VALUES (strip an optional "Bearer " scheme + surrounding whitespace)
        # so a duplicate that differs only in scheme prefix or whitespace is caught.
        def _bearer_token_value(header: str | None) -> str:
            if not header:
                return ""
            value = header.strip()
            if value.lower().startswith("bearer "):
                value = value[len("bearer ") :].strip()
            return value

        if (
            is_a2a_request
            and x_authorization
            and _bearer_token_value(raw_authorization) == _bearer_token_value(x_authorization)
        ):
            logger.warning(
                "A2A request for %s presents identical X-Authorization and "
                "Authorization; refusing so the gateway credential cannot leak to "
                "the agent backend.",
                a2a_agent_path,
            )
            return JSONResponse(
                content={"detail": "Authorization must not duplicate the gateway credential"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
            )

        # Every Cookie field, so a cookie an HTTP/2 client sent in a later field counts.
        cookie_header = join_cookie_fields(request.headers.getlist("cookie"))
        body = request.headers.get("X-Body")
        # capture_body.lua sets this when the request body was too large to buffer
        # in memory and spilled to a temp file, so no X-Body could be captured.
        # Without the body we cannot determine the scope-relevant method/tool, so
        # any server-scoped request in this state must fail closed (see below).
        body_uninspectable = request.headers.get("X-Body-Uninspectable") == "1"

        # Generic-proxy markers (server-set in the generic nginx location block,
        # forwarded verbatim by the shared /validate block; empty for MCP / api /
        # UI requests). These are the discriminator for the generic hop:
        #   X-Generic-Proxy-Kind        -> entity_type (e.g. "skill"); non-empty
        #                                  marks a generic request.
        #   X-Entity-Path               -> the FULL registered path (e.g.
        #                                  "skills/proxy-demo"); the stable authz id.
        #   X-Resolved-Generic-Upstream -> the pinned upstream (mint trigger for
        #                                  _attach_generic_proxy_token).
        # SECURITY: these are safe to trust ONLY because the shared /validate block
        # redefines them via proxy_set_header from nginx variables the location set
        # (not from client headers). See the marker-spoof invariant in the LLD.
        generic_proxy_kind = (request.headers.get("X-Generic-Proxy-Kind") or "").strip()
        generic_entity_path = (request.headers.get("X-Entity-Path") or "").strip()
        # "1" only when the streaming generic location set it; nginx redefines it
        # from $generic_streaming (map default ""), so a client cannot spoof it.
        # Bound into the token below so the hop trusts the signed claim, not this.
        generic_streaming = (request.headers.get("X-Generic-Streaming") or "").strip() == "1"
        # "1" only when the entity has registered upstream headers; same nginx-set
        # trust as above. Bound into the token so the hop fetches+injects them only
        # on the signed claim, never a forgeable header.
        generic_has_upstream_auth = (
            request.headers.get("X-Generic-Has-Upstream-Auth") or ""
        ).strip() == "1"
        original_method = (request.headers.get("X-Original-Method") or "").strip().upper()
        is_generic_request = bool(generic_proxy_kind)

        # Extract server_name and endpoint from original_url early for logging
        server_name_from_url = None
        endpoint_from_url = None
        if original_url:
            try:
                path = _canonical_request_path(original_url).strip("/")

                # Strip the registry's root path prefix so server_name extraction
                # works correctly when the registry is hosted on a sub-path (e.g. /registry)
                registry_prefix = REGISTRY_ROOT_PATH.strip("/")
                if registry_prefix and (
                    path == registry_prefix or path.startswith(f"{registry_prefix}/")
                ):
                    path = path[len(registry_prefix) :].lstrip("/")

                path_parts = path.split("/") if path else []

                # Legacy URL parsing for paths without a trusted registered-path
                # header; generated MCP auth locations override this with the
                # exact registration before authorizing its scopes.
                mcp_endpoints = MCP_TRANSPORT_ENDPOINTS

                # For peer/federated registries, path is: peer-name/server-name/endpoint
                # For local servers, path is: server-name/endpoint
                # We need to capture the full server path, excluding the MCP endpoint
                if len(path_parts) >= 2 and path_parts[-1] in mcp_endpoints:
                    # Last part is MCP endpoint, everything before is server path
                    server_name_from_url = "/".join(path_parts[:-1])
                    endpoint_from_url = path_parts[-1]
                elif len(path_parts) >= 1:
                    # No recognized MCP endpoint at end - use entire path as server name
                    # This handles MCP server URLs like /peer-registry-lob-1/cloudflare-docs
                    # BUT exclude /api/ paths - those are Registry API requests, not MCP servers
                    if path_parts[0] != "api":
                        server_name_from_url = "/".join(path_parts)
                        endpoint_from_url = None
                logger.debug(
                    "Extracted server_name '%s' and endpoint '%s' from original_url: %s",
                    server_name_from_url,
                    endpoint_from_url,
                    original_url,
                )
            except Exception as e:
                logger.warning(
                    f"Failed to extract server_name from original_url {original_url}: {e}"
                )
        registered_path = registration["registered_path"]
        route_mode = registration["route_mode"]
        if registered_path or route_mode:
            if (
                route_mode not in ("direct", "virtual")
                or not _registered_proxy_url_matches(
                    original_url or "", registered_path, route_mode
                )
                or not request.headers.get("X-Resolved-Upstream")
            ):
                raise HTTPException(status_code=403, detail="Invalid registered proxy binding")
            server_name_from_url = registered_path.strip("/")

        # Read request body
        request_payload = None
        # True when a non-empty X-Body was present but could not be parsed into
        # a scope-relevant payload. We must not silently default such a request
        # to the unprivileged "initialize" method (that would authorize a body
        # whose real method we could not read) -- fail closed below instead.
        body_parse_failed = False
        # True when the body was refused because a case-insensitive backend
        # decoder could read it differently than this check does (ambiguous or
        # duplicate keys). Kept separate from body_parse_failed so the refusal
        # returns a clean 403 the client can read, not a 400 that nginx
        # auth_request collapses to an opaque 500 (issue tracked separately).
        body_ambiguous = False
        try:
            if body:
                payload_text = body  # .decode('utf-8')
                # Do NOT log the raw or parsed payload: a JSON-RPC tools/call
                # carries user-supplied tool arguments that may contain
                # credentials, API keys, or PII. Log only the size and, once
                # parsed, the non-sensitive method name + request id.
                logger.debug("Request payload received (%d chars)", len(payload_text))
                # Strict parse: a body a case-insensitive backend decoder would
                # read differently from Python is refused, not authorized.
                request_payload = parse_jsonrpc_body(payload_text)
                if logger.isEnabledFor(logging.DEBUG) and isinstance(request_payload, dict):
                    logger.debug(
                        "JSON-RPC request: method=%s id=%s",
                        request_payload.get("method"),
                        request_payload.get("id"),
                    )
            else:
                logger.debug("No request body provided, skipping payload parsing")
        except UnicodeDecodeError as e:
            logger.warning(f"Could not decode body as UTF-8: {e}")
            body_parse_failed = True
        except AmbiguousJsonRpcBodyError as e:
            logger.warning(f"Refusing JSON-RPC payload with ambiguous keys: {e}")
            body_ambiguous = True
        except json.JSONDecodeError as e:
            logger.warning(f"Could not parse JSON RPC payload: {e}")
            body_parse_failed = True
        except Exception as e:
            logger.error(f"Error reading request payload: {type(e).__name__}: {e}")
            body_parse_failed = True

        # Log request for debugging with anonymized IP
        client_ip = get_client_ip(request)
        logger.debug("Validation request from %s", anonymize_ip(client_ip))
        logger.debug("Request Method: %s", request.method)

        # Log masked HTTP headers for GDPR/SOX compliance
        all_headers = dict(request.headers)
        masked_headers = mask_headers(all_headers)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("HTTP Headers (masked): %s", json.dumps(masked_headers))

        # Log specific headers for debugging with masked sensitive data
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Key Headers: Authorization=%s, Cookie=%s, Original-URL=%s",
                bool(authorization),
                bool(cookie_header),
                original_url,
            )

        logger.debug("Server Name from URL: %s", server_name_from_url)

        # Only activate static token auth when there is no session cookie
        # (UI uses cookies, CLI uses Bearer). A session cookie the header carries
        # more than once is refused and counts as none: another host under the
        # parent domain can add the second one, so neither can be trusted.
        session_cookie_name = settings.session_cookie_effective_name
        session_cookie = single_session_cookie(cookie_header, session_cookie_name)
        has_session_cookie = session_cookie is not None

        # Federation static token auth: scoped access to federation/peer endpoints only
        # Check this BEFORE the full admin static token
        if (
            FEDERATION_STATIC_TOKEN_AUTH_ENABLED
            and _is_federation_api_request(original_url)
            and not has_session_cookie
        ):
            if not authorization:
                logger.warning(
                    "Federation static token: Authorization header missing. "
                    "Hint: Use 'Authorization: Bearer <FEDERATION_STATIC_TOKEN>'."
                )
                return JSONResponse(
                    content={"detail": "Authorization header required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
                )

            if not authorization.startswith("Bearer "):
                logger.warning(
                    "Federation static token: Authorization header must use Bearer scheme"
                )
                return JSONResponse(
                    content={"detail": "Authorization header must use Bearer scheme"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
                )

            bearer_token = authorization[len("Bearer ") :].strip()

            # Check federation token first, then fall through to admin token check
            if hmac.compare_digest(bearer_token, FEDERATION_STATIC_TOKEN):
                logger.info(f"Federation static token: Authenticated for {original_url}")

                # The federation static token is a long-lived, non-expiring
                # credential intended for federation DATA SYNC. It is therefore
                # least-privilege READ-ONLY: it grants only "federation/read".
                # Peer/federation-config management (create/update/delete) is a
                # privileged operation and must be driven by a real admin
                # credential, not this static token, so "federation/peers" is
                # deliberately NOT granted here.
                federation_scopes = [
                    "federation/read",
                ]
                response_data: dict[str, Any] = {
                    "valid": True,
                    "username": "federation-peer",
                    "client_id": "federation-static",
                    "scopes": federation_scopes,
                    "method": "federation-static",
                    "groups": [],
                    "server_name": None,
                    "tool_name": None,
                }

                response = JSONResponse(content=response_data, status_code=200)
                response.headers["X-User"] = "federation-peer"
                response.headers["X-Username"] = "federation-peer"
                response.headers["X-Client-Id"] = "federation-static"
                response.headers["X-Scopes"] = " ".join(federation_scopes)
                response.headers["X-Auth-Method"] = "federation-static"
                response.headers["X-Server-Name"] = ""
                response.headers["X-Tool-Name"] = ""

                _attach_mcp_proxy_token(
                    request,
                    response,
                    subject="federation-peer",
                    scopes=federation_scopes,
                    server_name="",
                    auth_method="federation-static",
                )
                # Federation peers have no session row; the registry resolves
                # nothing server-side (no groups), and _derive_user_context
                # short-circuits auth_method == "federation-static" to a
                # no-access context. Minting here keeps /api/federation reachable.
                _attach_registry_ui_token(
                    request,
                    response,
                    subject="federation-peer",
                    session_id="",
                    groups=[],
                    auth_method="federation-static",
                    client_id="federation-static",
                )

                return _enforce_validate_header_budget(response, "federation-peer")

            # If federation token didn't match, DON'T return 403 here.
            # Fall through to the admin static token check below (if enabled).
            # If admin token also doesn't match, that block will return 403.
            # If admin token is NOT enabled, fall through to JWT validation.

        # Static token auth: accept REGISTRY_API_TOKEN as an ADDITIONAL accepted
        # credential on Registry API paths. A missing or mismatched bearer falls
        # through to JWT/session validation so Okta tokens and UI-issued self-
        # signed JWTs remain accepted. See issue #871.
        #
        # Extension point for #779 (multi-key static tokens) is the helper
        # _check_registry_static_token; the control flow here does not change.
        if (
            REGISTRY_STATIC_TOKEN_AUTH_ENABLED
            and _is_registry_api_request(original_url)
            and not has_session_cookie
        ):
            if authorization and authorization.startswith("Bearer "):
                bearer_token = authorization[len("Bearer ") :].strip()
                identity = _check_registry_static_token(bearer_token)
                if identity is not None:
                    logger.info(
                        "Network-trusted mode: key='%s' for %s",
                        identity["username"],
                        original_url,
                    )

                    response_data = {
                        "valid": True,
                        "username": identity["username"],
                        "client_id": identity["client_id"],
                        "scopes": identity["scopes"],
                        "method": "network-trusted",
                        "groups": identity["groups"],
                        "server_name": None,
                        "tool_name": None,
                    }

                    response = JSONResponse(content=response_data, status_code=200)
                    response.headers["X-User"] = identity["username"]
                    response.headers["X-Username"] = identity["username"]
                    response.headers["X-Client-Id"] = identity["client_id"]
                    response.headers["X-Scopes"] = " ".join(identity["scopes"])
                    response.headers["X-Auth-Method"] = "network-trusted"
                    response.headers["X-Server-Name"] = ""
                    response.headers["X-Tool-Name"] = ""

                    _attach_mcp_proxy_token(
                        request,
                        response,
                        subject=identity["username"],
                        scopes=identity["scopes"],
                        server_name="",
                        auth_method="network-trusted",
                    )
                    # Network-trusted static-token callers have no session row;
                    # the registry uses the claim's groups directly. Minting here
                    # keeps REGISTRY_API_KEYS access to /api/* working.
                    _attach_registry_ui_token(
                        request,
                        response,
                        subject=identity["username"],
                        session_id="",
                        groups=identity["groups"],
                        auth_method="network-trusted",
                        client_id=identity["client_id"],
                    )

                    return _enforce_validate_header_budget(response, identity["username"])

                # Bearer present but does not match any static token. Fall
                # through to JWT validation below (Okta RS256 / self-signed
                # HS256). Intentionally does NOT log any portion of the bearer.
                logger.debug("Static token mismatch; falling through to JWT validation")
            else:
                # No Authorization header or non-Bearer scheme. Fall through to
                # session/JWT validation, which returns 401 if nothing matches.
                logger.debug(
                    "Registry API request without Bearer credential; "
                    "falling through to session/JWT validation"
                )

        # Initialize validation result
        validation_result = None
        auth_provider = None
        delegated_provider_user = False
        # A successful Graph lookup (including zero memberships) is authoritative;
        # local idp_user_groups mappings must not replace it.
        entra_graph_groups_resolved = False

        # Log which cookie names are present on the inbound /validate request.
        # Distinguishes "browser didn't send the session cookie" (cookie scope
        # / jar collision) from "nginx stripped it" (sub-request config drift)
        # when diagnosing spurious 401s.
        if cookie_header:
            cookie_names = sorted(
                {
                    c.split("=", 1)[0].strip()
                    for c in cookie_header.split(";")
                    if c.strip() and "=" in c
                }
            )
            logger.info(
                f"Cookie names present: {cookie_names} "
                f"({session_cookie_name} occurrences: "
                f"{len(session_cookie_values(cookie_header, session_cookie_name))})"
            )

        # FIRST: Check for session cookie if present (and sent once).
        if session_cookie is not None:
            logger.info("Session cookie detected, attempting session validation")
            cookie_value = session_cookie

            if cookie_value:
                try:
                    validation_result = await validate_session_cookie(cookie_value)
                    # Log only non-sensitive counts: the result nests a full
                    # claims dict (email/name/groups) that must never be logged.
                    logger.info(
                        "Session cookie validation result: valid=%s, method=%s, "
                        "group_count=%d, scope_count=%d",
                        bool(validation_result.get("valid")),
                        validation_result.get("method") or "unknown",
                        len(validation_result.get("groups", []) or []),
                        len(validation_result.get("scopes", []) or []),
                    )
                    logger.info(
                        f"Session cookie validation successful for user: {hash_username(validation_result['username'])}"
                    )
                except ValueError as e:
                    logger.warning(f"Session cookie validation failed: {e}")
                    # Fall through to JWT validation

        # SECOND: If no valid session cookie, check for JWT token
        if not validation_result:
            # Validate required headers for JWT
            if not authorization or not authorization.startswith("Bearer "):
                logger.warning(
                    "Missing or invalid Authorization header and no valid session cookie"
                )
                raise HTTPException(
                    status_code=401,
                    detail="Missing or invalid Authorization header. Expected: Bearer <token> or valid session cookie",
                    headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
                )

            # Extract token
            access_token = authorization.split(" ")[1]

            # Get authentication provider based on AUTH_PROVIDER environment variable
            try:
                # Try self-signed token first (tokens minted by this auth server).
                # This must run before provider-specific validation because the
                # Connect button generates locally-signed JWTs with iss=mcp-auth-server
                # regardless of the configured auth provider (Entra, Okta, etc.).
                try:
                    unverified = jwt.decode(access_token, options={"verify_signature": False})
                    if unverified.get("iss") == JWT_ISSUER:
                        validation_result = validator.validate_self_signed_token(access_token)
                        logger.info("Token validated as self-signed (iss=mcp-auth-server)")
                except Exception as e:
                    logger.debug(f"Self-signed check failed, continuing to provider: {e}")

                if not validation_result:
                    auth_provider = get_auth_provider()
                    logger.info(
                        f"Using authentication provider: {auth_provider.__class__.__name__}"
                    )

                    # Provider-specific validation
                    if hasattr(auth_provider, "validate_token"):
                        # For an OBO ingress token, the aud is the per-server
                        # resource URL (RFC 8707, e.g. https://gw/<server>/mcp).
                        # Pass the expected per-server audience for the server being
                        # accessed so Entra validation accepts it without a static
                        # env allowlist (registry-derived, still a closed set).
                        # Pass defensively: providers/mocks whose validate_token
                        # does not accept the kwarg still work (fall back to the
                        # bare call).
                        extra_audiences = _obo_extra_audiences(server_name_from_url)
                        virtual_parent = _virtual_parent_server_path(
                            route_mode, virtual_original_url
                        )
                        if virtual_parent:
                            for audience in _obo_extra_audiences(virtual_parent):
                                if audience not in extra_audiences:
                                    extra_audiences.append(audience)
                        try:
                            validation_result = auth_provider.validate_token(
                                access_token, extra_audiences=extra_audiences
                            )
                        except TypeError:
                            validation_result = auth_provider.validate_token(access_token)
                        # Every supported provider implements the optional
                        # recovery contract; the default leaves claims unchanged.
                        logger.info(
                            f"Token validation successful using {auth_provider.__class__.__name__}"
                        )
                    else:
                        # Every provider in providers/factory.py implements
                        # validate_token. One that does not cannot validate the
                        # bearer, so refuse it rather than trusting anything the
                        # request says about how to validate it.
                        raise RuntimeError(
                            f"authentication provider {auth_provider.__class__.__name__} "
                            "has no validate_token; refusing the bearer token"
                        )

            except ValueError as e:
                # ValueError from a provider's validate_token() indicates the
                # token itself is bad: missing kid, signature mismatch, expired,
                # wrong audience, etc. Per RFC 9728 §5.1 / MCP 2025-06-18, the
                # client must see a 401 with WWW-Authenticate so its discovery
                # flow can kick in. Returning 500 here was a pre-existing bug
                # that prevented Claude Code / Cursor from re-triggering the
                # OAuth dance after a stale token (issue #989).
                logger.warning(f"Token validation failed: {e}")
                raise HTTPException(
                    status_code=401,
                    # Generic detail: the exception can reveal issuer/audience/IdP
                    # config internals. The specifics are logged above.
                    detail="Token validation failed",
                    headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
                )
            except Exception as e:
                # Unexpected non-validation errors (network failure reaching
                # IdP, provider misconfiguration, etc.) remain 500.
                logger.error(f"Authentication provider error: {e}")
                raise HTTPException(
                    status_code=500,
                    detail="Authentication provider configuration error",
                    headers={"Connection": "close"},
                )

        logger.debug("Token validation successful using method: %s", validation_result["method"])

        # Ask the provider that verified the bearer whether it needs delegated
        # group recovery before machine-client enrichment runs.
        if auth_provider is not None:
            from providers.entra import GraphGroupLookupError

            try:
                recovered_groups = await auth_provider.recover_bearer_groups(
                    validation_result, access_token
                )
                delegated_provider_user = auth_provider.is_delegated_user(validation_result)
            except ValueError as e:
                logger.warning("Invalid Entra bearer group claims; refusing validation")
                raise HTTPException(
                    status_code=401,
                    detail="Invalid Entra group claims",
                    headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
                ) from e
            except GraphGroupLookupError as e:
                logger.warning("Entra bearer group recovery failed; reason=%s", e.reason)
                raise HTTPException(
                    status_code=503,
                    detail="Entra group lookup unavailable",
                    headers={"Connection": "close", "X-Entra-Group-Lookup-Unavailable": "1"},
                ) from e
            if recovered_groups is not None:
                from group_filter import ScopeGroupMappingsUnavailable, filter_session_groups

                try:
                    filtered_groups = await filter_session_groups(
                        recovered_groups,
                        username_hash=hash_username(validation_result.get("username") or ""),
                        fail_closed=True,
                    )
                except ScopeGroupMappingsUnavailable as e:
                    logger.warning(
                        "Entra bearer group mappings unavailable; reason=%s",
                        "storage" if e.__cause__ else "empty",
                    )
                    raise HTTPException(
                        status_code=503,
                        detail="Entra group mappings unavailable",
                        headers={"Connection": "close", "X-Entra-Group-Lookup-Unavailable": "1"},
                    ) from e
                # auth_request copies the /validate response headers, including the
                # registry token that encodes these groups, into a finite nginx
                # buffer. Refuse oversized unfiltered membership sets rather than
                # dropping arbitrary group grants.
                from providers.entra import GRAPH_GROUP_MAX_BYTES, graph_group_bytes

                if graph_group_bytes(filtered_groups) > GRAPH_GROUP_MAX_BYTES:
                    logger.warning("Entra recovered group set exceeds the safe token size")
                    raise HTTPException(
                        status_code=503,
                        detail="Entra group lookup unavailable",
                        headers={"Connection": "close", "X-Entra-Group-Lookup-Unavailable": "1"},
                    )
                validation_result["groups"] = filtered_groups
                # recover_bearer_groups also returns [] when recovery is disabled;
                # only an enabled delegated lookup establishes Graph membership.
                from providers.entra import _group_recovery_enabled

                entra_graph_groups_resolved = delegated_provider_user and _group_recovery_enabled()

        # Enrich groups from MongoDB if empty (for M2M clients)
        try:
            from mongodb_groups_enrichment import (
                enrich_groups_from_mongodb,
                should_enrich_groups,
            )

            client_id = validation_result.get("client_id")
            current_groups = validation_result.get("groups", [])
            # A confirmed empty delegated-user membership must never acquire
            # M2M client groups from the local collection.
            should_enrich = not delegated_provider_user and should_enrich_groups(validation_result)
            logger.info(
                "Enrichment check: client_id=%s, group_count=%d, should_enrich=%s",
                client_id,
                len(current_groups),
                should_enrich,
            )

            if should_enrich:
                enriched_groups = await enrich_groups_from_mongodb(client_id, current_groups)

                if enriched_groups != current_groups:
                    validation_result["groups"] = enriched_groups
                    logger.info(
                        f"Groups enriched from MongoDB for client {client_id}: "
                        f"{len(current_groups)} -> {len(enriched_groups)} group(s)"
                    )
        except Exception as e:
            logger.warning(f"Failed to enrich groups from MongoDB: {e}")
            # Don't fail validation if enrichment fails

        # Issue #1127: enrich user groups from idp_user_groups collection if
        # the validated user token has no groups claim (e.g., PingFederate
        # without the custom ATM groups attribute). Gated per-provider via
        # IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS so unrelated IdPs are not
        # affected.
        try:
            from mongodb_groups_enrichment import (
                enrich_user_groups_from_mongodb,
                should_enrich_user_groups,
            )

            # Read provider and username from the inner `data` dict first.
            # For session_cookie / oauth2 paths the outer `method` is the
            # transport ("session_cookie"), while `data.provider` is the
            # actual IdP ("pingfederate", "keycloak", ...) — that's what we
            # need to match against the enabled-providers allowlist. Same
            # for the username: outer `username` may be a hashed session
            # subject (e.g. "user_8c6976e5"), while `data.username` is the
            # IdP-side login id (e.g. "admin"). Fall back to the outer
            # values for direct-token paths where there's no `data`.
            data = validation_result.get("data") or {}
            user_provider = data.get("provider") or validation_result.get("method")
            username_for_lookup = data.get("username") or validation_result.get("username", "")
            current_user_groups = validation_result.get("groups", [])

            if not (
                entra_graph_groups_resolved
                or (
                    user_provider == "entra"
                    and data.get("entra_graph_groups_resolved") is True
                    and validation_result.get("method")
                    in {"session_cookie", AUTH_METHOD_SELF_SIGNED}
                )
            ) and should_enrich_user_groups(
                username_for_lookup,
                current_user_groups,
                user_provider,
                IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS,
            ):
                enriched_user_groups = await enrich_user_groups_from_mongodb(
                    username_for_lookup,
                    current_user_groups,
                    user_provider,
                )

                if enriched_user_groups != current_user_groups:
                    validation_result["groups"] = enriched_user_groups
                    logger.info(
                        "Enriched user '%s' (provider=%s) from idp_user_groups: %d -> %d group(s)",
                        username_for_lookup,
                        user_provider,
                        len(current_user_groups),
                        len(enriched_user_groups),
                    )
        except Exception as e:
            logger.warning(f"Failed to enrich user groups from MongoDB: {e}")
            # Don't fail validation if enrichment fails

        # Parse server and tool information from original URL if available
        server_name = server_name_from_url  # Use the server_name we extracted earlier
        tool_name = None

        if original_url and request_payload:
            # We already extracted server_name above, now just get tool_name from URL parsing
            _, tool_name = parse_server_and_tool_from_url(original_url)
            logger.debug(f"Parsed from original URL: server='{server_name}', tool='{tool_name}'")

            # Try to extract tool name from request payload if not found in URL
            if server_name and not tool_name and request_payload:
                try:
                    # Look for tool name in JSON-RPC 2.0 format and other MCP patterns
                    if isinstance(request_payload, dict):
                        # JSON-RPC 2.0 format: method field contains the tool name
                        tool_name = request_payload.get("method")

                        # If not found in method, check other common patterns
                        if not tool_name:
                            tool_name = request_payload.get("tool") or request_payload.get("name")

                        # Check for nested tool reference in params
                        if not tool_name and "params" in request_payload:
                            params = request_payload["params"]
                            if isinstance(params, dict):
                                tool_name = (
                                    params.get("name") or params.get("tool") or params.get("method")
                                )

                        logger.info(f"Extracted tool name from JSON-RPC payload: '{tool_name}'")
                    else:
                        logger.warning(f"Payload is not a dictionary: {type(request_payload)}")
                except Exception as e:
                    logger.error(f"Error processing request payload for tool extraction: {e}")

        # Validate scope-based access if we have server/tool information
        # Map verified IdP memberships, including PingFederate, to registry grants.
        user_groups = validation_result.get("groups", [])
        auth_method = validation_result.get("method", "")
        _refuse_cross_origin_cookie_request(
            request,
            auth_method,
            original_url,
            original_method,
            request_payload,
            server_name_from_url,
        )
        existing_scopes = validation_result.get("scopes", []) or []
        if entra_graph_groups_resolved or (
            user_groups
            and auth_method
            in ["keycloak", "entra", "cognito", "okta", "auth0", "pingfederate", "oidc"]
        ):
            # Map IdP groups to scopes using the group mappings (query DocumentDB)
            user_scopes = await map_groups_to_scopes(user_groups) if user_groups else []
            # A confirmed empty Graph membership is authoritative too: delegated
            # scope strings must not restore access after group removal.
            # Log counts only: group names are organizational PII (Entra groups
            # often encode org units / cost centers) and scope lists reveal the
            # authz model.
            logger.debug(
                "Mapped %s: %d groups -> %d scopes",
                auth_method,
                len(user_groups),
                len(user_scopes),
            )
            # Group mappings are the only source of registry scopes here. A
            # delegated Entra `scp` value must not add to them: scp names are
            # defined by an app registration and granted by user consent, not
            # by the group membership an admin controls.
        elif (
            user_groups
            and not existing_scopes
            and (validation_result.get("data") or {}).get("provider") == "pingfederate"
        ):
            # Issue #1127: PingFederate user-group fallback enrichment runs
            # AFTER initial validation, so session_cookie scopes were
            # computed from empty groups. Re-map now using the enriched
            # groups. Gated on (a) groups present from enrichment, (b)
            # initial scope mapping returned empty (so we don't re-run for
            # already-resolved sessions), (c) inner provider is exactly
            # "pingfederate" — keeps Keycloak/Okta/etc. completely
            # unchanged.
            user_scopes = await map_groups_to_scopes(user_groups)
            logger.debug(
                "Re-mapped pingfederate: %d groups -> %d scopes "
                "after fallback enrichment (transport=%s)",
                len(user_groups),
                len(user_scopes),
                auth_method,
            )
        else:
            user_scopes = validation_result.get("scopes", [])

        # A2A agent proxy requests: enforce per-agent invoke FGAC here at the
        # auth subrequest, resolving the caller's scopes to an invoke_agent
        # action that covers this agent (see validate_a2a_agent_access).
        # a2a_agent_path was resolved once at the top of the handler so the token
        # precedence and this FGAC check agree on whether the request is A2A.
        if a2a_agent_path is not None:
            if not await validate_a2a_agent_access(
                a2a_agent_path, user_scopes, validation_result.get("groups", [])
            ):
                logger.warning(
                    f"Access denied for user "
                    f"{hash_username(validation_result.get('username', ''))} "
                    f"to A2A agent {a2a_agent_path} - missing invoke scope"
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Access denied to agent {a2a_agent_path} - no invoke scope",
                    headers={"Connection": "close"},
                )
            logger.info(f"A2A per-agent scope validation passed for {a2a_agent_path}")
            # This is an agent proxy request, not an MCP server; skip the MCP
            # server/tool scope validation below.
            server_name = None
        # --- Generic-proxy request: derive authz identity from the server-set
        # markers (NOT URL parsing), run the CSRF gate, and use the HTTP verb as
        # the method token. Registered paths are multi-segment (e.g.
        # skills/proxy-demo), so the stable authz key is
        # "{entity_type}/{registered_path}" and the sub-path beyond the registered
        # path is deliberately NOT part of the key. ---
        #
        # KNOWN LIMITATION (fail-closed, by design for this iteration):
        # resource-bound tokens (token_kind="resource") are NOT usable on the
        # generic hop. The resource-binding guard below classifies the generic
        # original_url (e.g. /skill/skills/proxy-demo) as a SERVER, which won't
        # match a token bound to (SKILL, ...), so it 403s. This is safe (no
        # escalation, no bypass) and generic routes simply require a full-scope
        # user token. Adding a /proxy/* rule to resource_binding.classify_request_url
        # is a deliberate follow-up, not a gap in this slice.
        if is_generic_request:
            # CSRF: refuse a state-changing verb under ambient
            # cookie auth BEFORE any scope check or token mint. Bearer callers are
            # exempt. Gated by GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES (default
            # true) so an operator can consciously relax it for a same-site deploy.
            require_bearer = getattr(settings, "gateway_generic_require_bearer_for_writes", True)
            if _generic_write_csrf_refused(
                is_generic_request=True,
                http_verb=original_method,
                auth_method=auth_method,
                require_bearer=require_bearer,
            ):
                logger.warning(
                    "CSRF: refusing %s on generic route %s/%s under cookie auth "
                    "(session=%s); Bearer required for state-changing verbs",
                    original_method,
                    generic_proxy_kind,
                    generic_entity_path,
                    auth_method,
                )
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "State-changing requests to proxied resources require a "
                        "Bearer token (cookie auth refused as a CSRF defense)"
                    ),
                    headers={"Connection": "close"},
                )
            # The authz key spans the type + the full registered path. Override the
            # URL-derived server_name so per-entity scoping works (the URL form
            # "skill/skills/proxy-demo" would otherwise collapse containers).
            server_name = f"{generic_proxy_kind}/{generic_entity_path}".strip("/")

        if server_name:
            # For ANY server access, enforce scope validation (fail closed principle)
            # This includes MCP initialization methods that may not have a specific tool

            # Fail closed when the scope-relevant body could not be captured.
            # capture_body.lua sets X-Body-Uninspectable when the request body
            # spilled to a temp file (larger than client_body_buffer_size) and
            # get_body_data() returned nil. In that state we would otherwise see
            # no X-Body and default the method to the unprivileged "initialize"
            # while the full (potentially privileged) body is forwarded upstream
            # -- a scope-check bypass. Refuse rather than authorize an
            # uninspectable body.
            if body_uninspectable:
                logger.warning(
                    "Access denied for user %s to %s - request body was not "
                    "captured for scope validation (spilled to temp file); "
                    "failing closed",
                    hash_username(validation_result.get("username", "")),
                    server_name,
                )
                raise HTTPException(
                    status_code=413,
                    detail=(
                        "Request body too large to authorize; scope validation "
                        "requires an in-memory body"
                    ),
                    headers={"Connection": "close"},
                )

            # Fail closed on an ambiguous body (a case-insensitive backend could
            # read it as a different call than this check does). Deny with 403 so
            # the client gets a clean denial: nginx auth_request forwards 403 but
            # collapses 400 to an opaque 500. The payload is unparseable here, so
            # no JSON-RPC error body is attached and nginx returns its plain 403.
            if body_ambiguous:
                logger.warning(
                    "Access denied for user %s to %s - request body is ambiguous "
                    "(keys a case-insensitive backend could read differently); "
                    "failing closed",
                    hash_username(validation_result.get("username", "")),
                    server_name,
                )
                raise HTTPException(
                    status_code=403,
                    detail="Request body could not be authorized",
                    headers={"Connection": "close"},
                )

            # Fail closed when a non-empty body was present but could not be
            # parsed into a scope-relevant payload. Defaulting to "initialize"
            # here would authorize a request whose real method we could not
            # determine; the forwarded body could still be a privileged call.
            if body_parse_failed:
                logger.warning(
                    "Access denied for user %s to %s - request body could not "
                    "be parsed for scope validation; failing closed",
                    hash_username(validation_result.get("username", "")),
                    server_name,
                )
                raise HTTPException(
                    status_code=400,
                    detail="Request body could not be parsed for authorization",
                    headers={"Connection": "close"},
                )

            # Determine the method to validate:
            # - Generic (non-MCP) request: the upper-cased HTTP verb.
            # - MCP: tool_name from the JSON-RPC payload, else the REST endpoint,
            #   else "initialize".
            if is_generic_request:
                # nginx only forwards a real request method; default defensively to
                # the verb so an (impossible) empty value fails closed at scope check.
                method = original_method or "GET"
            else:
                method = (
                    tool_name
                    if tool_name
                    else (endpoint_from_url if endpoint_from_url else "initialize")
                )
            logger.debug(
                "Method determined for validation: '%s' (generic=%s, tool_name=%s, "
                "endpoint_from_url=%s, verb=%s)",
                method,
                is_generic_request,
                tool_name,
                endpoint_from_url,
                original_method,
            )
            actual_tool_name = None

            # For tools/call, extract the actual tool name from params
            if method == "tools/call" and isinstance(request_payload, dict):
                params = request_payload.get("params", {})
                if isinstance(params, dict):
                    actual_tool_name = params.get("name")
                    logger.debug(
                        "Extracted actual tool name for tools/call: '%s'", actual_tool_name
                    )

            # Recorded before the scope checks so a denied request still shows what it asked for.
            _mcp_trace_of(request).describe(
                request_payload,
                server=server_name,
                route=registration["route_mode"],
                protocol_version=request.headers.get("MCP-Protocol-Version"),
            )

            # Check if user has any scopes - if not, deny access (fail closed)
            if not user_scopes:
                logger.warning(
                    f"Access denied for user {hash_username(validation_result.get('username', ''))} to {server_name}.{method} (tool: {actual_tool_name}) - no scopes configured"
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Access denied to {server_name}.{method} - user has no scopes configured",
                    headers={
                        "Connection": "close",
                        **_mcp_denied_headers(
                            request_payload, DENIED_NO_SCOPES, method, actual_tool_name, server_name
                        ),
                    },
                )

            # The synthetic connect tool is checked as tools/list, only on a
            # direct route nginx asserted (see _scope_check_target).
            scope_method, scope_tool_name = _scope_check_target(
                server_name,
                method,
                actual_tool_name,
                direct_route=registration["route_mode"] == "direct",
            )
            if not await validate_server_tool_access(
                server_name,
                scope_method,
                scope_tool_name,
                user_scopes,
                is_http_verb=is_generic_request,
            ):
                logger.warning(
                    f"Access denied for user {hash_username(validation_result.get('username', ''))} to {server_name}.{method} (tool: {actual_tool_name})"
                )
                raise HTTPException(
                    status_code=403,
                    detail=f"Access denied to {server_name}.{method}",
                    headers={
                        "Connection": "close",
                        **_mcp_denied_headers(
                            request_payload, DENIED_BY_SCOPES, method, actual_tool_name, server_name
                        ),
                    },
                )
            logger.debug(
                "Scope validation passed for %s.%s (tool: %s)",
                server_name,
                method,
                actual_tool_name,
            )
        else:
            logger.debug("No server information available, skipping scope validation")

        # --- Resource-bound token enforcement ---
        # Resource-bound tokens carry the claims `token_kind: "resource"`,
        # `resource_type`, and `resource_id`. At the edge we:
        #   1. Refuse to let a resource-bound token reach endpoints that
        #      could escalate or bypass the binding
        #      (/api/tokens/generate, /api/admin/*, /api/search/*).
        #   2. Require the claims to match the (resource_type, resource_id)
        #      parsed from the request URL. Mismatch = 403.
        #
        # Every self-signed token this server mints since carries
        # a ``token_kind`` claim. Self-signed tokens WITHOUT the claim are
        # either artifacts that outlived their deployment or forged
        # attempts — neither is acceptable, so we reject hard.
        #
        # External IdP tokens (Cognito, Keycloak, Entra, Okta, Auth0) and
        # session-cookie authentication do NOT produce a self-signed JWT;
        # their ``validation_result["data"]`` does not contain
        # ``token_kind`` by design, and they flow through the
        # ``token_kind is None`` branch as unrestricted user tokens. The
        # rejection therefore gates on ``validation_method`` being the
        # self-signed method specifically — an external-IdP request without
        # a ``token_kind`` claim is the normal, permanent behavior, not a
        # legacy state.
        token_claims = validation_result.get("data") or {}
        token_kind = token_claims.get(TOKEN_KIND_CLAIM)
        validation_method = validation_result.get("method")
        if token_kind is None:
            if validation_method == AUTH_METHOD_SELF_SIGNED:
                logger.warning(
                    "Self-signed token without token_kind claim rejected "
                    f"for user {hash_username(validation_result.get('username') or '')} "
                    "(token_kind is required on every self-signed token)"
                )
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "Token is missing the required token_kind claim. "
                        "Re-issue the token from the current gateway."
                    ),
                    headers={"Connection": "close"},
                )
            # External IdP / session / static / federation: no token_kind
            # and never has been — treat as user token, no warning.
        elif token_kind == TokenKind.USER:
            # Explicit no-op branch for clarity: user-kind tokens have no
            # resource binding and reach the same enforcement path as a
            # legacy/external-IdP token.
            pass
        elif token_kind == TokenKind.RESOURCE:
            claim_type = token_claims.get(RESOURCE_TYPE_CLAIM)
            claim_id = token_claims.get(RESOURCE_ID_CLAIM)
            # Strip whitespace before the truthy check so a whitespace-only
            # claim (e.g. ``resource_id: "   "``) is reported as "missing
            # required claims" rather than giving a misleading
            # "does not permit this request" error downstream.
            if (
                not isinstance(claim_type, str)
                or not claim_type.strip()
                or not isinstance(claim_id, str)
                or not claim_id.strip()
            ):
                logger.warning(
                    f"Resource token for {hash_username(validation_result.get('username') or '')} "
                    "missing resource_type or resource_id claim"
                )
                raise HTTPException(
                    status_code=403,
                    detail="Resource-bound token is missing required claims",
                    headers={"Connection": "close"},
                )

            # Fail-closed if the edge did not forward the original URL.
            # Without it, we cannot determine which resource was requested,
            # so a resource-bound token must not be accepted blindly.
            if not original_url:
                logger.warning(
                    f"Resource token for {hash_username(validation_result.get('username') or '')} "
                    "rejected: X-Original-URL header missing from subrequest"
                )
                raise HTTPException(
                    status_code=403,
                    detail="Resource-bound token cannot be validated: request URL unavailable",
                    headers={"Connection": "close"},
                )

            # Not yet decoded on purpose: the resource_binding helpers canonicalize
            # it the way nginx does, so _canonical_request_path() here would decode
            # twice.
            request_path = _raw_request_path(original_url)
            if not check_resource_token_allowed(request_path, root_path=REGISTRY_ROOT_PATH):
                logger.warning(
                    f"Resource token for {hash_username(validation_result.get('username') or '')} "
                    f"rejected at blocked endpoint: {original_url}"
                )
                raise HTTPException(
                    status_code=403,
                    detail="Resource-bound tokens cannot access this endpoint",
                    headers={"Connection": "close"},
                )

            # Introspection endpoints on the allow-list (e.g. /api/auth/me)
            # are reachable by every token but do not classify to any
            # (type, id) — they are utility endpoints, not resources.
            # Accept here, before classification, so resource-bound tokens
            # can verify themselves without tripping the "unclassifiable"
            # check below.
            if is_resource_token_introspection_path(request_path, root_path=REGISTRY_ROOT_PATH):
                logger.info(f"Resource-bound token on introspection endpoint: {request_path}")
            else:
                classified = classify_request_url(request_path, root_path=REGISTRY_ROOT_PATH)
                # Only the generated internal /_vs_auth_* location can forward
                # this header: normal nginx /validate blocks clear it. Scope
                # authorization above still checks the REAL backend URL/body.
                # A virtual-bound resource token may reuse its verified ingress
                # identity at that backend hop, but only for its own parent URI.
                if virtual_original_url:
                    # virtual_original_url is non-empty only behind a current
                    # nginx template (_nginx_registration), and only the internal
                    # virtual-backend auth location asserts route mode "virtual".
                    parent_path = _raw_request_path(virtual_original_url)
                    parent = classify_request_url(parent_path, root_path=REGISTRY_ROOT_PATH)
                    if (
                        registration["route_mode"] != "virtual"
                        or not request.headers.get("X-Resolved-Upstream")
                        or parent is None
                        or parent[0] != ResourceType.VIRTUAL_SERVER
                        or classified is None
                        or classified[0] != ResourceType.SERVER
                    ):
                        raise HTTPException(
                            status_code=403,
                            detail="Virtual backend binding could not be validated",
                            headers={"Connection": "close"},
                        )
                    classified = parent
                if classified is None:
                    logger.warning(
                        f"Resource token for "
                        f"{hash_username(validation_result.get('username') or '')} "
                        f"could not classify request URL: {original_url}"
                    )
                    raise HTTPException(
                        status_code=403,
                        detail="Resource-bound token cannot be used on this endpoint",
                        headers={"Connection": "close"},
                    )

                req_type, req_id = classified
                # Compare normalized ids so the claim "foo" matches URL
                # "/foo". ResourceType inherits from str so req_type ==
                # claim_type compares string values.
                # Use the same normalizer mint-side uses, so the claim is
                # canonicalized identically on both ends (strips leading
                # AND trailing slashes). Mint-side normalization guarantees
                # the claim is already canonical, but re-normalizing at
                # the edge keeps the two paths symmetric and prevents a
                # future claim that slips through without canonicalization
                # from silently failing comparison.
                normalized_claim_id = normalize_resource_id(claim_id or "")
                if req_type.value != claim_type or req_id != normalized_claim_id:
                    # Keep the specific binding details in the server log
                    # for operational debugging, but return a generic
                    # client-facing error so a leaked token does not
                    # disclose the exact resource it was issued for.
                    logger.warning(
                        "Resource token binding mismatch for user "
                        f"{hash_username(validation_result.get('username') or '')}: "
                        f"claim={claim_type}:{normalized_claim_id}, "
                        f"request={req_type}:{req_id}"
                    )
                    raise HTTPException(
                        status_code=403,
                        detail="Resource-bound token does not permit this request",
                        headers={"Connection": "close"},
                    )
                logger.info(f"Resource-bound token match: {claim_type}:{normalized_claim_id}")
        else:
            # Unknown ``token_kind`` value. Only this code is supposed to
            # mint self-signed tokens (and it emits "user" or "resource").
            # Anything else came from a forged claim (the attacker would
            # need SECRET_KEY) or a future feature that has not yet been
            # taught how to enforce. Fail-closed so the failure mode of
            # an unexpected claim is "denied", not "silently admin".
            logger.warning(
                f"Unknown token_kind {token_kind!r} rejected for user "
                f"{hash_username(validation_result.get('username') or '')}"
            )
            raise HTTPException(
                status_code=403,
                detail="Token has an unrecognized token_kind claim",
                headers={"Connection": "close"},
            )

        # Rate limiting (issue #295): enforced AFTER authorization, keyed on the
        # validated-token identity. No-op unless RATE_LIMITING_ENABLED. Raises 429
        # on limit exceeded, which the outer 4xx handler re-raises as-is.
        await _enforce_rate_limit(validation_result, server_name, a2a_agent_path)

        # Prepare JSON response data
        response_data = {
            "valid": True,
            "username": validation_result.get("username") or "",
            "client_id": validation_result.get("client_id") or "",
            "scopes": user_scopes,
            "method": validation_result.get("method") or "",
            "groups": validation_result.get("groups", []),
            "server_name": server_name,
            "tool_name": tool_name,
        }
        if logger.isEnabledFor(logging.DEBUG):
            # The validation result nests the full claims dict (email/name/groups
            # under `data`); log only non-sensitive counts and claim NAMES.
            _result_data = validation_result.get("data")
            logger.debug(
                "Validation result summary: valid=%s, method=%s, group_count=%d, "
                "scope_count=%d, data_claim_names=%s",
                bool(validation_result.get("valid")),
                validation_result.get("method") or "unknown",
                len(validation_result.get("groups", []) or []),
                len(validation_result.get("scopes", []) or []),
                sorted(_result_data.keys()) if isinstance(_result_data, dict) else [],
            )
            logger.debug(
                "Response data being sent: valid=%s, user=%s, group_count=%d, "
                "scope_count=%d, server_name=%s",
                response_data["valid"],
                hash_username(response_data["username"]),
                len(response_data["groups"] or []),
                len(response_data["scopes"] or []),
                server_name,
            )

        # Log MCP server access event if this is an MCP request (has server_name)
        if server_name:
            duration_ms = (time.perf_counter() - start_time) * 1000
            mcp_logger = get_mcp_logger()
            if mcp_logger:
                try:
                    # Build identity from validation result
                    mcp_identity = Identity(
                        # Human-readable identity for the audit record
                        # (email -> preferred_username -> upn -> sub). The
                        # resolved claims are surfaced under
                        # validation_result["data"]; the auth/vault/OBO plumbing
                        # continues to key on `sub` via `username`, which this
                        # does not change.
                        username=_audit_identity_display(validation_result),
                        auth_method=validation_result.get("method") or "unknown",
                        # Most validators return `method`, not `provider`, so this
                        # falls back to the session's provider and then the
                        # configured IdP; see _audit_provider.
                        provider=_audit_provider(validation_result),
                        groups=validation_result.get("groups", []),
                        scopes=user_scopes,
                        is_admin=validation_result.get("is_admin", False),
                        credential_type="bearer_token" if authorization else "session_cookie",
                        # Durable + IdP claims (sub, oid+tid canonical id, upn,
                        # appid/azp) for correlation without an IdP reverse
                        # lookup. The `name` claim is deliberately excluded --
                        # see _audit_identity_claims. Optional; None for IdPs
                        # that omit them.
                        **_audit_identity_claims(validation_result),
                    )

                    # Build MCP server info
                    mcp_server = MCPServer(
                        name=server_name,
                        path=f"/{server_name}" if server_name else "/",
                        proxy_target=original_url or "",
                    )

                    # Log the MCP access event
                    await mcp_logger.log_mcp_access(
                        request_id=request_id,
                        identity=mcp_identity,
                        mcp_server=mcp_server,
                        request_body=body.encode("utf-8") if body else b"",
                        response_status="success",
                        duration_ms=duration_ms,
                        mcp_session_id=mcp_session_id,
                        transport="streamable-http",  # Default, could be extracted from request
                        client_ip=get_client_ip(request),
                        forwarded_for=request.headers.get("X-Forwarded-For"),
                        user_agent=request.headers.get("User-Agent"),
                        correlation_id=audit_correlation_id,
                    )
                    logger.debug(f"MCP access logged for {server_name}")
                except Exception as e:
                    # Don't fail the request if logging fails
                    logger.warning(f"Failed to log MCP access event: {e}")

        # Create JSON response with headers that nginx can use
        response = JSONResponse(content=response_data, status_code=200)

        # Set headers for nginx auth_request_set directives
        response.headers["X-User"] = validation_result.get("username") or ""
        response.headers["X-Username"] = validation_result.get("username") or ""
        response.headers["X-Client-Id"] = validation_result.get("client_id") or ""
        response.headers["X-Scopes"] = " ".join(user_scopes)
        response.headers["X-Auth-Method"] = validation_result.get("method") or ""
        response.headers["X-Server-Name"] = server_name or ""
        response.headers["X-Tool-Name"] = tool_name or ""
        # No X-Groups header: nothing downstream reads it (the registry takes
        # groups from the signed X-Internal-Token-Registry), and repeating the
        # group list doubled the auth_request response size (issue #1939).

        # Canonical egress principal method: cookie callers resolve to
        # "oauth2" (the session record's value), not the literal "session_cookie".
        # Both internal tokens stamp THIS so consent-write and vend-read agree.
        _canon_auth_method = canonical_auth_method(validation_result)
        # Canonical egress vault user id (OIDC sub). Both internal tokens stamp
        # THIS so the consent-write and vend paths key the vault on one value for
        # one human -- avoids the preferred_username-vs-sub divergence that made
        # the browser-consent and bearer-vend paths miss on Entra.
        _egress_user = _canonical_egress_user(validation_result)

        _attach_mcp_proxy_token(
            request,
            response,
            subject=validation_result.get("username") or "",
            scopes=user_scopes,
            server_name=server_name or "",
            auth_method=_canon_auth_method,
            egress_user=_egress_user,
            # Sign the audit identity resolved from the VERIFIED claims so the
            # mcp-proxy hop attributes its OBO mint record from this, not from
            # the raw ingress header it also receives. `request_id` rides along
            # as `rid` so that hop's token_mint record can be joined to the
            # mcp_server_access record this request writes above.
            audit_identity=_audit_identity_token_claim(validation_result, request_id),
            # Bind the bearer this request actually verified with an OBO-capable
            # IdP, so the hop's OBO cache never serves a token for a subject token
            # nobody verified (a cookie request's bearer header is never checked).
            obo_subject_sha256=(
                _obo_subject_digest(access_token)
                if auth_provider is not None
                and validation_result.get("method") in _OBO_SUBJECT_VERIFIED_METHODS
                else ""
            ),
        )

        # Generic-proxy hop token (proxied non-MCP entities). Keyed on the
        # SEPARATE X-Resolved-Generic-Upstream marker, so it fires only for
        # generic requests and never alongside the MCP mint (disjoint triggers ->
        # exactly one token). Wired ONLY here on the main 200-path: the static-
        # credential short-circuits above (federation-static / network-trusted)
        # never mint a generic token, since they run before the CSRF gate.
        _attach_generic_proxy_token(
            request,
            response,
            subject=validation_result.get("username") or "",
            scopes=user_scopes,
            entity_type=generic_proxy_kind,
            registered_path=generic_entity_path,
            http_method=original_method,
            streaming=generic_streaming,
            has_upstream_auth=generic_has_upstream_auth,
        )

        # Registry /api/ hop token. Discriminate cookie vs JWT-bearer: the cookie
        # sub-path has an opaque server-side session_id (the registry resolves live
        # groups from the session store, so the helper omits them from the token);
        # the JWT-bearer sub-path has no session row, so session_id is empty and the
        # registry uses the groups claim.
        _registry_session_id = ""
        if validation_result.get("method") == "session_cookie":
            _registry_session_id = (validation_result.get("data") or {}).get("session_id") or ""
        _attach_registry_ui_token(
            request,
            response,
            subject=validation_result.get("username") or "",
            session_id=_registry_session_id,
            groups=validation_result.get("groups", []),
            # Canonical: was validation_result["method"] (== "session_cookie"
            # for cookie users) while the registry overrides to "oauth2" -- the two
            # disagreed. Stamp the canonical value so they match.
            auth_method=_canon_auth_method,
            client_id=validation_result.get("client_id") or "",
            egress_user=_egress_user,
            provider=_registry_token_provider(validation_result),
        )

        return _enforce_validate_header_budget(
            response,
            validation_result.get("username") or "",
        )

    except ValueError as e:
        logger.warning(f"Token validation failed: {e}")
        # Log failed MCP access attempt
        if server_name_from_url:
            duration_ms = (time.perf_counter() - start_time) * 1000
            mcp_logger = get_mcp_logger()
            if mcp_logger:
                try:
                    mcp_identity = Identity(
                        username="anonymous",
                        auth_method="unknown",
                        credential_type="none",
                    )
                    mcp_server = MCPServer(
                        name=server_name_from_url,
                        path=f"/{server_name_from_url}",
                        proxy_target=original_url or "",
                    )
                    await mcp_logger.log_mcp_access(
                        request_id=request_id,
                        identity=mcp_identity,
                        mcp_server=mcp_server,
                        request_body=body.encode("utf-8") if body else b"",
                        response_status="error",
                        duration_ms=duration_ms,
                        mcp_session_id=mcp_session_id,
                        error_code=401,
                        error_message=str(e),
                        client_ip=get_client_ip(request),
                        forwarded_for=request.headers.get("X-Forwarded-For"),
                        user_agent=request.headers.get("User-Agent"),
                        correlation_id=audit_correlation_id,
                    )
                except Exception as log_err:
                    logger.warning(f"Failed to log MCP access error: {log_err}")
        raise HTTPException(
            status_code=401,
            # Generic detail: the ValueError can reveal token/IdP internals; it is
            # logged above.
            detail="Authentication failed",
            headers={"WWW-Authenticate": "Bearer", "Connection": "close"},
        )
    except HTTPException as e:
        # Keep the Graph-unavailable result distinct from invalid credentials
        # and an empty, successful membership lookup.
        if e.status_code == 503 and e.detail in {
            "Entra group lookup unavailable",
            "Entra group mappings unavailable",
        }:
            raise
        if 400 <= e.status_code < 500:
            raise
        # Already logged by _token_too_large; keep its detail and log it once.
        if e.status_code == 500 and e.detail == _TOKEN_TOO_LARGE_DETAIL:
            raise
        # For non-client HTTPExceptions, convert to 500
        logger.error(f"HTTP error during validation: {e}")
        raise HTTPException(
            status_code=500,
            detail="Internal validation error",
            headers={"Connection": "close"},
        )
    except Exception as e:
        logger.exception("Unexpected error during validation")
        raise HTTPException(
            status_code=500,
            detail="Internal validation error",
            headers={"Connection": "close"},
        )
    finally:
        pass


@app.get("/config")
async def get_auth_config():
    """Return the authentication configuration info"""
    try:
        auth_provider = get_auth_provider()
        provider_info = auth_provider.get_provider_info()

        if provider_info.get("provider_type") == "keycloak":
            return {
                "auth_type": "keycloak",
                "description": "Keycloak JWT token validation",
                "required_headers": ["Authorization: Bearer <token>"],
                "optional_headers": [],
                "provider_info": provider_info,
            }
        else:
            return {
                "auth_type": "cognito",
                "description": "Cognito JWT token validation",
                "required_headers": ["Authorization: Bearer <token>"],
                "optional_headers": [],
                "provider_info": provider_info,
            }
    except Exception as e:
        logger.exception("Error getting auth config")
        return {
            "auth_type": "unknown",
            "description": "Error getting provider config",
            "error": "Internal server error",
        }


_FEDERATION_TOKEN_ADMIN_PATH: str = "/admin/federation-token"


async def _audit_federation_token_admin(
    request: Request,
    started: float,
    action: str,
    status_code: int,
    reason: str | None = None,
) -> None:
    """Record a POST /admin/federation-token attempt in the durable audit store.

    The route authenticates the shared REGISTRY_API_TOKEN, not a person, so the
    record names that credential class. nginx never proxies this route: callers
    reach the auth server's port directly, so ``X-Real-IP`` and
    ``X-Forwarded-For`` hold whatever the caller sent. The client IP is
    therefore the socket peer, which uvicorn rewrites only for a peer listed in
    ``--forwarded-allow-ips``. Never records token material.

    Written like the token-mint record: the operator audit stream plus the
    audit collection. A failure is logged and counted, never raised.

    Args:
        request: The incoming request.
        started: ``time.perf_counter()`` when the handler began.
        action: ``rotate``, ``revoke``, or ``unknown`` before authentication.
        status_code: The HTTP status the handler returns.
        reason: Why the call was denied or rejected, if it was.
    """
    authenticated = status_code not in (401, 403)
    outcome = "success" if status_code < 400 else ("rejected" if authenticated else "denied")
    try:
        record = audit_models.RegistryApiAccessRecord(
            timestamp=datetime.now(UTC),
            request_id=new_audit_request_id(),
            identity=audit_models.Identity(
                username="registry_api_token" if authenticated else "anonymous",
                auth_method="registry_api_token" if authenticated else "anonymous",
                is_admin=authenticated,
                credential_type=(
                    "bearer_token" if request.headers.get("Authorization") else "none"
                ),
            ),
            request=audit_models.Request(
                method=request.method,
                path=_FEDERATION_TOKEN_ADMIN_PATH,
                client_ip=request.client.host if request.client else "unknown",
                user_agent=request.headers.get("User-Agent"),
            ),
            response=audit_models.Response(
                status_code=status_code,
                duration_ms=(time.perf_counter() - started) * 1000,
            ),
            action=audit_models.Action(
                operation=action,
                resource_type="federation",
                resource_id="federation_static_token",
                description=f"Federation static token {action}: {outcome}",
                metadata={
                    "outcome": outcome,
                    "reason": reason,
                    "static_token_auth_enabled": FEDERATION_STATIC_TOKEN_AUTH_ENABLED,
                },
            ),
            authorization=audit_models.Authorization(
                decision="ALLOW" if authenticated else "DENY",
                required_permission="registry_api_token",
            ),
        )
        emit_audit_event(record)

        audit_logger = get_audit_logger()
        if audit_logger is not None:
            await audit_logger.log_event(record)
    except Exception:
        audit_integrity_degraded_total.add(1, {"reason": "record_dropped"})
        logger.warning("Failed to emit federation-token audit record", exc_info=True)


@app.post("/admin/federation-token")
async def manage_federation_token(request: Request):
    """Revoke or rotate federation static token at runtime.

    Requires the admin static token (REGISTRY_API_TOKEN) for authentication.
    Every attempt, including denied ones, is recorded in the audit store.
    """
    global FEDERATION_STATIC_TOKEN, FEDERATION_STATIC_TOKEN_AUTH_ENABLED

    started = time.perf_counter()

    # Authenticate with admin token
    authorization = request.headers.get("Authorization", "")
    if not authorization.startswith("Bearer "):
        await _audit_federation_token_admin(request, started, "unknown", 401, "missing_bearer")
        return JSONResponse(
            content={"detail": "Bearer token required"},
            status_code=401,
        )

    bearer_token = authorization[len("Bearer ") :].strip()
    if not REGISTRY_API_TOKEN or not hmac.compare_digest(bearer_token, REGISTRY_API_TOKEN):
        await _audit_federation_token_admin(request, started, "unknown", 403, "invalid_admin_token")
        return JSONResponse(
            content={"detail": "Admin token required"},
            status_code=403,
        )

    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict):
        await _audit_federation_token_admin(request, started, "unknown", 400, "invalid_body")
        return JSONResponse(
            content={"detail": "Request body must be a JSON object"},
            status_code=400,
        )
    new_token = body.get("new_token")

    # A rotated token arms the same privileged static credential as startup, so
    # it must clear the same strength bar. Run it through the canonical validator
    # (rejects too-short AND known-weak/placeholder values, weak-check before
    # length) rather than a bare length check -- otherwise an admin could rotate
    # to a long-but-well-known placeholder and silently undo the startup
    # hardening.
    if new_token:
        try:
            new_token = validate_signing_secret(
                new_token,
                "FEDERATION_STATIC_TOKEN",
                required=True,
            )
        except RuntimeError as e:
            await _audit_federation_token_admin(request, started, "rotate", 400, "weak_token")
            return JSONResponse(
                content={
                    "detail": (
                        f"{e} "
                        'Generate with: python3 -c "import secrets; print(secrets.token_urlsafe(32))"'
                    )
                },
                status_code=400,
            )

    if new_token:
        FEDERATION_STATIC_TOKEN = new_token
        FEDERATION_STATIC_TOKEN_AUTH_ENABLED = True
        logger.info("Federation static token rotated via admin API")
        await _audit_federation_token_admin(request, started, "rotate", 200)
        return {
            "action": "rotated",
            "message": (
                "Federation static token rotated. "
                "WARNING: This is an in-memory change only. Update FEDERATION_STATIC_TOKEN "
                "in your .env file or container environment for persistence across restarts."
            ),
        }
    else:
        FEDERATION_STATIC_TOKEN = ""  # nosec B105 - Intentional token revocation, clearing the variable
        FEDERATION_STATIC_TOKEN_AUTH_ENABLED = False
        logger.info("Federation static token revoked via admin API")
        await _audit_federation_token_admin(request, started, "revoke", 200)
        return {
            "action": "revoked",
            "message": (
                "Federation static token revoked. Federation endpoints now require OAuth2 JWT. "
                "WARNING: This is an in-memory change only. Update your .env file or container "
                "environment to set FEDERATION_STATIC_TOKEN_AUTH_ENABLED=false for persistence "
                "across restarts."
            ),
        }


async def _emit_token_mint_audit(
    request_id: str,
    correlation_id: str | None,
    # `object`, not `str`: both identity values are IdP-claim-derived at several
    # call sites, and their shape is the IdP's choice (see _claim_str).
    username: object,
    auth_method: str,
    provider: str | None,
    internal_caller: str,
    token_kind: str,
    resource_type: str | None,
    resource_id: str | None,
    token_path: str,
    requested_scopes: list[str],
    expires_in_seconds: int | None,
    outcome: str,
    failure_reason: str | None = None,
    display_username: object = None,
    identity_claims: dict | None = None,
) -> None:
    """Emit a token-mint audit record and increment the mint metric.

    ``username`` is what the record's DEPRECATED ``username_hash`` is derived
    from. ``display_username`` is the raw, human-readable identity stored in the
    new ``username`` field (email -> preferred_username -> sub); when omitted it
    falls back to ``username`` (already human-readable on most mint paths).

    BOTH go through ``_claim_str`` here -- this is the ONE cap and the ONE
    coercion for this stream, so no mint site can reintroduce the drop. Hash
    values for real principals are unchanged (every identifier is far below
    ``_MAX_AUDIT_CLAIM_LEN``); a value that exceeds the cap is truncated before
    hashing, which is strictly better than the previous behaviour of raising
    inside the best-effort block below and losing the whole record.

    ``identity_claims`` are the durable/IdP identity claims (``subject``,
    ``canonical_id``, ``principal_name``, ``object_id``, ``tenant_id``,
    ``app_id``) stored as top-level record fields, so an operator can correlate
    an opaque subject back to a user on this stream too. Callers MUST derive them
    from verified claims (see ``_audit_identity_from_token``); omit for mint
    paths that have none.

    Best-effort: any failure here is logged and swallowed so token minting is
    never broken by observability.
    """
    try:
        token_mint_total.add(
            1,
            {
                "token_kind": token_kind,
                "resource_type": resource_type or "none",
                "token_path": token_path,
                "outcome": outcome,
            },
        )
    except Exception:
        logger.debug("token_mint metric increment failed", exc_info=True)

    try:
        # A multivalued IdP mapper (Keycloak `email`/`username` emitted as a JSON
        # array) or a numeric directory id reaches here as a non-str: unguarded it
        # raises in `hash_username` (a list has no `.encode`) or in Pydantic (both
        # fields are typed `str`), and the `except` below then swallows the
        # exception -- dropping the ENTIRE audit record while the mint itself
        # succeeds. Coerce once, here, for every call site.
        hash_source = _claim_str(username) or ""
        record = TokenMintAuditRecord(
            request_id=request_id,
            correlation_id=correlation_id,
            username=_claim_str(display_username) or hash_source or "anonymous",
            username_hash=hash_username(hash_source),
            auth_method=auth_method,
            provider=provider,
            internal_caller=internal_caller,
            token_kind=token_kind,
            resource_type=resource_type,
            resource_id=resource_id,
            token_path=token_path,
            requested_scopes=requested_scopes,
            expires_in_seconds=expires_in_seconds,
            outcome=outcome,
            failure_reason=failure_reason,
            **{key: value for key, value in (identity_claims or {}).items() if value},
        )
        emit_audit_event(record)

        audit_logger = get_audit_logger()
        if audit_logger is not None:
            await audit_logger.log_event(record)
    except Exception:
        # The mint is already done; the record is not. Count it so the loss is
        # rate-alertable instead of living only in a log line.
        audit_integrity_degraded_total.add(1, {"reason": "record_dropped"})
        logger.warning("Failed to emit token-mint audit record", exc_info=True)


def _validate_context_group_scope_shape(
    user_context: dict[str, Any],
) -> None:
    """Fail closed on a malformed groups/scopes shape in a mint request body.

    The internal mint endpoint stamps ``groups`` and ``scopes`` from the request
    body straight into the minted JWT. The body is only reachable to a caller
    holding the internal signing key, but we still refuse to mint from a
    structurally ambiguous context rather than coerce it: ``groups`` and
    ``scopes`` must each be a list of non-empty strings when present. A scalar,
    ``None`` element, or non-string entry is rejected (a coerced
    ``groups: "admin"`` string would otherwise be iterated character-by-character
    downstream). Missing keys are allowed (they default to empty).

    Raises:
        HTTPException: 400 if either field is present but not a list of strings.
    """
    for field in ("groups", "scopes"):
        value = user_context.get(field)
        if value is None:
            continue
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise HTTPException(
                status_code=400,
                detail=f"user_context.{field} must be a list of non-empty strings",
                headers={"Connection": "close"},
            )


async def _reconcile_context_against_session(
    user_context: dict[str, Any],
) -> tuple[list[str], list[str], str, bool]:
    """Reconcile a mint request's groups/scopes against the authoritative session.

    The mint endpoint receives the caller-supplied ``user_context`` in the
    request body. When that context carries a ``session_id``, we do not trust the
    body's groups/scopes: we resolve the session from the authoritative session
    store and reconcile against the groups persisted there at login. The minted
    token then reflects the session's groups (and scopes derived from them), and
    a body that tries to claim a privileged group the session does not hold is
    rejected outright rather than silently minted. This binds a session-backed
    mint to what the user actually had, closing the forged-context path for the
    session-backed case.

    When no ``session_id`` is present (pure internal / M2M callers with no
    session-backed source), the body's own groups/scopes are used unchanged --
    that trust boundary is explicit and documented; the caller already holds the
    internal signing key.

    Returns:
        Tuple ``(groups, scopes, egress_user, entra_graph_groups_resolved)``.
        ``egress_user`` is the session's vault key, read through
        ``session_vault_user_id`` like every other reader of a session's key,
        including a username fallback key the login stored for a subject-less
        session, so a token minted from that session vends what its browser
        consented. Without a session it is the body's value, or ``""`` when that
        is fallback-shaped or not a string: only a session's stored key may be a
        fallback key. The Graph marker comes only from a resolved Entra session;
        a caller-supplied context cannot assert it.

    Raises:
        HTTPException: 403 if the body claims a privileged group the resolved
            session does not hold, or 401 if the session_id cannot be resolved.
    """
    body_groups = list(user_context.get("groups") or [])
    body_scopes = list(user_context.get("scopes") or [])

    session_id = user_context.get("session_id")
    if not session_id:
        # No authoritative session-backed source for this caller. Trust boundary
        # is the internal-JWT gate + validate_scope_subset; use the body as-is.
        # A non-session caller may still assert its canonical egress id in the
        # body (explicit trust boundary); absent that there is no OIDC sub to key.
        # A fallback-shaped or non-string value is dropped (never coerced): only
        # a session's stored key may be a fallback key, and _canonical_egress_user
        # trusts a fallback-shaped egress_user on a minted token for that reason.
        body_subject = user_context.get("egress_user") or user_context.get("subject") or ""
        if not isinstance(body_subject, str) or is_fallback_shaped(body_subject):
            body_subject = ""
        return body_groups, body_scopes, body_subject, False

    from session_store import resolve_session

    session_data = await resolve_session(session_id)
    if not session_data:
        # A session_id was supplied but does not resolve to a live session ->
        # fail closed rather than fall back to trusting the body.
        raise HTTPException(
            status_code=401,
            detail="Session could not be resolved for token mint",
            headers={"Connection": "close"},
        )

    session_groups = list(session_data.get("groups") or [])
    session_group_set = set(session_groups)

    # A body may not claim any privileged group the session does not hold.
    forged_privileged = (set(body_groups) & _A2A_ADMIN_MARKERS) - session_group_set
    if forged_privileged:
        logger.warning(
            "Refusing token mint: request claimed privileged group(s) %s not held by session for '%s'",
            sorted(forged_privileged),
            hash_username(session_data.get("username") or ""),
        )
        raise HTTPException(
            status_code=403,
            detail="Requested groups exceed the session's granted groups",
            headers={"Connection": "close"},
        )

    # Mint the intersection of requested and session-held groups so the token can
    # never exceed the session, then derive scopes from the reconciled groups.
    if body_groups:
        reconciled_groups = [g for g in body_groups if g in session_group_set]
    else:
        reconciled_groups = session_groups
    reconciled_scopes = await map_groups_to_scopes(reconciled_groups)
    # The key the login stored on the session, a fallback key included; the
    # vend and the browser-consent path read the same session through
    # session_vault_user_id, so the token vends what that browser consented.
    session_egress_user = session_vault_user_id(session_data)
    return (
        reconciled_groups,
        reconciled_scopes,
        session_egress_user,
        session_data.get("provider") == "entra"
        and session_data.get("entra_graph_groups_resolved") is True,
    )


@internal_router.post("/tokens", response_model=GenerateTokenResponse)
async def generate_user_token(
    body: GenerateTokenRequest,
    caller: str = Depends(validate_internal_auth),
):
    """
    Generate or refresh a JWT token for a user.

    This endpoint supports two modes:
    1. If user has stored OAuth tokens (from login), refresh them if needed and return
    2. Otherwise, fall back to generating M2M token using client credentials

    This is an internal API endpoint meant to be called only by the registry service.
    The generated token will have the same or fewer privileges than the user currently has.

    Authentication is enforced at the router level: every route on
    ``internal_router`` requires a Bearer JWT signed with the shared
    ``SECRET_KEY`` (see ``registry.auth.internal.generate_internal_token``).
    The ``caller`` parameter re-declares the same dependency so the
    identity is available for audit logging and the Authorization
    header appears in OpenAPI. FastAPI caches per-request dependencies,
    so the JWT is validated exactly once.

    Args:
        body: Token generation request containing user context and requested scopes
        caller: Identity of the trusted internal service that signed the request

    Returns:
        JWT token with expiration info (either refreshed user token or M2M token)

    Raises:
        HTTPException: 401 if internal auth is missing/invalid; 400/403/429 for
            request validation / permission / rate-limit failures.
    """
    logger.info(f"/internal/tokens call from '{caller}'")

    request = body  # keep the existing variable name used throughout the body
    mint_request_id = str(uuid.uuid4())
    correlation_id = sanitize_correlation_id(request.correlation_id)

    # Initialize audit context up front so the unexpected-error handler can
    # reference these directly instead of introspecting locals(). They are
    # overwritten with the real values once the user context is parsed below.
    username = "unknown"
    auth_method = "unknown"
    provider = None
    # Human-readable identity for the audit record; initialized before the try
    # so the unexpected-error handler can reference it even if the failure
    # happens before user_context is parsed.
    audit_display_username = "unknown"

    try:
        # Extract user context
        user_context = request.user_context
        # Fail closed on a structurally ambiguous groups/scopes shape before any
        # of it is trusted for scope-subset checks or stamped into a JWT.
        _validate_context_group_scope_shape(user_context)
        username = user_context.get("username")
        user_scopes = user_context.get("scopes", [])
        # Human-readable identity for the audit record, resolved by the ONE audit
        # display helper (email -> preferred_username -> upn -> username -> sub,
        # every candidate capped and coerced by _claim_str). The mint body is the
        # shape that helper reads: the caller-supplied claims live under `data`
        # and the resolved login handle at the top level. This adds `upn`/`sub` as
        # fallbacks after the three keys the mint path resolved before -- a
        # superset in the same precedence order, so no existing value changes.
        # `username` still drives the deprecated username_hash and all
        # auth/vault logic unchanged.
        audit_display_username = _audit_identity_display(
            {"data": user_context, "username": username}
        )

        if not username:
            raise HTTPException(
                status_code=400,
                detail="Username is required in user context",
                headers={"Connection": "close"},
            )

        # Check rate limiting
        if not check_rate_limit(username):
            await _emit_token_mint_audit(
                request_id=mint_request_id,
                correlation_id=correlation_id,
                username=username,
                display_username=audit_display_username,
                auth_method=user_context.get("auth_method", "unknown"),
                provider=user_context.get("provider"),
                internal_caller=caller,
                token_kind=(TokenKind.RESOURCE.value if request.resource else TokenKind.USER.value),
                resource_type=(request.resource.type.value if request.resource else None),
                resource_id=(request.resource.id if request.resource else None),
                token_path="unknown",  # nosec B106 - audit metadata label, not a credential
                requested_scopes=request.requested_scopes,
                expires_in_seconds=None,
                outcome="failure",
                failure_reason="rate_limited",
            )
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded. Maximum {MAX_TOKENS_PER_USER_PER_HOUR} tokens per hour.",
                headers={"Connection": "close"},
            )

        # Use user's current scopes if no specific scopes requested
        requested_scopes = request.requested_scopes if request.requested_scopes else user_scopes

        # Validate that requested scopes are subset of user's current scopes
        if not validate_scope_subset(user_scopes, requested_scopes):
            invalid_scopes = set(requested_scopes) - set(user_scopes)
            raise HTTPException(
                status_code=403,
                detail=f"Requested scopes exceed user permissions. Invalid scopes: {list(invalid_scopes)}",
                headers={"Connection": "close"},
            )

        # Check if user has stored OAuth tokens from their login session
        provider = user_context.get("provider")
        auth_method = user_context.get("auth_method")
        user_email = user_context.get("email", "")

        # Reconcile the caller-supplied groups/scopes against the authoritative
        # session store when a session_id is present, so a forged body cannot
        # inject groups/scopes the session never granted. When no session_id is
        # present the body is used as-is (explicit, documented trust boundary).
        (
            user_groups,
            reconciled_scopes,
            egress_user,
            entra_graph_groups_resolved,
        ) = await _reconcile_context_against_session(user_context)
        # Re-narrow the requested scopes to what the reconciled context allows so
        # a session-backed mint can never exceed the session's granted scopes.
        requested_scopes = [s for s in requested_scopes if s in set(reconciled_scopes)]

        logger.info(
            f"Token request for user '{hash_username(username)}': "
            f"auth_method={auth_method}, provider={provider}, "
            f"groups={user_groups}, scopes={requested_scopes}"
        )

        # For OAuth and network-trusted users, generate a self-signed JWT with their identity and groups
        # This token is issued by our auth server and can be verified using SECRET_KEY
        if auth_method in ("oauth2", "network-trusted"):
            logger.info(
                f"Generating self-signed JWT for {auth_method} user '{hash_username(username)}' "
                f"with groups: {user_groups}"
            )

            current_time = int(time.time())
            # Honour the caller's requested lifetime, clamped to the server-wide
            # maximum (#889). Values <= 0 or above the cap are silently clamped;
            # omitted values fall back to the configured default
            # (MCP_TOKEN_DEFAULT_TTL_HOURS, default 8h). The cap
            # (MCP_TOKEN_MAX_TTL_HOURS, default 24h) is itself bounded to a 7-day
            # absolute ceiling by settings (#1477). Guard against a
            # default-above-max misconfiguration so the ceiling always wins.
            effective_hours = min(
                max(request.expires_in_hours, 1),
                MAX_TOKEN_LIFETIME_HOURS,
            )
            expires_in = effective_hours * 3600
            if request.expires_in_hours != DEFAULT_TOKEN_LIFETIME_HOURS:
                logger.info(
                    f"Token lifetime: requested={request.expires_in_hours}h, "
                    f"effective={effective_hours}h (max={MAX_TOKEN_LIFETIME_HOURS}h)"
                )

            # Build JWT claims
            jwt_claims = {
                "iss": JWT_ISSUER,
                "aud": _USER_JWT_AUDIENCE,
                "sub": username,
                "preferred_username": username,
                "email": user_email,
                "groups": user_groups,
                "scope": " ".join(requested_scopes) if requested_scopes else "",
                "token_use": "access",
                "auth_method": auth_method,
                "provider": provider,
                "iat": current_time,
                "exp": current_time + expires_in,
                "description": request.description,
                TOKEN_KIND_CLAIM: (
                    TokenKind.RESOURCE.value if request.resource else TokenKind.USER.value
                ),
            }
            if entra_graph_groups_resolved:
                jwt_claims["entra_graph_groups_resolved"] = True

            # Canonical egress vault id (the key stored on the session, read
            # through session_vault_user_id, a username fallback key included).
            # This token's ``sub`` is the login username, which is NOT what the
            # egress vault keys on; stamp the session's key as ``egress_user`` so
            # a bearer minted here vends against the SAME id the browser-consent
            # path wrote (see _canonical_egress_user). Omitted when the session
            # owns no key (a session record without a stored key, or a non-session
            # caller that asserted none or a fallback-shaped one) -- the per-user
            # vend then refuses the token rather than key the vault on its
            # username ``sub``.
            if egress_user:
                jwt_claims["egress_user"] = egress_user

            # For resource-bound tokens, add resource_type and resource_id
            # claims. Authorization that the user can reach this resource is
            # expected to have already been performed by the caller (registry)
            # before this endpoint was invoked (see
            # registry/api/server_routes.py::/tokens/generate).
            if request.resource:
                jwt_claims[RESOURCE_TYPE_CLAIM] = request.resource.type.value
                jwt_claims[RESOURCE_ID_CLAIM] = request.resource.id
                logger.info(
                    f"Minting resource-bound token for user '{hash_username(username)}': "
                    f"type={request.resource.type.value}, id={request.resource.id}"
                )

            # Sign the JWT with our SECRET_KEY
            access_token = jwt.encode(jwt_claims, SECRET_KEY, algorithm="HS256")

            logger.info(
                f"Generated self-signed JWT for user '{hash_username(username)}', "
                f"expires in {expires_in} seconds"
            )

            await _emit_token_mint_audit(
                request_id=mint_request_id,
                correlation_id=correlation_id,
                username=username,
                display_username=audit_display_username,
                auth_method=auth_method,
                provider=provider,
                internal_caller=caller,
                token_kind=(TokenKind.RESOURCE.value if request.resource else TokenKind.USER.value),
                resource_type=(request.resource.type.value if request.resource else None),
                resource_id=(request.resource.id if request.resource else None),
                token_path="self_signed",  # nosec B106 - audit metadata label, not a credential
                requested_scopes=requested_scopes,
                expires_in_seconds=expires_in,
                outcome="success",
            )

            return GenerateTokenResponse(
                access_token=access_token,
                refresh_token=None,
                expires_in=expires_in,
                refresh_expires_in=0,
                scope=" ".join(requested_scopes) if requested_scopes else "openid profile email",
                issued_at=current_time,
                description=request.description,
            )

        # Fall back to M2M token using client credentials flow
        try:
            auth_provider = get_auth_provider()
            provider_info = auth_provider.get_provider_info()
            provider_type = provider_info.get("provider_type", "unknown")

            logger.info(
                f"Generating M2M token for user '{hash_username(username)}' using {provider_type}"
            )

            if provider_type == "keycloak":
                # Request token from Keycloak using M2M client credentials
                token_data = auth_provider.get_m2m_token(scope="openid email profile")
            elif provider_type == "entra":
                # Request token from Entra ID using client credentials
                token_data = auth_provider.get_m2m_token()
            else:
                raise HTTPException(
                    status_code=500,
                    detail=f"Token generation not supported for provider: {provider_type}",
                    headers={"Connection": "close"},
                )

            access_token = token_data.get("access_token")
            refresh_token_value = token_data.get("refresh_token")
            expires_in = token_data.get("expires_in", 300)
            refresh_expires_in = token_data.get("refresh_expires_in", 0)
            scope = token_data.get("scope", "openid email profile")

            if not access_token:
                raise ValueError(f"No access token returned from {provider_type}")

            current_time = int(time.time())

            logger.info(
                f"Generated {provider_type} M2M token for user '{hash_username(username)}' "
                f"with scopes: {requested_scopes}, expires in {expires_in} seconds"
            )

            await _emit_token_mint_audit(
                request_id=mint_request_id,
                correlation_id=correlation_id,
                username=username,
                display_username=audit_display_username,
                auth_method=auth_method or "m2m",
                provider=provider,
                internal_caller=caller,
                token_kind="user",  # nosec B106 - audit metadata label, not a credential
                resource_type=None,
                resource_id=None,
                token_path="m2m",
                requested_scopes=requested_scopes,
                expires_in_seconds=expires_in,
                outcome="success",
            )

            return GenerateTokenResponse(
                access_token=access_token,
                refresh_token=refresh_token_value,
                expires_in=expires_in,
                refresh_expires_in=refresh_expires_in,
                scope=scope,
                issued_at=current_time,
                description=request.description,
            )

        except ValueError as e:
            logger.error(f"Token generation failed: {e}")
            await _emit_token_mint_audit(
                request_id=mint_request_id,
                correlation_id=correlation_id,
                username=username,
                display_username=audit_display_username,
                auth_method=auth_method or "m2m",
                provider=provider,
                internal_caller=caller,
                token_kind="user",  # nosec B106 - audit metadata label, not a credential
                resource_type=None,
                resource_id=None,
                token_path="m2m",
                requested_scopes=requested_scopes,
                expires_in_seconds=None,
                outcome="failure",
                failure_reason="provider_error",
            )
            raise HTTPException(
                status_code=500,
                # Generic detail: the internal error is logged above.
                detail="Failed to generate token",
                headers={"Connection": "close"},
            )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error generating token: {e}")
        await _emit_token_mint_audit(
            request_id=mint_request_id,
            correlation_id=correlation_id,
            username=username,
            display_username=audit_display_username,
            auth_method=auth_method,
            provider=provider,
            internal_caller=caller,
            token_kind="unknown",  # nosec B106 - audit metadata label, not a credential
            resource_type=None,
            resource_id=None,
            token_path="unknown",  # nosec B106 - audit metadata label, not a credential
            requested_scopes=[],
            expires_in_seconds=None,
            outcome="failure",
            failure_reason="unexpected_error",
        )
        raise HTTPException(
            status_code=500,
            detail="Internal error generating token",
            headers={"Connection": "close"},
        )


@internal_router.post("/reload-scopes")
async def reload_scopes(caller_identity: str = Depends(validate_internal_auth)):
    """
    Reload the scopes configuration.

    Authentication is enforced at the router level (see
    ``internal_router``): the caller must present a Bearer JWT signed
    with the shared ``SECRET_KEY``. Re-declaring the dependency here
    surfaces the caller identity for audit logging without re-validating
    the JWT (FastAPI caches per-request dependencies).
    """
    logger.info(f"Reload-scopes authorized via JWT for: {caller_identity}")

    # Reload the scopes configuration
    global SCOPES_CONFIG
    try:
        SCOPES_CONFIG = await reload_scopes_config()
        logger.info(f"Successfully reloaded scopes configuration by '{caller_identity}'")

        # Rebuild static token map so per-key scopes pick up any
        # group-to-scope mapping changes that triggered this reload.
        await _build_static_token_map()

        return JSONResponse(
            status_code=200,
            content={
                "message": "Scopes configuration reloaded successfully",
                "timestamp": datetime.utcnow().isoformat(),
                "group_mappings_count": len(SCOPES_CONFIG.get("group_mappings", {})),
            },
        )
    except Exception as e:
        logger.error(f"Failed to reload scopes configuration: {e}")
        raise HTTPException(status_code=500, detail="Failed to reload scopes configuration")


# Mount the /internal/* router. All routes registered on
# ``internal_router`` inherit the signed-Bearer authentication
# requirement via its router-level dependency; mounting it here keeps
# the gate co-located with the handlers it protects.
app.include_router(internal_router)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Simplified Auth Server")

    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("AUTH_SERVER_HOST", "127.0.0.1"),  # nosec B104
        help="Host for the server to listen on (default: 127.0.0.1, override with AUTH_SERVER_HOST env var)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8888,
        help="Port for the server to listen on (default: 8888)",
    )

    parser.add_argument(
        "--region",
        type=str,
        default="us-east-1",
        help="Default AWS region (default: us-east-1)",
    )

    return parser.parse_args()


def main():
    """Run the server"""
    args = parse_arguments()

    # Update global validator with default region
    global validator
    validator = SimplifiedCognitoValidator(region=args.region)

    logger.info(f"Starting simplified auth server on {args.host}:{args.port}")
    logger.info(f"Default region: {args.region}")

    # Loopback-only: trust forwarded headers only from a local peer so
    # request.client can never be set from a caller-supplied X-Forwarded-For.
    # See docker/auth-entrypoint.sh for the full rationale.
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        proxy_headers=True,
        forwarded_allow_ips="127.0.0.1,::1",
    )


if __name__ == "__main__":
    main()


def _entra_enabled() -> bool:
    """Read ENTRA_ENABLED without letting a malformed value stop other providers.

    This runs at import time for every deployment, including ones that use
    Keycloak, Okta or another provider. An unrecognized value is logged and
    treated as disabled, so Entra logins stay unavailable (closed) while the
    other providers keep working.

    Returns:
        True when Entra is enabled.
    """
    raw = os.environ.get("ENTRA_ENABLED", "false").strip().lower()
    if raw in _ENTRA_ENABLED_TRUE:
        return True
    if raw not in _ENTRA_ENABLED_FALSE:
        logger.error(
            "ENTRA_ENABLED=%r is not a recognized boolean; treating Entra as disabled. "
            "Use true or false.",
            raw,
        )
    return False


def _resolve_okta_endpoints(
    config: dict,
) -> None:
    """Point the Okta login at the authorization server OktaProvider validates against.

    With OKTA_AUTH_SERVER_ID set, OktaProvider accepts only tokens from that
    custom authorization server. A login sent to the org server returns an
    id_token with another issuer and signing keys, and every login fails. Both
    now take their endpoints from ``okta_oauth2_base_url``.

    Args:
        config: The parsed ``oauth2_providers.yml``; its Okta URLs are updated in place.
    """
    okta = config.get("providers", {}).get("okta")
    okta_domain = os.environ.get("OKTA_DOMAIN", "")
    if not okta or not okta_domain:
        return
    from providers.okta import okta_oauth2_base_url

    base = okta_oauth2_base_url(okta_domain, os.environ.get("OKTA_AUTH_SERVER_ID", ""))
    for field in ("auth_url", "token_url", "user_info_url", "logout_url"):
        if field in okta:
            okta[field] = Template(okta[field]).safe_substitute(OKTA_OAUTH2_BASE_URL=base)


def _oidc_enabled() -> bool:
    """Whether the generic OIDC browser login is enabled (``OIDC_ENABLED``)."""
    return os.environ.get("OIDC_ENABLED", "false").strip().lower() == "true"


def _resolve_oidc_endpoints(
    config: dict,
) -> None:
    """Fill the generic OIDC login entry from the issuer's discovery document.

    Runs only when ``OIDC_ENABLED`` is true, and then fails loud: a login that
    cannot reach discovery, or a discovery document whose ``issuer`` differs
    from ``OIDC_ISSUER``, stops startup instead of producing a login page
    whose button fails. Also sets the requested scopes from ``OIDC_SCOPES``
    and the token endpoint client authentication method.

    Args:
        config: The parsed ``oauth2_providers.yml``; its ``oidc`` entry is updated in place.

    Raises:
        ValueError: OIDC is enabled but its configuration or discovery is unusable.
    """
    oidc = config.get("providers", {}).get("oidc")
    if not oidc or not _oidc_enabled():
        return
    from providers.factory import _create_oidc_provider

    provider = _create_oidc_provider()
    oidc["auth_url"] = provider.auth_url
    oidc["token_url"] = provider.token_url
    oidc["user_info_url"] = provider.userinfo_url
    try:
        oidc["logout_url"] = provider.logout_url
    except ValueError:
        # RP-initiated logout is optional; without it logout is local only.
        oidc["logout_url"] = ""
    oidc["token_endpoint_auth_method"] = provider.token_endpoint_auth_method()
    oidc["scopes"] = list(provider.scopes)


# The one session key oauth2_providers.yml ships, as shipped. It expands to
# SESSION_COOKIE_DOMAIN, so it cannot disagree with the domain the login uses.
_SESSION_DOMAIN_PLACEHOLDER: str = "${SESSION_COOKIE_DOMAIN}"
# Every session cookie key an edited yml may still set, with what decides it now.
_IGNORED_SESSION_KEYS: dict[str, str] = {
    "secure": "set SESSION_COOKIE_SECURE",
    "max_age_seconds": "set SESSION_MAX_AGE_SECONDS",
    "cookie_name": "set SESSION_COOKIE_NAME",
    "domain": "set SESSION_COOKIE_DOMAIN",
    "samesite": "always SameSite=Lax",
    "httponly": "always HttpOnly",
}


def _check_provider_session_block(
    oauth2_config: dict[str, Any],
) -> None:
    """Refuse an oauth2_providers.yml ``session`` block that sets a cookie key the login ignores.

    The shared settings are the one source of the session cookie, and SameSite
    and HttpOnly are fixed, so a yml value would be ignored without notice.
    The yml ships in the image and no deployment surface mounts it, so only an
    operator who mounts an edited copy reaches this. The shipped
    ``domain: "${SESSION_COOKIE_DOMAIN}"``, or an empty domain, loads.

    Args:
        oauth2_config: The provider configuration before environment expansion.

    Raises:
        ValueError: The block sets one of the keys; the message names each one
            and the variable to set instead.
    """
    session = oauth2_config.get("session") or {}
    ignored = [
        key
        for key in _IGNORED_SESSION_KEYS
        if key in session
        and not (
            key == "domain" and str(session[key] or "").strip() in ("", _SESSION_DOMAIN_PLACEHOLDER)
        )
    ]
    if ignored:
        listed = "; ".join(f"session.{key} ({_IGNORED_SESSION_KEYS[key]})" for key in ignored)
        raise ValueError(
            "oauth2_providers.yml sets session cookie keys the auth server does not read: "
            f"{listed}. Remove them from the session block, keep "
            f'domain: "{_SESSION_DOMAIN_PLACEHOLDER}" as shipped, and set the variables on '
            "the registry and the auth server."
        )


# Load OAuth2 providers configuration
def load_oauth2_config():
    """Load the OAuth2 providers configuration from oauth2_providers.yml.

    Raises:
        ValueError: The configuration is unusable, for example a ``session``
            block that sets a session cookie key the settings own.
    """
    oauth2_file = Path(__file__).parent / "oauth2_providers.yml"
    with open(oauth2_file) as f:
        config = yaml.safe_load(f)
    _check_provider_session_block(config)

    # Resolve only an active Entra provider; disabled settings cannot break
    # another IdP's login. Active Entra misconfiguration fails at startup.
    entra = config.get("providers", {}).get("entra")
    entra_on = _entra_enabled()
    if entra and entra_on:
        from providers.entra import (
            _entra_login_base,
            _group_cache_ttl_seconds,
            _group_recovery_enabled,
            _infer_graph_base_url,
            _validated_graph_override,
            _validated_graph_resource_url,
        )

        _group_recovery_enabled()
        _group_cache_ttl_seconds()
        browser_read = os.environ.get("ENTRA_BROWSER_USER_READ_ENABLED", "false").lower()
        if browser_read not in {"true", "false"}:
            raise ValueError("ENTRA_BROWSER_USER_READ_ENABLED must be true or false")
        if browser_read == "true" and "User.Read" not in entra["scopes"]:
            entra["scopes"].append("User.Read")
        # Resolve Entra browser endpoints from the selected Graph cloud.
        login_base = _entra_login_base()
        login_resource = _infer_graph_base_url(login_base)
        graph_resource = _validated_graph_resource_url(login_resource)
        graph_override = _validated_graph_override(graph_resource)
        if login_resource is None and graph_override is None:
            raise ValueError("ENTRA_GRAPH_BASE_URL required for custom Entra login origin")
        if (
            login_resource is None
            and graph_resource is None
            and (_group_recovery_enabled() or browser_read == "true")
        ):
            raise ValueError("ENTRA_GRAPH_RESOURCE_URL required for Entra Graph scopes")
        graph_base = graph_override or graph_resource
        for field in ("auth_url", "token_url", "logout_url"):
            if field in entra:
                entra[field] = Template(entra[field]).safe_substitute(
                    ENTRA_LOGIN_BASE_URL=login_base
                )
        if "user_info_url" in entra:
            entra["user_info_url"] = Template(entra["user_info_url"]).safe_substitute(
                ENTRA_GRAPH_BASE_URL=graph_base
            )

    _resolve_okta_endpoints(config)
    _resolve_oidc_endpoints(config)
    resolved = substitute_env_vars(config)
    # substitute_env_vars turns only "true"/"false" into booleans, so a value
    # such as "0" would stay a truthy string and enable Entra. Use the parsed
    # value so the provider flag always matches the resolution above.
    if entra:
        resolved["providers"]["entra"]["enabled"] = entra_on
    return resolved


def auto_derive_cognito_domain(user_pool_id: str) -> str:
    """
    Auto-derive Cognito domain from User Pool ID.

    Example: us-east-1_KmP5A3La3 becomes us-east-1kmp5a3la3
    """
    return resolve_cognito_domain_prefix(None, user_pool_id)


def substitute_env_vars(config):
    """Recursively substitute environment variables in configuration"""
    if isinstance(config, dict):
        return {k: substitute_env_vars(v) for k, v in config.items()}
    elif isinstance(config, list):
        return [substitute_env_vars(item) for item in config]
    elif isinstance(config, str) and "${" in config:
        try:
            # Handle special case for auto-derived Cognito domain
            if "COGNITO_DOMAIN:-auto" in config:
                # Same resolution as the Cognito provider, so the browser login
                # URLs and the provider's own endpoints agree. Empty, unset and
                # "auto" all derive the prefix from the user pool id.
                cognito_domain = resolve_cognito_domain_prefix(
                    os.environ.get("COGNITO_DOMAIN"),
                    os.environ.get("COGNITO_USER_POOL_ID", ""),
                )
                config = config.replace("${COGNITO_DOMAIN:-auto}", cognito_domain)

            template = Template(config)
            result = template.substitute(os.environ)

            # Convert string booleans to actual booleans
            if result.lower() == "true":
                return True
            elif result.lower() == "false":
                return False

            return result
        except KeyError as e:
            logger.warning(f"Environment variable not found for template {config}: {e}")
            return config
    else:
        return config


# Global OAuth2 configuration
OAUTH2_CONFIG = load_oauth2_config()

# Initialize SECRET_KEY and signer for session management.
# Fail loud: a per-replica random key would silently break sessions across replicas
# (auth_server signs with key A, registry verifies with key B → BadSignature on every request).
# A missing, short, or well-known key would let an attacker forge tokens, so the
# shared validator rejects all three before the signer is constructed.
SECRET_KEY = validate_secret_key(os.environ.get("SECRET_KEY"))

signer = URLSafeTimedSerializer(SECRET_KEY)

# Initialize MCP audit logger for logging MCP server access events
# This logs all MCP requests that pass through the auth validation
_mcp_audit_logger = None
_mcp_logger = None
_mcp_audit_repository = None


def get_mcp_logger() -> MCPLogger | None:
    """Get or initialize the MCP logger instance."""
    global _mcp_audit_logger, _mcp_logger, _mcp_audit_repository

    if _mcp_logger is None:
        try:
            # Check if MCP audit logging is enabled via settings
            if settings.audit_log_enabled:
                # Initialize MongoDB repository if MongoDB is enabled
                audit_repository = None
                mongodb_enabled = getattr(settings, "audit_log_mongodb_enabled", False)
                if mongodb_enabled:
                    try:
                        from registry.repositories.audit_repository import DocumentDBAuditRepository

                        _mcp_audit_repository = DocumentDBAuditRepository()
                        audit_repository = _mcp_audit_repository
                        logger.info("MCP audit MongoDB repository initialized")
                    except Exception as e:
                        logger.warning(f"Failed to initialize MCP audit MongoDB repository: {e}")
                        mongodb_enabled = False

                # Durability guard (fail closed), same posture as the registry
                # process (registry/main.py). The auth-server owns the
                # token-mint audit trail — the most forensically critical
                # records (who was issued which scoped token, when) — so a
                # silent degradation to a non-durable (or dropped) trail here is
                # exactly the repudiation gap the guard closes. Refuse to
                # initialize the logger when AUDIT_LOG_REQUIRE_DURABLE is set and
                # no durable sink is available, instead of quietly logging to
                # nowhere. Re-raised below so it fails startup rather than being
                # swallowed as a generic init failure.
                enforce_durable_audit_sink(
                    durable_sink_available=mongodb_enabled,
                    require_durable=getattr(settings, "audit_log_require_durable", True),
                )

                _mcp_audit_logger = AuditLogger(
                    log_dir=settings.audit_log_dir,
                    rotation_hours=settings.audit_log_rotation_hours,
                    rotation_max_mb=settings.audit_log_rotation_max_mb,
                    local_retention_hours=settings.audit_log_local_retention_hours,
                    stream_name="mcp-server-access",
                    mongodb_enabled=mongodb_enabled,
                    audit_repository=audit_repository,
                )
                _mcp_logger = MCPLogger(_mcp_audit_logger)
                logger.info(
                    f"MCP audit logger initialized successfully (MongoDB: {mongodb_enabled})"
                )
            else:
                logger.info("MCP audit logging is disabled")
        except NonDurableAuditError:
            # Fail closed: a required-but-unavailable durable audit sink must
            # stop the process, not degrade to a silent no-op logger. Do not
            # swallow into the generic handler below.
            raise
        except Exception as e:
            logger.warning(f"Failed to initialize MCP audit logger: {e}")
            _mcp_logger = None

    return _mcp_logger


def get_audit_logger() -> AuditLogger | None:
    """Return the shared AuditLogger, initializing it if needed.

    Reuses the same DocumentDB-backed AuditLogger that MCP access logging uses.
    Returns None when audit logging is disabled or initialization failed.
    """
    get_mcp_logger()
    return _mcp_audit_logger


def get_enabled_providers():
    """Get list of enabled OAuth2 providers, filtered by AUTH_PROVIDER env var if set"""
    enabled = []

    # Check if AUTH_PROVIDER env var is set to filter to only one provider
    auth_provider_env = os.getenv("AUTH_PROVIDER")

    # First, collect all enabled providers from YAML
    yaml_enabled_providers = []
    for provider_name, config in OAUTH2_CONFIG.get("providers", {}).items():
        if config.get("enabled", False):
            yaml_enabled_providers.append(provider_name)

    if auth_provider_env:
        logger.info(
            f"AUTH_PROVIDER is set to '{auth_provider_env}', filtering providers accordingly"
        )

        # Check if the specified provider exists in the config
        if auth_provider_env not in OAUTH2_CONFIG.get("providers", {}):
            logger.error(
                f"AUTH_PROVIDER '{auth_provider_env}' not found in oauth2_providers.yml configuration"
            )
            return []

        # Check if the specified provider is enabled in YAML
        provider_config = OAUTH2_CONFIG["providers"][auth_provider_env]
        if not provider_config.get("enabled", False):
            logger.warning(
                f"AUTH_PROVIDER '{auth_provider_env}' is set but this provider is disabled in oauth2_providers.yml"
            )
            logger.warning(
                f"To fix this, either set AUTH_PROVIDER to one of the enabled providers: {yaml_enabled_providers} or enable '{auth_provider_env}' in oauth2_providers.yml"
            )
            return []

        # Warn about providers being filtered out
        filtered_providers = [p for p in yaml_enabled_providers if p != auth_provider_env]
        if filtered_providers:
            logger.warning(
                f"AUTH_PROVIDER override: Filtering out enabled providers {filtered_providers} - only showing '{auth_provider_env}'"
            )
            logger.warning(
                "To show all enabled providers, remove the AUTH_PROVIDER environment variable"
            )
    else:
        logger.info("AUTH_PROVIDER not set, returning all enabled providers from config")

    for provider_name, config in OAUTH2_CONFIG.get("providers", {}).items():
        if config.get("enabled", False):
            # If AUTH_PROVIDER is set, only include that specific provider
            if auth_provider_env and provider_name != auth_provider_env:
                logger.debug(f"Skipping provider '{provider_name}' due to AUTH_PROVIDER filter")
                continue

            enabled.append(
                {
                    "name": provider_name,
                    "display_name": config.get("display_name", provider_name.title()),
                }
            )
            logger.debug(f"Enabled provider: {provider_name}")

    logger.info(f"Returning {len(enabled)} enabled providers: {[p['name'] for p in enabled]}")
    return enabled


@app.get("/oauth2/providers")
async def get_oauth2_providers():
    """Get list of enabled OAuth2 providers for the login page"""
    try:
        # Debug: log environment variable for troubleshooting
        auth_provider_env = os.getenv("AUTH_PROVIDER")
        logger.info(f"Debug: AUTH_PROVIDER environment variable = '{auth_provider_env}'")

        providers = get_enabled_providers()
        return {"providers": providers}
    except Exception as e:
        logger.exception("Error getting OAuth2 providers")
        return {"providers": [], "error": "Internal server error"}


@app.get("/oauth2/login/{provider}")
async def oauth2_login(provider: str, request: Request, redirect_uri: str = None):
    """Initiate OAuth2 login flow"""
    try:
        if provider not in OAUTH2_CONFIG.get("providers", {}):
            raise HTTPException(status_code=404, detail=f"Provider {provider} not found")

        provider_config = OAUTH2_CONFIG["providers"][provider]
        if not provider_config.get("enabled", False):
            raise HTTPException(status_code=400, detail=f"Provider {provider} is disabled")

        # Generate state parameter for security
        state = secrets.token_urlsafe(32)

        # Generate a per-login nonce (OIDC replay protection) and a PKCE
        # code_verifier / code_challenge pair (RFC 7636). The nonce binds the
        # returned id_token to THIS authorization request; PKCE binds the
        # authorization code to the client that started the flow. Both the
        # nonce and the code_verifier are persisted in the signed OAuth2 flow
        # cookie (server-issued, integrity-protected) and checked on callback.
        nonce = secrets.token_urlsafe(32)
        code_verifier = secrets.token_urlsafe(64)
        code_challenge = _pkce_code_challenge(code_verifier)

        # Determine the OAuth2 callback URI based on the request origin
        # This is critical for dual-mode (CloudFront + custom domain) deployments
        # The callback_uri MUST match exactly between authorization and token exchange
        auth_server_external_url = os.environ.get("AUTH_SERVER_EXTERNAL_URL", "").rstrip("/")
        if auth_server_external_url:
            # AUTH_SERVER_EXTERNAL_URL is the complete public base URL and
            # already includes any path prefix (e.g. "/auth-server" in path
            # routing mode); ROOT_PATH is only used in the host-fallback branch.
            auth_server_url = auth_server_external_url
            scheme = "https" if auth_server_external_url.startswith("https") else "http"
            logger.info(f"OAuth2 login - using AUTH_SERVER_EXTERNAL_URL: {auth_server_url}")
        else:
            host = request.headers.get("host", "localhost:8888")
            cloudfront_proto = request.headers.get("x-cloudfront-forwarded-proto", "").lower()
            forwarded_proto = request.headers.get("x-forwarded-proto", "").lower()
            scheme = (
                "https"
                if cloudfront_proto == "https"
                or forwarded_proto == "https"
                or request.url.scheme == "https"
                else "http"
            )
            logger.info(
                f"OAuth2 login - host: {host}, x-cloudfront-forwarded-proto: {cloudfront_proto}, x-forwarded-proto: {forwarded_proto}, scheme: {scheme}"
            )

            if "localhost" in host and ":" not in host:
                auth_server_url = f"{scheme}://localhost:8888{ROOT_PATH}"
            else:
                auth_server_url = f"{scheme}://{host}{ROOT_PATH}"

        callback_uri = f"{auth_server_url}/oauth2/callback/{provider}"
        logger.info(f"OAuth2 callback URI (from request host): {callback_uri}")

        # Store state, redirect URI, and callback_uri in session for callback validation
        # The callback_uri is stored so token exchange uses the exact same URI
        session_data = {
            "state": state,
            "provider": provider,
            "redirect_uri": redirect_uri
            or OAUTH2_CONFIG.get("registry", {}).get("success_redirect", "/"),
            "callback_uri": callback_uri,  # Store for token exchange
            "nonce": nonce,  # Bind the returned id_token to this login
            "code_verifier": code_verifier,  # PKCE: sent on token exchange
        }
        requested_scope = " ".join(provider_config["scopes"])
        if provider == "entra":
            session_data["requested_scopes"] = requested_scope

        # Create temporary session for OAuth2 flow
        temp_session = signer.dumps(session_data)

        auth_params = {
            "client_id": provider_config["client_id"],
            "response_type": provider_config["response_type"],
            "scope": requested_scope,
            "state": state,
            "redirect_uri": callback_uri,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }

        auth_url = f"{provider_config['auth_url']}?{urllib.parse.urlencode(auth_params)}"

        # Validate the OAuth provider auth URL has a safe scheme before redirecting
        parsed_auth_url = urlparse(auth_url)
        if parsed_auth_url.scheme not in ("http", "https"):
            logger.error(
                f"Unsafe OAuth2 auth URL scheme '{parsed_auth_url.scheme}' for provider {provider}"
            )
            raise HTTPException(
                status_code=400,
                detail="Invalid OAuth2 provider configuration",
            )
        if provider == "entra" and parsed_auth_url.scheme != "https":
            raise HTTPException(status_code=400, detail="Entra authorization URL must use HTTPS")

        # Create response with temporary session cookie
        response = RedirectResponse(url=auth_url, status_code=302)
        cookie_secure = scheme == "https"
        response.set_cookie(
            key="oauth2_temp_session",
            value=temp_session,
            max_age=600,  # 10 minutes for OAuth2 flow
            httponly=True,
            secure=cookie_secure,
            samesite="lax",
        )

        logger.info(f"Initiated OAuth2 login for provider {provider}")
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error initiating OAuth2 login for {provider}: {e}")
        error_url = OAUTH2_CONFIG.get("registry", {}).get("error_redirect", "/login")
        if not _is_safe_redirect_url(error_url):
            error_url = "/login"
        return RedirectResponse(url=f"{error_url}?error=oauth2_init_failed", status_code=302)


def _pkce_code_challenge(code_verifier: str) -> str:
    """Derive a PKCE ``S256`` code_challenge from a code_verifier (RFC 7636).

    Computes ``BASE64URL-ENCODE(SHA256(ASCII(code_verifier)))`` with the base64
    padding stripped, as required by RFC 7636 §4.2.

    Args:
        code_verifier: The high-entropy PKCE verifier generated at login.

    Returns:
        The S256 code_challenge string to send on the authorization request.
    """
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _verify_id_token_or_deny(
    provider: str,
    id_token: str,
    expected_nonce: str | None = None,
) -> dict:
    """Verify a provider id_token against its JWKS, or deny the login.

    Resolves the provider and calls its ``validate_id_token`` (which verifies
    signature, issuer, audience, and expiry against the IdP JWKS, and — when
    ``expected_nonce`` is supplied — the ``nonce`` claim). This is a
    fail-closed chokepoint: ANY failure — a verification error, a nonce
    mismatch, a misconfiguration, or an unexpected exception — results in an
    ``HTTPException(401)`` so that unverified claims can never reach the
    session. Callers must not wrap this in a fallback-to-userInfo path.

    Args:
        provider: The OAuth2 provider key (e.g. "keycloak", "entra").
        id_token: The raw id_token from the token endpoint.
        expected_nonce: The nonce bound to this login (from the signed OAuth2
            flow cookie). When not ``None`` the verified token's ``nonce`` claim
            must match it exactly; otherwise the login is denied.

    Returns:
        The verified id_token claim set.

    Raises:
        HTTPException: 401 if the id_token cannot be cryptographically verified
            or its nonce does not match this login.
    """
    try:
        auth_provider = get_auth_provider(provider)
        return auth_provider.validate_id_token(id_token, expected_nonce=expected_nonce)
    except HTTPException:
        raise
    except Exception as e:
        # Fail closed on any verification/config/unexpected error. We do not
        # distinguish exception classes here so that a present-but-unverifiable
        # id_token can never silently fall through to an unverified source.
        logger.warning(f"ID token verification failed for {provider}: {e}")
        raise HTTPException(status_code=401, detail="ID token verification failed") from e


async def _map_oidc_login(
    token_data: dict,
    provider_config: dict,
    expected_nonce: str | None,
) -> dict:
    """Map a generic OIDC login to a session user, from the verified id_token.

    The id_token is required and must verify (signature, issuer, audience,
    expiry, nonce). When it does not carry the groups claim, groups come from
    the UserInfo response instead, and only if UserInfo's ``sub`` equals the
    id_token's (OpenID Connect Core 1.0, section 5.3.2). A groups claim that is
    not a JSON array of strings denies the login.

    Args:
        token_data: The token endpoint response.
        provider_config: The ``oidc`` entry of ``oauth2_providers.yml``.
        expected_nonce: The nonce bound to this login.

    Returns:
        The mapped user (username, email, name, subject, groups).

    Raises:
        HTTPException: 401 when the id_token is missing or fails verification,
            UserInfo names another subject, or the groups claim is malformed.
    """
    from providers.oidc import normalize_oidc_groups

    id_token = token_data.get("id_token")
    if not id_token:
        logger.warning("OIDC login returned no id_token; denying")
        raise HTTPException(status_code=401, detail="ID token missing")
    claims = _verify_id_token_or_deny("oidc", id_token, expected_nonce=expected_nonce)

    groups_claim = os.environ.get("OIDC_GROUPS_CLAIM", "").strip() or "groups"
    username_claim = os.environ.get("OIDC_USERNAME_CLAIM", "").strip() or "preferred_username"
    email_claim = os.environ.get("OIDC_EMAIL_CLAIM", "").strip() or "email"

    source: dict = claims
    if groups_claim not in claims:
        try:
            user_info = await get_user_info(token_data["access_token"], provider_config)
        except Exception as e:
            logger.warning("OIDC userinfo request failed; type=%s", type(e).__name__)
            raise HTTPException(status_code=401, detail="User info unavailable") from e
        if not isinstance(user_info, dict) or user_info.get("sub") != claims.get("sub"):
            logger.warning("OIDC userinfo subject does not match the id_token; denying")
            raise HTTPException(status_code=401, detail="User info subject mismatch")
        source = user_info

    try:
        groups = normalize_oidc_groups(source.get(groups_claim), source="oidc login groups")
    except ValueError as e:
        raise HTTPException(status_code=401, detail="Invalid OIDC groups claim") from e

    mapped_user = {
        "username": source.get(username_claim)
        or claims.get(username_claim)
        or claims.get(email_claim)
        or claims.get("sub"),
        "email": source.get(email_claim) or claims.get(email_claim),
        "name": source.get("name") or claims.get("name") or claims.get("given_name"),
        "subject": claims.get("sub"),
        "groups": groups,
    }
    logger.info("User mapped from OIDC login: %s", safe_identity_summary(mapped_user))
    return mapped_user


def _require_login_subject(
    provider: str,
    mapped_user: dict,
    token_data: dict,
) -> None:
    """Refuse an OIDC login that did not identify the account by its subject.

    The session subject becomes the per-user egress vault key (see
    ``_login_vault_user_id``). Without one, the vault falls back to the
    username, which an IdP may let another account hold later. An OIDC login
    always returns the account's ``sub``, so a missing subject there means a
    broken or unexpected response: deny before any session exists. A login is
    OIDC when the provider is in ``_OIDC_LOGIN_PROVIDERS`` or when its token
    response carried an ``id_token``, which also covers a provider an operator
    added to ``oauth2_providers.yml``. Other logins (GitHub, Google or a custom
    provider with no ``id_token``) keep working and only get a warning, since
    their subject depends on the operator's ``subject_claim`` setting.

    Any login, OIDC or not, whose subject starts with the fallback-key prefix
    (``name:``) is refused too: that subject would equal the vault key of a
    login with no subject, so a provider whose ``subject_claim`` names a
    user-chosen value could hand one user another user's connections. So is a
    subject that is not a string (an id_token ``sub`` of another JSON type):
    the session would store a vault key that keys nothing, and the user would
    pass login only to be refused by every vault route with nothing logged.
    ``map_user_info`` already turns a userInfo subject into a string.

    Args:
        provider: The OAuth2 provider key from the callback path.
        mapped_user: The identity the callback mapped from the IdP response.
        token_data: The provider's token endpoint response.

    Raises:
        HTTPException: 401 when an OIDC login mapped no subject, or any login
            mapped a subject that is not a string or is shaped like a fallback
            key.
    """
    subject = mapped_user.get("subject")
    if subject is not None and not isinstance(subject, str):
        logger.warning(
            "OAuth2 login via %s yielded a subject that is not a string (%s); "
            "refusing the login (check the provider's subject claim)",
            provider,
            type(subject).__name__,
        )
        raise HTTPException(status_code=401, detail="Login response did not identify the account")
    if is_fallback_shaped(subject):
        logger.warning(
            "OAuth2 login via %s yielded a subject shaped like a username-fallback "
            "vault key; refusing the login (check the provider's subject_claim)",
            provider,
        )
        raise HTTPException(status_code=401, detail="Login response did not identify the account")
    if subject:
        return
    if provider in _OIDC_LOGIN_PROVIDERS or token_data.get("id_token"):
        logger.warning("OAuth2 login via %s yielded no subject; refusing the login", provider)
        raise HTTPException(status_code=401, detail="Login response did not identify the account")
    logger.warning(
        "OAuth2 login via %s yielded no subject; per-user egress vends from "
        "tokens minted for this session will be refused (set subject_claim "
        "for the provider)",
        provider,
    )


def _login_vault_user_id(
    provider: str,
    mapped_user: dict,
) -> str:
    """Return the per-user egress vault key to store on a new session.

    Computed once, at login, and stored as the session's ``egress_user``; every
    later reader takes it from there through ``session_vault_user_id`` rather
    than rebuilding it from the session's other fields. Called after
    ``_require_login_subject``, so a subject is a string that is never
    fallback-shaped, and a login without one is a provider allowed to log in
    that way.

    Args:
        provider: The OAuth2 provider key from the callback path.
        mapped_user: The identity the callback mapped from the IdP response.

    Returns:
        The account id (``mapped_user["subject"]``) when present, else
        ``username_fallback_key(provider, username)``, which is ``""`` for a
        login with no usable username.
    """
    subject = mapped_user.get("subject")
    if subject:
        return subject
    return username_fallback_key(provider, mapped_user.get("username"))


@app.get("/oauth2/callback/{provider}")
async def oauth2_callback(
    provider: str,
    request: Request,
    code: str = None,
    state: str = None,
    error: str = None,
    oauth2_temp_session: str = Cookie(None),
):
    """Handle OAuth2 callback and create user session"""
    try:
        if error:
            logger.warning(f"OAuth2 error from {provider}: {error}")
            error_url = OAUTH2_CONFIG.get("registry", {}).get("error_redirect", "/login")
            # Validate error_url is a safe redirect target and URL-encode user-supplied error details
            if not _is_safe_redirect_url(error_url):
                error_url = "/login"
            safe_details = urllib.parse.quote(str(error), safe="")
            return RedirectResponse(
                url=f"{error_url}?error=oauth2_error&details={safe_details}", status_code=302
            )

        if not code or not state or not oauth2_temp_session:
            raise HTTPException(status_code=400, detail="Missing required OAuth2 parameters")

        # Validate temporary session
        try:
            temp_session_data = signer.loads(oauth2_temp_session, max_age=600)
        except (SignatureExpired, BadSignature):
            raise HTTPException(status_code=400, detail="Invalid or expired OAuth2 session")

        # Validate state parameter
        if state != temp_session_data.get("state"):
            raise HTTPException(status_code=400, detail="Invalid state parameter")

        # Validate provider
        if provider != temp_session_data.get("provider"):
            raise HTTPException(status_code=400, detail="Provider mismatch")

        # Recover the nonce and PKCE verifier bound to this login. The PKCE
        # code_verifier is REQUIRED: every login is initiated with one, so its
        # absence here means the flow did not originate from this server's
        # /oauth2/login (or the signed cookie was stripped). Fail closed — do
        # not complete a token exchange without proving possession of the
        # verifier. The nonce is enforced after id_token signature verification.
        expected_nonce = temp_session_data.get("nonce")
        code_verifier = temp_session_data.get("code_verifier")
        if not code_verifier:
            logger.warning(f"OAuth2 callback for {provider} missing PKCE code_verifier; denying")
            raise HTTPException(status_code=400, detail="Missing PKCE verifier for this login")

        provider_config = OAUTH2_CONFIG["providers"][provider]

        # Exchange authorization code for access token
        # Use the callback_uri stored in the session (must match what was used in authorization)
        callback_uri = temp_session_data.get("callback_uri")
        if callback_uri:
            # Extract auth_server_url from the stored callback_uri
            # callback_uri format: {auth_server_url}/oauth2/callback/{provider}
            auth_server_url = callback_uri.rsplit(f"/oauth2/callback/{provider}", 1)[0]
            logger.info(f"Using stored callback_uri for token exchange: {callback_uri}")
        else:
            # Fallback for sessions created before this fix
            auth_server_external_url = os.environ.get("AUTH_SERVER_EXTERNAL_URL")
            if auth_server_external_url:
                auth_server_url = auth_server_external_url.rstrip("/")
                logger.info(
                    f"Fallback: Using AUTH_SERVER_EXTERNAL_URL for token exchange: {auth_server_url}"
                )
            else:
                host = request.headers.get("host", "localhost:8888")
                scheme = (
                    "https"
                    if request.headers.get("x-forwarded-proto") == "https"
                    or request.url.scheme == "https"
                    else "http"
                )
                if "localhost" in host and ":" not in host:
                    auth_server_url = f"{scheme}://localhost:8888{ROOT_PATH}"
                else:
                    auth_server_url = f"{scheme}://{host}{ROOT_PATH}"
                logger.warning(f"Fallback: Using dynamic URL for token exchange: {auth_server_url}")

        token_data = await exchange_code_for_token(
            provider, code, provider_config, auth_server_url, code_verifier=code_verifier
        )
        logger.info(f"Token data keys: {list(token_data.keys())}")
        entra_graph_groups_resolved = False

        # For Cognito and Keycloak, try to extract user info from JWT tokens
        if provider in ["cognito", "keycloak"]:
            try:
                if provider == "cognito":
                    # Extract Cognito configuration from environment
                    user_pool_id = os.environ.get("COGNITO_USER_POOL_ID")
                    client_id = provider_config["client_id"]
                    region = os.environ.get("AWS_REGION", "us-east-1")

                    if user_pool_id and client_id:
                        # Use our existing token validation to get groups from JWT
                        validator = SimplifiedCognitoValidator(region)
                        token_validation = validator.validate_token(
                            token_data["access_token"], user_pool_id, client_id, region
                        )

                        logger.debug(
                            "Cognito token validation succeeded (groups=%d)",
                            len(token_validation.get("groups", []) or []),
                        )

                        # Extract user info from token validation
                        mapped_user = {
                            "username": token_validation.get("username"),
                            "email": token_validation.get(
                                "username"
                            ),  # Cognito username is usually email
                            "name": token_validation.get("username"),
                            # The immutable Cognito sub. Never the username:
                            # Cognito frees a username for reuse when its user
                            # is deleted, and the egress vault keys on this.
                            "subject": token_validation.get("sub"),
                            "groups": token_validation.get("groups", []),
                        }
                        logger.info(
                            "User extracted from Cognito JWT token: %s",
                            safe_identity_summary(mapped_user),
                        )
                    else:
                        logger.warning(
                            "Missing Cognito configuration for JWT validation, falling back to userInfo"
                        )
                        raise ValueError("Missing Cognito config")
                elif provider == "keycloak":
                    # For Keycloak, verify the ID token and extract user info.
                    if "id_token" in token_data:
                        # Verify signature/issuer/audience/expiry against the
                        # realm JWKS before trusting any claim. A present but
                        # unverifiable id_token denies the login (fail closed);
                        # we never fall back to unverified claims.
                        id_token_claims = _verify_id_token_or_deny(
                            "keycloak", token_data["id_token"], expected_nonce=expected_nonce
                        )
                        logger.info(
                            "Keycloak ID token verified: %s",
                            safe_identity_summary(id_token_claims),
                        )

                        keycloak_claims = id_token_claims
                        # Extract user info from ID token claims
                        mapped_user = {
                            "username": id_token_claims.get("preferred_username")
                            or id_token_claims.get("sub"),
                            "email": id_token_claims.get("email"),
                            "name": id_token_claims.get("name")
                            or id_token_claims.get("given_name"),
                            "subject": id_token_claims.get("sub"),
                        }
                        logger.info(
                            "User extracted from Keycloak ID token: %s",
                            safe_identity_summary(mapped_user),
                        )
                    else:
                        logger.warning(
                            "No ID token found in Keycloak response, falling back to userInfo"
                        )
                        raise ValueError("Missing ID token")

            except HTTPException:
                # A denied login (e.g. id_token verification failure) must not
                # be swallowed by the userInfo fallback below. Fail closed.
                raise
            except Exception as e:
                logger.warning(
                    f"JWT token validation failed: {e}, falling back to userInfo endpoint"
                )
                # Fallback to userInfo endpoint (only reached when there is no
                # id_token to verify, or for non-verification config errors).
                user_info = await get_user_info(token_data["access_token"], provider_config)
                logger.info(
                    "User info fetched from %s userInfo: %s",
                    provider,
                    safe_identity_summary(user_info),
                )
                mapped_user = map_user_info(user_info, provider_config)
                if provider == "keycloak":
                    # Keep the authenticated source intact: generic mapping can
                    # coerce malformed claims and cannot identify path provenance.
                    keycloak_claims = user_info
                logger.info(
                    "User mapped from %s userInfo: %s",
                    provider,
                    safe_identity_summary(mapped_user),
                )
        elif provider == "entra":
            # Entra login requires an ID token; a userinfo-only response cannot
            # supply this flow's verified nonce and group claims.
            try:
                if "id_token" in token_data:
                    from providers.entra import EntraIdProvider, GraphGroupLookupError

                    # Verify signature/issuer/audience/expiry against the tenant
                    # JWKS before trusting any claim. A present but unverifiable
                    # id_token denies the login (fail closed).
                    id_token_claims = _verify_id_token_or_deny(
                        "entra", token_data["id_token"], expected_nonce=expected_nonce
                    )
                    logger.info(
                        "Entra ID token verified: %s",
                        safe_identity_summary(id_token_claims),
                    )

                    # Inline claims remain authoritative unless the token signals
                    # overage. Recover absent claims, including nested memberships.
                    try:
                        requested_scopes = temp_session_data.get("requested_scopes")
                        graph_requested = (
                            isinstance(requested_scopes, str)
                            and "User.Read" in requested_scopes.split()
                        )
                        groups = await EntraIdProvider.resolve_groups(
                            id_token_claims,
                            token_data["access_token"],
                            graph_requested=graph_requested,
                        )
                        # resolve_groups returns only a list. Distinguish a Graph
                        # result from an inline claim or disabled recovery before
                        # allowing the local user-group fallback below.
                        from providers.entra import _group_recovery_enabled

                        entra_graph_groups_resolved = (
                            graph_requested
                            and _group_recovery_enabled()
                            and (
                                EntraIdProvider.has_group_overage(id_token_claims)
                                or not (
                                    id_token_claims.get("groups") or id_token_claims.get("roles")
                                )
                            )
                        )
                    except GraphGroupLookupError as e:
                        logger.warning("Entra login group recovery failed; reason=%s", e.reason)
                        raise HTTPException(
                            status_code=503, detail="Entra group lookup unavailable"
                        ) from e
                    except ValueError as e:
                        raise HTTPException(
                            status_code=401, detail="Invalid Entra group claims"
                        ) from e

                    mapped_user = {
                        "username": id_token_claims.get("preferred_username")
                        or id_token_claims.get("email")
                        or id_token_claims.get("upn")
                        or id_token_claims.get("sub"),
                        "email": id_token_claims.get("email")
                        or id_token_claims.get("preferred_username"),
                        "name": id_token_claims.get("name") or id_token_claims.get("given_name"),
                        "subject": id_token_claims.get("sub"),
                        "groups": groups,
                    }
                    logger.info(
                        "User extracted from Entra ID token: %s",
                        safe_identity_summary(mapped_user),
                    )
                else:
                    raise HTTPException(status_code=401, detail="Missing Entra ID token")

            except HTTPException:
                raise
            except Exception as e:
                logger.warning("Entra ID token processing failed; type=%s", type(e).__name__)
                raise HTTPException(status_code=401, detail="Invalid Entra ID token") from e

        elif provider == "okta":
            # For Okta, verify the ID token to get groups (userinfo doesn't include groups)
            try:
                if "id_token" in token_data:
                    # Verify signature/issuer/audience/expiry against the Okta
                    # JWKS before trusting any claim. A present but unverifiable
                    # id_token denies the login (fail closed).
                    id_token_claims = _verify_id_token_or_deny(
                        "okta", token_data["id_token"], expected_nonce=expected_nonce
                    )
                    logger.info(
                        "Okta ID token verified: %s",
                        safe_identity_summary(id_token_claims),
                    )

                    mapped_user = {
                        "username": id_token_claims.get("preferred_username")
                        or id_token_claims.get("email")
                        or id_token_claims.get("sub"),
                        "email": id_token_claims.get("email"),
                        "name": id_token_claims.get("name") or id_token_claims.get("given_name"),
                        "subject": id_token_claims.get("sub"),
                        "groups": id_token_claims.get("groups", []),
                    }
                    logger.info(
                        "User extracted from Okta ID token: %s",
                        safe_identity_summary(mapped_user),
                    )
                else:
                    logger.warning("No ID token found in Okta response, falling back to userInfo")
                    raise ValueError("Missing ID token")

            except HTTPException:
                raise
            except Exception as e:
                logger.warning(
                    f"Okta ID token parsing failed: {e}, falling back to userInfo endpoint"
                )
                user_info = await get_user_info(token_data["access_token"], provider_config)
                logger.info(
                    "User info fetched from %s userInfo: %s",
                    provider,
                    safe_identity_summary(user_info),
                )
                mapped_user = map_user_info(user_info, provider_config)
                logger.info(
                    "User mapped from %s userInfo: %s",
                    provider,
                    safe_identity_summary(mapped_user),
                )
        elif provider == "auth0":
            # For Auth0, delegate ID token parsing to the Auth0Provider
            # which verifies signature/issuer/audience against the Auth0 JWKS
            # and extracts groups from a custom namespaced claim configured via
            # Auth0 Actions/Rules.
            try:
                if "id_token" in token_data:
                    # A present id_token must verify; extraction internally calls
                    # the JWKS-backed verifier and denies on failure (fail closed).
                    auth0_provider = get_auth_provider("auth0")
                    try:
                        mapped_user = auth0_provider.extract_user_from_tokens(
                            token_data, expected_nonce=expected_nonce
                        )
                    except HTTPException:
                        raise
                    except Exception as e:
                        # Any failure extracting/verifying a present id_token is a
                        # tampering/config signal: deny, never fall back.
                        logger.warning(f"ID token verification failed for {provider}: {e}")
                        raise HTTPException(
                            status_code=401, detail="ID token verification failed"
                        ) from e
                    logger.info(
                        "User extracted from Auth0 ID token: %s",
                        safe_identity_summary(mapped_user),
                    )
                else:
                    logger.warning("No ID token found in Auth0 response, falling back to userInfo")
                    raise ValueError("Missing ID token")

            except HTTPException:
                raise
            except Exception as e:
                logger.warning(
                    f"Auth0 ID token parsing failed: {e}, falling back to userInfo endpoint"
                )
                # Fallback to userInfo endpoint (only when no id_token present).
                user_info = await get_user_info(token_data["access_token"], provider_config)
                logger.info(
                    "User info fetched from %s userInfo: %s",
                    provider,
                    safe_identity_summary(user_info),
                )
                mapped_user = map_user_info(user_info, provider_config)
                logger.info(
                    "User mapped from %s userInfo: %s",
                    provider,
                    safe_identity_summary(mapped_user),
                )
        elif provider == "pingfederate":
            # For PingFederate, verify the ID token to get groups
            try:
                if "id_token" in token_data:
                    # Verify signature/issuer/audience/expiry against the
                    # discovered JWKS before trusting any claim. A present but
                    # unverifiable id_token denies the login (fail closed).
                    id_token_claims = _verify_id_token_or_deny(
                        "pingfederate", token_data["id_token"], expected_nonce=expected_nonce
                    )
                    logger.info(
                        "PingFederate ID token verified: %s",
                        safe_identity_summary(id_token_claims),
                    )

                    groups_claim_name = os.getenv("PINGFEDERATE_GROUPS_CLAIM", "groups")
                    mapped_user = {
                        "username": id_token_claims.get("preferred_username")
                        or id_token_claims.get("email")
                        or id_token_claims.get("sub"),
                        "email": id_token_claims.get("email"),
                        "name": id_token_claims.get("name") or id_token_claims.get("given_name"),
                        "subject": id_token_claims.get("sub"),
                        "groups": id_token_claims.get(groups_claim_name, []),
                    }
                    logger.info(
                        "User extracted from PingFederate ID token: %s",
                        safe_identity_summary(mapped_user),
                    )
                else:
                    logger.warning(
                        "No ID token found in PingFederate response, falling back to userInfo"
                    )
                    raise ValueError("Missing ID token")

            except HTTPException:
                raise
            except Exception as e:
                logger.warning(
                    f"PingFederate ID token parsing failed: {e}, falling back to userInfo endpoint"
                )
                user_info = await get_user_info(token_data["access_token"], provider_config)
                logger.info(
                    "User info fetched from %s userInfo: %s",
                    provider,
                    safe_identity_summary(user_info),
                )
                mapped_user = map_user_info(user_info, provider_config)
                logger.info(
                    "User mapped from %s userInfo: %s",
                    provider,
                    safe_identity_summary(mapped_user),
                )
        elif provider == "oidc":
            mapped_user = await _map_oidc_login(token_data, provider_config, expected_nonce)
        else:
            # For other providers (e.g. GitHub, which is OAuth2, not OIDC, and
            # never returns an id_token), use the userInfo endpoint: the
            # access_token is authenticated by the IdP at its userInfo endpoint
            # over TLS, and identity comes from that authenticated response.
            #
            # NOTE: any NEW OpenID Connect provider that returns an id_token
            # MUST be given its own explicit branch above that routes through
            # `_verify_id_token_or_deny(..., expected_nonce=expected_nonce)`.
            # This userInfo path performs neither id_token signature
            # verification nor nonce binding and must not be used to trust
            # claims lifted from an unverified id_token.
            user_info = await get_user_info(token_data["access_token"], provider_config)
            logger.info(
                "User info fetched from %s userInfo: %s",
                provider,
                safe_identity_summary(user_info),
            )
            mapped_user = map_user_info(user_info, provider_config)
            logger.info(
                "User mapped from %s userInfo: %s",
                provider,
                safe_identity_summary(mapped_user),
            )

        if provider == "keycloak":
            # Select from the same verified ID token or authenticated userInfo
            # response before storing normalized groups in the session.
            try:
                mapped_user["groups"] = _extract_keycloak_groups(
                    keycloak_claims, source="keycloak login groups"
                )
            except ValueError as e:
                raise HTTPException(status_code=401, detail="Invalid Keycloak groups claim") from e

        _require_login_subject(provider, mapped_user, token_data)

        # Issue #1127: PingFederate (and any IdP in the fallback allow-list)
        # may return an empty groups claim because group memberships are not
        # configured in the IdP's user store. Enrich groups from the
        # idp_user_groups MongoDB collection BEFORE we persist the session
        # so downstream consumers (`enhanced_auth`, the audit page, etc.)
        # that read groups directly from the session see the right value.
        # The /validate endpoint also runs this enrichment, so existing
        # sessions remain consistent.
        session_groups = mapped_user.get("groups", []) or []
        try:
            from mongodb_groups_enrichment import (
                enrich_user_groups_from_mongodb,
                should_enrich_user_groups,
            )

            if not entra_graph_groups_resolved and should_enrich_user_groups(
                mapped_user["username"],
                session_groups,
                provider,
                IDP_USER_GROUP_FALLBACK_ENABLED_PROVIDERS,
            ):
                enriched = await enrich_user_groups_from_mongodb(
                    mapped_user["username"],
                    session_groups,
                    provider,
                )
                if enriched != session_groups:
                    logger.info(
                        "Session groups enriched at OAuth2 callback for user "
                        "'%s' (provider=%s): %d -> %d group(s)",
                        mapped_user["username"],
                        provider,
                        len(session_groups),
                        len(enriched),
                    )
                    session_groups = enriched
        except Exception as e:
            logger.warning(
                f"Session-time group enrichment failed for "
                f"{mapped_user['username']} (provider={provider}): {e}"
            )

        # Filter the (possibly enriched) group list down to the scope-relevant
        # subset BEFORE persisting it. IdPs such as Entra ID can return hundreds
        # or thousands of groups, and every session-backed request resolves the
        # stored list. The filter never changes the user's scopes, but it does drop
        # groups that only group-restricted visibility (allowed_groups) would match;
        # see the group_filter module docstring. Runs after enrichment so the final
        # set is filtered.
        from group_filter import filter_session_groups

        session_groups = await filter_session_groups(
            session_groups,
            username_hash=hash_username(mapped_user["username"]),
        )

        if provider == "entra":
            from providers.entra import GRAPH_GROUP_MAX_BYTES, graph_group_bytes

            if graph_group_bytes(session_groups) > GRAPH_GROUP_MAX_BYTES:
                logger.warning("Entra session group set exceeds the safe membership size")
                raise HTTPException(status_code=503, detail="Entra group lookup unavailable")

        # Persist the full session record server-side and put only an opaque
        # session_id in the browser cookie. This prevents cookie-size failures
        # for IdPs that return large groups claims (e.g. Entra ID with many
        # group memberships) and keeps id_token off the client entirely.
        session_max_age = settings.session_max_age_seconds
        # id_token is encrypted at rest server-side and required for OIDC SSO
        # logout (id_token_hint).
        from session_store import create_session

        session_id = await create_session(
            username=mapped_user["username"],
            email=mapped_user.get("email"),
            name=mapped_user.get("name"),
            groups=session_groups,
            provider=provider,
            auth_method="oauth2",
            max_age_seconds=session_max_age,
            egress_user=_login_vault_user_id(provider, mapped_user),
            id_token=token_data.get("id_token"),
            subject=mapped_user.get("subject"),
            entra_graph_groups_resolved=entra_graph_groups_resolved,
        )
        registry_session = signer.dumps(session_id, salt=settings.session_cookie_signing_salt)

        # Redirect to registry with session cookie
        redirect_url = temp_session_data.get(
            "redirect_uri", OAUTH2_CONFIG.get("registry", {}).get("success_redirect", "/")
        )
        # Validate redirect_url to prevent open redirect attacks. Relative URLs
        # are always safe. Absolute URLs must exactly match a registered entry
        # in the OAUTH2_ALLOWED_REDIRECT_URIS allowlist when it is configured
        # (the hardened path). When the allowlist is unset, this falls back to
        # the weaker same-origin / cookie-domain heuristic for backward
        # compatibility. Fail closed: anything else is rejected to a safe path.
        allowed, reason = _evaluate_redirect(redirect_url, request)
        if not allowed:
            # Redact: a rejected redirect_uri is untrusted; log scheme+host only.
            logger.warning(
                f"Blocked unsafe login redirect (reason={reason}): "
                f"{_redact_redirect_uri(redirect_url)}, falling back to /"
            )
            redirect_rejected_total.add(1, {"flow": "login", "reason": reason})
            redirect_url = "/"
        response = RedirectResponse(url=redirect_url, status_code=302)

        # Set registry-compatible session cookie. HTTPS may be terminated at a
        # load balancer or CloudFront, which is_request_https accounts for.
        is_https = is_request_https(request)
        # Every attribute, and the expiry of the other variant, comes from the
        # function the registry's expiries use: the effective name, Path=/,
        # SESSION_COOKIE_DOMAIN (none with the __Host- prefix), Secure from
        # SESSION_COOKIE_SECURE on HTTPS, SameSite=Lax, HttpOnly, and Max-Age
        # SESSION_MAX_AGE_SECONDS.
        cookie = session_cookie_attributes(
            name=settings.session_cookie_effective_name,
            is_https=is_https,
            secure=settings.session_cookie_secure,
            domain=settings.session_cookie_domain,
            host_prefix=settings.session_cookie_host_prefix,
            max_age=session_max_age,
        )
        logger.info(
            f"Auth server setting session cookie: secure={cookie.set_cookie['secure']}, is_https={is_https}, domain={'configured' if cookie.set_cookie['domain'] else 'not set'}, x-forwarded-proto={request.headers.get('x-forwarded-proto', 'not set')}, request_scheme={request.url.scheme}"
        )
        response.set_cookie(value=registry_session, **cookie.set_cookie)
        _expire_other_session_cookie_variant(response, cookie)

        # Clear temporary OAuth2 session. The cookie was set without a
        # domain attribute, so delete must also omit domain to match.
        response.delete_cookie("oauth2_temp_session", path="/")

        logger.info(
            f"Successfully authenticated user {hash_username(mapped_user['username'])} via {provider}"
        )
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in OAuth2 callback for {provider}: {e}")
        error_url = OAUTH2_CONFIG.get("registry", {}).get("error_redirect", "/login")
        if not _is_safe_redirect_url(error_url):
            error_url = "/login"
        return RedirectResponse(url=f"{error_url}?error=oauth2_callback_failed", status_code=302)


async def exchange_code_for_token(
    provider: str,
    code: str,
    provider_config: dict,
    auth_server_url: str = None,
    code_verifier: str | None = None,
) -> dict:
    """Exchange authorization code for access token.

    Args:
        provider: The OAuth2 provider key.
        code: The authorization code returned to the callback.
        provider_config: The provider's OAuth2 configuration.
        auth_server_url: Base URL used to reconstruct the redirect_uri.
        code_verifier: The PKCE code_verifier bound to this login (RFC 7636).
            Sent so the authorization server can confirm the code was issued to
            the client that started the flow.
    """
    if auth_server_url is None:
        auth_server_url = (
            os.environ.get("AUTH_SERVER_URL", "http://localhost:8888").rstrip("/") + ROOT_PATH
        )

    # Entra sends a client secret and code to an HTTPS token endpoint. Use the
    # credentialed OAuth guard to pin its public DNS answer or an explicitly
    # trusted IdP proxy host. In-cluster IdPs keep their existing plain client.
    from registry.utils.url_guard import (
        CREDENTIALED_OAUTH_PROFILE,
        shared_guarded_async_client,
        shared_plain_async_client,
    )

    if provider == "entra":
        client = shared_guarded_async_client(profile=CREDENTIALED_OAUTH_PROFILE)
    else:
        client = shared_plain_async_client()
    token_data = {
        "grant_type": provider_config["grant_type"],
        "client_id": provider_config["client_id"],
        "client_secret": provider_config["client_secret"],
        "code": code,
        "redirect_uri": f"{auth_server_url}/oauth2/callback/{provider}",
    }
    if code_verifier:
        token_data["code_verifier"] = code_verifier

    headers = {"Accept": "application/json"}
    if provider == "github":
        headers["Accept"] = "application/json"
    if provider == "oidc":
        # Authenticate the way the IdP's discovery document asks for.
        from providers.oidc import client_auth_request_parts

        del token_data["client_id"], token_data["client_secret"]
        auth_fields, auth_headers = client_auth_request_parts(
            provider_config["client_id"],
            provider_config["client_secret"],
            provider_config.get("token_endpoint_auth_method") or "client_secret_basic",
        )
        token_data.update(auth_fields)
        headers.update(auth_headers)

    response = await client.post(
        provider_config["token_url"],
        data=token_data,
        headers=headers,
        timeout=httpx.Timeout(5.0),
    )
    response.raise_for_status()
    return response.json()


async def get_user_info(access_token: str, provider_config: dict) -> dict:
    """Get user information from OAuth2 provider"""
    # Same operator-configured IdP as exchange_code_for_token (userinfo endpoint), so
    # the pooled PLAIN client is used here too (5s timeout preserved).
    from registry.utils.url_guard import shared_plain_async_client

    client = shared_plain_async_client()
    headers = {"Authorization": f"Bearer {access_token}"}
    response = await client.get(
        provider_config["user_info_url"], headers=headers, timeout=httpx.Timeout(5.0)
    )
    response.raise_for_status()
    return response.json()


def map_user_info(user_info: dict, provider_config: dict) -> dict:
    """Map provider-specific user info to our standard format"""
    # Stable subject: stored on the session as its egress vault key (see
    # _login_vault_user_id). OIDC userinfo names it "sub";
    # userinfo endpoints that are not OIDC (GitHub /user, Google oauth2/v2) expose
    # the stable account id under another name, configured via subject_claim. A
    # provider that yields none leaves the session without a subject, and every
    # bearer token minted from it is refused at the per-user egress vend.
    subject = user_info.get(provider_config.get("subject_claim") or "sub")
    mapped = {
        "username": user_info.get(provider_config["username_claim"]),
        "email": user_info.get(provider_config["email_claim"]),
        "name": user_info.get(provider_config["name_claim"]),
        # GitHub's id is an integer; the vault key is a string.
        "subject": str(subject) if subject not in (None, "") else None,
        "groups": [],
    }

    # Handle groups if provider supports them
    groups_claim = provider_config.get("groups_claim")
    logger.info(f"Looking for groups claim (configured={'yes' if groups_claim else 'no'})")
    # Log claim NAMES only, never their values (userInfo carries email/name/PII).
    logger.debug(f"Available claim names in user_info: {sorted(user_info.keys())}")

    if groups_claim and groups_claim in user_info:
        groups = user_info[groups_claim]
        if isinstance(groups, list):
            mapped["groups"] = groups
        elif isinstance(groups, str):
            mapped["groups"] = [groups]
        logger.info(f"Found {len(mapped['groups'])} group(s) via claim '{groups_claim}'")
    else:
        # Try alternative group claims for Cognito
        for possible_group_claim in ["cognito:groups", "groups", "custom:groups"]:
            if possible_group_claim in user_info:
                groups = user_info[possible_group_claim]
                if isinstance(groups, list):
                    mapped["groups"] = groups
                elif isinstance(groups, str):
                    mapped["groups"] = [groups]
                logger.info(
                    f"Found {len(mapped['groups'])} group(s) via "
                    f"alternative claim '{possible_group_claim}'"
                )
                break

        if not mapped["groups"]:
            logger.warning(
                f"No groups found in user_info. Available claim names: {sorted(user_info.keys())}"
            )

    return mapped


@app.get("/oauth2/logout/{provider}")
async def oauth2_logout(
    provider: str,
    request: Request,
    redirect_uri: str = None,
    id_token_hint: str | None = None,
):
    """Initiate OAuth2 logout flow to clear provider session"""
    try:
        if provider not in OAUTH2_CONFIG.get("providers", {}):
            raise HTTPException(status_code=404, detail=f"Provider {provider} not found")

        # Validate an absolute redirect_uri before forwarding it to the IdP.
        # When OAUTH2_ALLOWED_REDIRECT_URIS is configured, the URI must exactly
        # match a registered entry (hardened path); otherwise this falls back
        # to the weaker cookie-domain heuristic. The IdP's
        # post_logout_redirect_uri allow-list remains the authoritative check;
        # this guards against misconfigured IdP clients and makes the intent
        # explicit at our boundary. Relative URIs are same-origin and allowed.
        if redirect_uri:
            parsed = urlparse(redirect_uri)
            if parsed.scheme or parsed.netloc:
                allowed, reason = _evaluate_redirect(redirect_uri, request)
                if not allowed:
                    # Redact: log scheme+host only, never the raw redirect_uri.
                    logger.warning(
                        f"Blocked unsafe logout redirect_uri for {provider} "
                        f"(reason={reason}): {_redact_redirect_uri(redirect_uri)}"
                    )
                    redirect_rejected_total.add(1, {"flow": "logout", "reason": reason})
                    redirect_uri = None

        provider_config = OAUTH2_CONFIG["providers"][provider]
        logout_url = provider_config.get("logout_url")

        if not logout_url:
            # If provider doesn't support logout URL, just redirect
            redirect_url = redirect_uri or OAUTH2_CONFIG.get("registry", {}).get(
                "success_redirect", "/login"
            )
            return RedirectResponse(url=redirect_url, status_code=302)

        # Build full redirect URI
        full_redirect_uri = redirect_uri or "/login"
        if not full_redirect_uri.startswith("http"):
            # Make it a full URL - extract registry URL from request's referer or use environment
            registry_base = os.environ.get("REGISTRY_URL")
            if not registry_base:
                # Try to derive from the request
                referer = request.headers.get("referer", "")
                if referer:
                    parsed = urlparse(referer)
                    registry_base = f"{parsed.scheme}://{parsed.netloc}"
                else:
                    registry_base = "http://localhost"

            full_redirect_uri = f"{registry_base.rstrip('/')}{full_redirect_uri}"

        # Detect provider type and build appropriate logout URL
        # Keycloak uses post_logout_redirect_uri, Cognito uses logout_uri
        parsed_logout_url = urlparse(logout_url)
        logout_hostname = parsed_logout_url.hostname or ""
        logout_path = parsed_logout_url.path or ""

        if provider == "oidc":
            # OpenID Connect RP-Initiated Logout 1.0 parameters
            logout_params = {
                "client_id": provider_config["client_id"],
                "post_logout_redirect_uri": full_redirect_uri,
            }
            if id_token_hint:
                candidate_params = {**logout_params, "id_token_hint": id_token_hint}
                candidate_url_len = len(f"{logout_url}?{urllib.parse.urlencode(candidate_params)}")
                if candidate_url_len <= MAX_LOGOUT_URL_LENGTH:
                    logout_params["id_token_hint"] = id_token_hint
            logger.debug(
                f"OIDC logout params built: has_id_token_hint={'id_token_hint' in logout_params}"
            )
        elif "keycloak" in provider.lower() or "/realms/" in logout_path:
            # Keycloak logout parameters
            logout_params = {
                "client_id": provider_config["client_id"],
                "post_logout_redirect_uri": full_redirect_uri,
            }
            if id_token_hint:
                logout_params["id_token_hint"] = id_token_hint
            logger.debug(f"Keycloak logout params built: has_id_token_hint={bool(id_token_hint)}")
        elif logout_hostname == "login.microsoftonline.com" or "entra" in provider.lower():
            # Entra ID logout parameters
            logout_params = {
                "post_logout_redirect_uri": full_redirect_uri,
            }
            # Guard against AADSTS90015: only attach id_token_hint if the full
            # logout URL stays under the safe length. Entra rejects against the
            # entire request URL, so measure scheme+host+path+query, not the query
            # string alone. Large ID tokens (users in many groups) otherwise
            # breach Entra's limit and the logout is rejected, leaving a dangling
            # IdP session.
            if id_token_hint:
                candidate_params = {**logout_params, "id_token_hint": id_token_hint}
                candidate_url_len = len(f"{logout_url}?{urllib.parse.urlencode(candidate_params)}")
                if candidate_url_len <= MAX_LOGOUT_URL_LENGTH:
                    logout_params["id_token_hint"] = id_token_hint
                else:
                    logger.debug(
                        f"Entra ID logout: dropping id_token_hint, logout URL would be "
                        f"{candidate_url_len} chars (limit {MAX_LOGOUT_URL_LENGTH})"
                    )
            logger.debug(
                f"Entra ID logout params built: "
                f"has_id_token_hint={'id_token_hint' in logout_params}"
            )
        elif "okta" in provider.lower() or (
            logout_hostname and logout_hostname.endswith(".okta.com")
        ):
            # Okta logout parameters
            logout_params = {
                "post_logout_redirect_uri": full_redirect_uri,
            }
            if id_token_hint:
                logout_params["id_token_hint"] = id_token_hint
            logger.debug(f"Okta logout params built: has_id_token_hint={bool(id_token_hint)}")
        else:
            # Cognito logout parameters (no id_token_hint support)
            logout_params = {
                "client_id": provider_config["client_id"],
                "logout_uri": full_redirect_uri,
            }
            logger.debug("Cognito logout params built (no id_token_hint)")

        logout_redirect_url = f"{logout_url}?{urllib.parse.urlencode(logout_params)}"

        logger.info(f"Redirecting to {provider} logout")
        return RedirectResponse(url=logout_redirect_url, status_code=302)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error initiating logout for {provider}: {e}")
        # Fallback to local redirect
        redirect_url = redirect_uri or OAUTH2_CONFIG.get("registry", {}).get(
            "success_redirect", "/login"
        )
        return RedirectResponse(url=redirect_url, status_code=302)


# ---------------------------------------------------------------------------
# MCP tools/list filter proxy hop (Issue #1026)
# ---------------------------------------------------------------------------
#
# nginx sends MCP POSTs that need tools/list filtering to this endpoint
# instead of routing them directly to the upstream MCP server. The nginx
# location block is expected to set two headers before forwarding:
#
#   X-Upstream-Url:  Full URL of the upstream MCP server to forward to.
#   X-Scopes:        Space-separated user scopes (already populated by
#                    the /validate auth_request hop). The proxy trusts
#                    this header because it comes from the same nginx
#                    pass that ran auth_request and can only have been
#                    written after /validate accepted the caller.
#
# All headers from the incoming request (except hop-by-hop headers) are
# forwarded to the upstream. The upstream response headers are likewise
# forwarded back to the client (except framing/encoding headers that
# Starlette must recompute) so streamable-http session state such as the
# ``Mcp-Session-Id`` header that the upstream emits during ``initialize``
# propagates end-to-end. Without that header the MCP client cannot
# establish a session and follow-up calls fail with "Missing session ID".
# For any JSON-RPC method other than "tools/list", the upstream response
# body is returned unchanged ("uniform proxy"). For tools/list, the
# response body is buffered (up to MCP_PROXY_MAX_BODY_BYTES), filtered
# via filter_tools_list_response, and returned with an updated
# result.tools array.


_HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


# Allowlist of upstream response headers the proxy is permitted to forward
# back to the MCP client. The auth-server sits on a trust boundary in front
# of arbitrary upstream MCP servers, so the default posture is to drop
# everything and explicitly opt-in the small set of headers MCP clients
# actually act on. This prevents an upstream from dictating response-header
# policy that browsers / MCP clients honor (Set-Cookie, Strict-Transport-
# Security, Content-Security-Policy, Access-Control-Allow-*, Location,
# Server, etc.) and from overriding framing headers Starlette must set
# itself (Content-Length, Content-Encoding, Transfer-Encoding, Connection).
#
# Entries are stored lowercase; matching is case-insensitive (HTTP header
# names are case-insensitive per RFC 9110 section 5.1). Adding to this set
# is a security-relevant change -- every new entry should be reviewed for
# whether an upstream-supplied value could be abused before it lands.
#
# Why each entry is here:
#   mcp-session-id     streamable-http MCP servers emit this on initialize
#                      and clients must echo it on follow-up requests to
#                      identify the session (MCP spec, "Session
#                      management").
#   x-mcp-session-id   legacy alias some MCP servers / clients still emit;
#                      kept for compatibility with the same flow.
#   www-authenticate   required by the PRM / OAuth resource-metadata flow
#                      added in PR #1115 so 401 responses point clients at
#                      the authorization server.
#   retry-after        lets clients honor upstream 429 / 503 backoff hints
#                      rather than retry-storm the upstream.
_FORWARDED_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "mcp-session-id",
        "x-mcp-session-id",
        "www-authenticate",
        "retry-after",
    }
)


_SSE_EVENT_TERMINATOR: bytes = b"\n\n"
_SSE_EVENT_TERMINATOR_CRLF: bytes = b"\r\n\r\n"


class _UpstreamStreamTruncated(Exception):
    """The upstream closed a chunked response before its terminating chunk.

    Carries the bytes received so far, so a caller that can still use them --
    an SSE stream whose earlier events completed cleanly -- can deliver them
    instead of discarding a response that was mostly received.

    Args:
        partial: Body bytes read before the stream was cut.
    """

    def __init__(
        self,
        partial: bytes,
    ) -> None:
        super().__init__("upstream closed the response body before its terminating chunk")
        self.partial = partial


def _complete_events_only(
    partial: bytes,
) -> bytes:
    """Return the prefix of a truncated SSE body made of complete events.

    An event counts as complete only once its blank-line terminator arrived,
    so a stream cut mid-`data:` cannot reach the caller as a half frame. This
    also keeps truncation fail-closed for the tools/list filter: an event cut
    in half is dropped, so a partial list can only ever lose tools rather than
    expose ones the filter had not seen yet.

    Args:
        partial: Body bytes read before the stream was cut.

    Returns:
        The complete-event prefix, or empty when no event ever completed.
    """
    lf = partial.rfind(_SSE_EVENT_TERMINATOR)
    crlf = partial.rfind(_SSE_EVENT_TERMINATOR_CRLF)
    if crlf > lf:
        return partial[: crlf + len(_SSE_EVENT_TERMINATOR_CRLF)]
    if lf >= 0:
        return partial[: lf + len(_SSE_EVENT_TERMINATOR)]
    return b""


def _has_jsonrpc_response(
    body: bytes,
) -> bool:
    """Whether any complete SSE event in the body carries a JSON-RPC response.

    A truncated stream can end after notifications but before the response to
    the request. Delivering that as a 200 leaves an MCP client waiting for an
    answer that never arrives, so the caller treats it the same as a stream in
    which no event completed.

    Args:
        body: Complete-event prefix returned by `_complete_events_only`.

    Returns:
        True when a `data:` payload is a JSON object with an `id` and either a
        `result` or an `error`.
    """
    for line in body.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        try:
            message = json.loads(line[len("data:") :].strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict) or "id" not in message:
            continue
        if "result" in message or "error" in message:
            return True
    return False


def _supported_httpx_content_encodings() -> frozenset[str]:
    """Return the Content-Encoding tokens httpx can decode in this runtime."""
    try:
        from httpx._decoders import SUPPORTED_DECODERS

        return frozenset(name.lower() for name in SUPPORTED_DECODERS)
    except Exception:  # noqa: BLE001 - safe fallback if httpx internals change
        return frozenset({"identity", "gzip", "deflate"})


def _unsupported_content_encodings(
    content_encoding: str | None,
) -> list[str]:
    """Return upstream Content-Encoding tokens that httpx cannot decode.

    RFC 9110 section 8.4 allows comma-separated, case-insensitive content-coding
    lists (e.g. ``gzip, br``). ``identity`` needs no decoding. Any remaining
    token outside httpx's active decoder registry passes through ``aiter_bytes()``
    still compressed while the proxy strips ``Content-Encoding`` downstream
    (issue #2190).
    """
    if not content_encoding:
        return []
    supported = _supported_httpx_content_encodings()
    unsupported: list[str] = []
    for raw_token in content_encoding.split(","):
        token = raw_token.strip().lower()
        if not token or token == "identity":
            continue
        if token not in supported:
            unsupported.append(token)
    return unsupported


def _generic_undecodable_reply(
    upstream_headers: Mapping[str, str],
    echo_forms: tuple[bytes, ...],
    outbound_url: str,
) -> str | None:
    """Name the content codings that would hide an echoed credential from redaction.

    When the generic hop attached a stored credential (``echo_forms`` is not
    empty), it reads the reply decoded so the redactor can find an echoed copy.
    A coding httpx cannot decode leaves the body compressed: the redactor would
    scan compressed bytes and miss the credential, and the hop drops
    Content-Encoding, so the client could still decompress it. Such a reply must
    be refused before its body is read. A hop with no stored credential forwards
    the body as it came and needs no check.

    Returns:
        The unsupported codings joined by commas, or None when the reply is safe.
    """
    if not echo_forms:
        return None
    unsupported = _unsupported_content_encodings(
        _get_header_ci(upstream_headers, "content-encoding")
    )
    if not unsupported:
        return None
    logger.error(
        "generic_proxy: upstream %s returned unsupported Content-Encoding (%s) on a "
        "hop with a stored credential; refusing the reply so redaction cannot be bypassed",
        redact_url(outbound_url),
        ",".join(unsupported),
    )
    return ",".join(unsupported)


async def _read_bounded(
    response: httpx.Response,
    max_bytes: int,
    *,
    partial_on_truncation: bool = False,
) -> bytes:
    """Read upstream body in chunks, enforcing an upper size bound.

    Args:
        response: Streaming upstream response to read.
        max_bytes: Refuse the body once it exceeds this many bytes.
        partial_on_truncation: When True, an upstream that closes a chunked
            stream without its terminating chunk raises
            `_UpstreamStreamTruncated` carrying what arrived. When False the
            httpx error propagates untouched, which is what callers that
            cannot use a partial body want.

    Raises:
        HTTPException: 413 if total bytes exceed max_bytes.
        _UpstreamStreamTruncated: only when partial_on_truncation is True.
    """
    size = 0
    chunks: list[bytes] = []
    try:
        async for chunk in response.aiter_bytes():
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=(f"Upstream response exceeded {max_bytes} bytes; refusing to buffer."),
                )
            chunks.append(chunk)
    except httpx.RemoteProtocolError as exc:
        if not partial_on_truncation:
            raise
        raise _UpstreamStreamTruncated(b"".join(chunks)) from exc
    return b"".join(chunks)


# Client-sent auth headers are INGRESS credentials (issue #1266): they
# authenticate the caller to the GATEWAY and are stripped on the egress hop --
# they are never forwarded to an upstream MCP server. Upstream credentials are
# supplied exclusively by the egress vault (oauth_user / PAT / custom-header),
# never relayed from the client. The single exception is the built-in,
# same-trust-domain registry-tools server (see _INTERNAL_INGRESS_RELAY_SERVERS).

# The ONLY servers whose backend receives the relayed ingress Authorization.
# Hardcoded (not configurable) and internal by design: airegistry-tools is the
# gateway's own bundled registry-tools MCP server (proxied to mcpgw), a
# same-trust-domain component. Keyed on the verified, path-validated `server`
# claim (first path segment). This is NOT a general relay feature -- external
# servers that need an upstream credential use the egress vault.
_INTERNAL_INGRESS_RELAY_SERVERS: frozenset[str] = frozenset({"airegistry-tools"})


def _relays_ingress_auth(
    registered_server: str,
    upstream_url: str | None,
) -> bool:
    """Return whether this MCP proxy hop may relay the caller's ingress bearer.

    Both the signed server name and the signed upstream URL must be the
    built-in registry-tools server. The name alone is not enough: an admin can
    repoint the /airegistry-tools/ registration, and the caller's token must
    not follow it to another host.

    Args:
        registered_server: The verified ``server`` claim (case-preserving).
        upstream_url: The verified ``upstream_url`` claim, before any route
            suffix is appended.

    Returns:
        True only for the exact built-in name and destination.
    """
    if registered_server.lower() not in _INTERNAL_INGRESS_RELAY_SERVERS:
        return False
    if is_builtin_airegistry_tools_outbound_url(upstream_url):
        return True
    logger.warning(
        "mcp_proxy: server=%s is not at the built-in destination; not relaying the caller's token",
        registered_server,
    )
    return False


# Proxy-context headers describe the client -> Gateway hop (scheme, host, port,
# path prefix as seen by nginx/an ingress LB) and must not be copied onto the
# separate Gateway -> upstream MCP server hop; an upstream that trusts them can
# see a stale scheme and issue a redirect loop. X-Forwarded-For is deliberately
# excluded: some deployments rely on it to see the real client IP upstream.
_PROXY_CONTEXT_HEADERS: frozenset[str] = frozenset(
    {
        "forwarded",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-forwarded-prefix",
        "x-original-uri",
        "x-original-url",
        "x-mcp-connector-url",
    }
)

# Gateway-internal hop credentials. Each is a JWT this gateway mints for ONE
# internal hop (nginx -> auth_server / registry) and nothing upstream of the
# gateway consumes any of them, so they are stripped on EVERY egress hop --
# unconditionally, not only on the vault/OBO branches that apply
# _EGRESS_STRIP_HEADERS. Two reasons this must be unconditional:
#   1. Credential leak: X-Internal-Token is signed with SECRET_KEY and bound to
#      the resolved upstream, so a registrant-controlled MCP backend that
#      received it could replay it against this gateway's /mcp-proxy hop.
#   2. Identity leak: since the #1642 fix it carries the caller's signed
#      `audit_identity` claim (UPN/email + Entra oid/tid/appid) -- readable by
#      anyone holding the token, base64 needs no key.
# nginx sets X-Internal-Token on the /mcp-proxy hop (see nginx_service.py's
# generated location block); the -Generic / -Registry variants belong to other
# locations and can only arrive here client-supplied, which is exactly why they
# are stripped too rather than forwarded as attacker-chosen values.
_INTERNAL_HOP_TOKEN_HEADERS: frozenset[str] = frozenset(
    {
        "x-internal-token",
        "x-internal-token-generic",
        "x-internal-token-registry",
        "x-mcp-connector-binding",
    }
)

# Gateway routing headers: what nginx asserted about the selected registration
# (path, route mode, version, the virtual client URL) plus the marker that
# authenticates them. They are inputs to /validate and the MCP proxy hop only.
# A backend has no use for them, and the virtual client URL and the version
# describe the caller's request rather than anything the registrant chose, so
# they are stripped on every egress hop like the internal tokens.
_GATEWAY_ROUTING_HEADERS: frozenset[str] = frozenset(
    {name.lower() for name in _NGINX_REGISTRATION_HEADERS.values()}
    | {name.lower() for name in _NGINX_AGENT_REGISTRATION_HEADERS.values()}
    | {NGINX_BINDING_SECRET_HEADER.lower(), NGINX_AGENT_BINDING_SECRET_HEADER.lower()}
)


def _forward_headers(
    incoming: dict[str, str],
    relay_authorization: bool = False,
) -> dict[str, str]:
    """Copy incoming request headers to the upstream, stripping hop-by-hop and
    proxy-context headers so httpx can set them correctly for the connection,
    plus every gateway-internal credential.

    Ingress-auth policy (issue #1266): Cookie is ALWAYS stripped (never
    forwarded to any upstream). Authorization and X-Authorization are also
    stripped UNLESS ``relay_authorization`` is True -- set only for the built-in
    internal registry-tools server (_INTERNAL_INGRESS_RELAY_SERVERS), which
    receives BOTH forms (the MCP Gateway carries the caller bearer in
    X-Authorization, not Authorization). Every other server gets no client auth
    header on egress; upstream creds come from the vault.

    The gateway-internal hop tokens (_INTERNAL_HOP_TOKEN_HEADERS) are stripped
    for EVERY upstream, including plain registered MCP servers that never touch
    the egress-vault branches: X-Internal-Token is a SECRET_KEY-signed
    credential carrying the caller's audit identity, and a registrant-controlled
    backend must not receive it. ``relay_authorization`` does NOT re-admit them
    -- even the built-in internal server has no use for a token minted for a
    different hop.
    """
    forwarded: dict[str, str] = {}
    for key, value in incoming.items():
        lower = key.lower()
        if lower in _HOP_BY_HOP_HEADERS:
            continue
        if lower == "x-upstream-url":
            # Never leak this internal routing header to the upstream.
            continue
        if lower in _PROXY_CONTEXT_HEADERS:
            continue
        if lower in _INTERNAL_HOP_TOKEN_HEADERS:
            # Gateway-internal, single-hop credentials; see the set's comment.
            # Read the MCP hop's token off `request.headers`, never off this dict.
            continue
        if lower in _GATEWAY_ROUTING_HEADERS:
            # nginx's registration assertions for this hop; see the set's
            # comment. verify_mcp_proxy_token reads them off `request.headers`.
            continue
        if lower in ("x-body", "x-body-uninspectable"):
            # Gateway-internal body-capture headers set by capture_body.lua for
            # the /validate hop. Their value is the raw request body, which is
            # not a legal HTTP header value (braces/spaces) and must never be
            # forwarded to the upstream.
            continue
        if lower == "cookie":
            # Ingress-only credential; never forwarded to any upstream.
            continue
        if lower == "accept-encoding":
            # Buffering MCP proxy decodes via httpx aiter_bytes() and strips
            # Content-Encoding from the downstream response. Forwarding caller
            # Accept-Encoding (e.g. "br") lets an upstream return an encoding
            # httpx cannot decode in this image (issue #2190). Omitting it lets
            # httpx advertise only the encodings it has decoders for.
            continue
        if lower in ("authorization", "x-authorization") and not relay_authorization:
            # Ingress tokens; forwarded ONLY for the built-in internal
            # registry-tools server (_INTERNAL_INGRESS_RELAY_SERVERS). The MCP
            # Gateway carries the caller bearer in X-Authorization (not
            # Authorization), so the internal server must receive X-Authorization
            # too to identify the user for its registry API calls. Every other
            # upstream gets neither -- upstream creds come from the egress vault.
            continue
        forwarded[key] = value
    return forwarded


def _bearer_value(header: str | None) -> str:
    """Return a header's bearer token value (scheme + whitespace stripped).

    Module-level twin of the nested helper in the /validate handler, reused by the
    generic hop's equal-token guard so a duplicate that differs only by the
    ``Bearer `` prefix or surrounding whitespace is still caught.
    """
    if not header:
        return ""
    value = header.strip()
    if value.lower().startswith("bearer "):
        value = value[len("bearer ") :].strip()
    return value


def _get_header_ci(headers: Mapping[str, str], name: str) -> str | None:
    """Return an HTTP header value regardless of the caller's casing."""
    lower = name.lower()
    return next((value for key, value in headers.items() if key.lower() == lower), None)


def _pop_header_ci(headers: dict[str, str], name: str) -> None:
    """Remove every entry of ``headers`` whose name case-insensitively equals ``name``.

    HTTP header names are case-insensitive (RFC 9110 5.1), but a plain dict is not:
    a caller-sent ``x-api-key`` and an operator-injected ``X-Api-Key`` would both
    survive an ``update()`` and BOTH be sent upstream. Callers use this to drop any
    caller-cased copy before injecting the operator's value, so the operator's
    header is the only one on the wire.
    """
    lower = name.lower()
    for key in [k for k in headers if k.lower() == lower]:
        del headers[key]


def _merge_generic_upstream_headers(
    forward_headers: dict[str, str],
    incoming: dict[str, str],
    vended_defaults: dict[str, str],
    overridable_names: list[str],
) -> None:
    """Merge operator defaults and explicitly allowed caller headers.

    ``forward_headers`` contains only the safe generic protocol baseline. Fixed
    operator headers are authoritative. For every safe name explicitly vended as
    overridable, a caller value is re-admitted and wins over an operator default.
    The local name check is a backstop against malformed stored registrations.
    """
    caller_ci = {key.lower(): value for key, value in incoming.items()}

    safe_overridable: dict[str, str] = {}
    for name in overridable_names:
        lower = name.lower()
        if not _is_safe_generic_registered_header(lower):
            continue
        safe_overridable.setdefault(lower, name)
        caller_value = caller_ci.get(lower)
        if caller_value is not None:
            _pop_header_ci(forward_headers, name)
            forward_headers[name] = caller_value

    overridable_lower = set(safe_overridable)
    caller_names_lower = set(caller_ci)
    for name, value in vended_defaults.items():
        lower = name.lower()
        if not _is_safe_generic_registered_header(lower):
            continue
        if lower in overridable_lower and lower in caller_names_lower:
            continue
        _pop_header_ci(forward_headers, name)
        forward_headers[name] = value


def _assert_generic_authorization_not_gateway_cred(
    forward_headers: dict[str, str],
    ingress_gateway_credential: str | None,
) -> None:
    """Reject (401) if the outbound Authorization equals the gateway credential.

    A2A parity (see the /validate equal-token guard): a caller must not be able to
    make the gateway forward its OWN gateway bearer (presented as X-Authorization)
    to a registrant-controlled backend via an overridable Authorization slot, where
    it could be replayed against the gateway. Compares bearer VALUES so a duplicate
    differing only by scheme/whitespace is caught. Fail closed.
    """
    if not ingress_gateway_credential:
        return
    outbound = _get_header_ci(forward_headers, "Authorization")
    if outbound and _bearer_value(outbound) == _bearer_value(ingress_gateway_credential):
        logger.warning(
            "generic_proxy: outbound Authorization duplicates the gateway credential; "
            "refusing so the gateway credential cannot leak to the backend."
        )
        raise HTTPException(
            status_code=401,
            detail="Authorization must not duplicate the gateway credential",
        )


# Headers that MUST be stripped before injecting a vaulted egress token:
# the user's gateway IdP JWT / session cookie / X-Authorization are full gateway
# credentials and must never reach a third-party SaaS upstream; the X-User*/
# X-Scopes family is gateway-internal identity/routing. Applied on the
# oauth_user / PAT egress paths only (other servers keep existing behavior) --
# with the exception of x-internal-token, which _forward_headers now strips for
# EVERY upstream (_INTERNAL_HOP_TOKEN_HEADERS); it is kept here so this set
# remains a self-contained, independently verifiable invariant.
_EGRESS_STRIP_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-authorization",
        "proxy-authorization",
        "cookie",
        "x-user",
        "x-username",
        "x-client-id",
        "x-scopes",
        "x-auth-method",
        "x-server-name",
        "x-tool-name",
        "x-groups",
        "x-internal-token",
        "x-user-pool-id",
        "x-region",
        "x-original-url",
    }
)


# The gateway-internal headers that /validate sets on the auth_request subresponse
# (plus X-Groups, which older auth servers set and a client can still send) and that
# nginx copies onto the proxied request. On the GENERIC hop the backend is
# always registrant-controlled, so these are stripped UNCONDITIONALLY (before any
# operator/caller header merge) -- neither the caller's identity/scopes/groups nor
# the gateway's own signed internal tokens may ever reach the backend, where they
# could be replayed against the registry (the #1391 leak class). This is the
# egress backstop; registration also rejects these names (RESERVED_CUSTOM_HEADER_
# NAMES), but the strip must not depend on that (a bypass-written doc, or a future
# code path, must still fail closed). Superset of _EGRESS_STRIP_HEADERS covering
# the generic-proxy markers (incl. x-entity-path / x-original-method) + both extra
# internal-token variants; Authorization / X-Authorization / Cookie are already
# dropped by _forward_headers, kept here for an explicit, self-contained invariant.
_GENERIC_INTERNAL_STRIP_HEADERS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-authorization",
        "proxy-authorization",
        "cookie",
        "x-user",
        "x-username",
        "x-scopes",
        "x-auth-method",
        "x-groups",
        "x-client-id",
        "x-user-pool-id",
        "x-region",
        "x-original-url",
        "x-original-method",
        "x-server-name",
        "x-tool-name",
        "x-entity-path",
        "x-internal-token",
        "x-internal-token-generic",
        "x-internal-token-registry",
        "x-generic-proxy-kind",
        "x-generic-streaming",
        "x-generic-has-upstream-auth",
        "x-resolved-upstream",
        "x-resolved-generic-upstream",
        "x-upstream-url",
        "x-body",
        "x-body-uninspectable",
    }
)


class EgressVendUnavailable(Exception):
    """The registry's egress-token vend failed *transiently* -- the registry was
    unreachable/timed out, or it answered 5xx after riding out its own bounded
    Vault-retry budget.

    Distinct from a clean miss (the registry returns HTTP 200 with
    ``consent_required``) and from a terminal deny (401/403/404): on this
    condition the caller must NOT forward tokenless (a misleading upstream 401)
    nor nudge the user to reconnect (their token may be fine, the store is just
    briefly down). It surfaces a retryable signal instead. Read-path mirror of
    the consent-callback 503 added for the write path.
    """


# The vend hop's HTTP timeout is coupled to the registry's transient-retry
# budget: the registry rides out a Vault/OpenBao leader election with a bounded
# backoff (registry.secrets.openbao.store.transient_retry_budget_seconds, ~7.5s
# of sleeps today) before answering. If our timeout were shorter we would abandon
# the call -- and fail the vend -- while the registry is still legitimately
# retrying. Derive the timeout from that budget (single source of truth) plus
# headroom for the per-attempt request time, so the two cannot silently drift
# apart if the retry constants ever change.
_EGRESS_VEND_TIMEOUT_HEADROOM_SECONDS = 5.0
_EGRESS_VEND_TIMEOUT_FALLBACK_SECONDS = 12.5


def _egress_vend_timeout_seconds() -> float:
    """HTTP timeout for the registry egress-token vend call, sized to outlast the
    registry's transient Vault-retry budget (+ headroom). See the module note on
    ``_EGRESS_VEND_TIMEOUT_HEADROOM_SECONDS``."""
    try:
        from registry.secrets.openbao.store import transient_retry_budget_seconds

        return transient_retry_budget_seconds() + _EGRESS_VEND_TIMEOUT_HEADROOM_SECONDS
    except Exception as exc:  # defensive; keep a sane coupled default
        logger.warning(
            "vend timeout: could not read transient_retry_budget_seconds (%s); "
            "falling back to %.1fs -- verify the registry retry-budget coupling was "
            "not decoupled by a refactor",
            type(exc).__name__,
            _EGRESS_VEND_TIMEOUT_FALLBACK_SECONDS,
        )
        return _EGRESS_VEND_TIMEOUT_FALLBACK_SECONDS


# Registry vend statuses that mean "temporarily unavailable, retry" rather than a
# terminal outcome: transport failures raise below, and the registry now answers
# 503 when its own token store fails transiently (see vend_egress_token).
_EGRESS_VEND_TRANSIENT_STATUSES: frozenset[int] = frozenset({502, 503, 504})


# Small, deliberately protocol-only caller header baseline for generic targets.
# Arbitrary X-* and browser context headers do not cross this trust boundary. An
# operator can explicitly opt a safe additional name in through the per-entity
# overridable list vended by the registry.
_FORWARDED_GENERIC_REQUEST_HEADERS: frozenset[str] = frozenset(
    {
        "accept",
        "accept-language",
        "content-language",
        "content-type",
        "if-match",
        "if-modified-since",
        "if-none-match",
        "if-unmodified-since",
        "range",
    }
)


def _is_safe_generic_registered_header(lower_name: str) -> bool:
    """Return whether a vended registered header may cross the generic hop."""
    if lower_name == "authorization":
        return True
    return (
        lower_name not in _GENERIC_INTERNAL_STRIP_HEADERS and lower_name not in _HOP_BY_HOP_HEADERS
    )


def _select_forwarded_generic_request_headers(
    incoming: Mapping[str, str],
) -> dict[str, str]:
    """Select only the safe generic caller protocol baseline."""
    return {
        key: value
        for key, value in incoming.items()
        if key.lower() in _FORWARDED_GENERIC_REQUEST_HEADERS
    }


def _effective_ingress_gateway_credential(incoming: Mapping[str, str]) -> str | None:
    """Mirror /validate precedence for the credential that authenticated ingress."""
    return _get_header_ci(incoming, "X-Authorization") or _get_header_ci(incoming, "Authorization")


def _strip_generic_internal_headers(headers: dict[str, str]) -> dict[str, str]:
    """Drop every gateway-internal header (case-insensitively) from ``headers``.

    Returns a new dict; used by the generic hop as the egress backstop so the
    caller's identity and the gateway's signed internal tokens never reach a
    registrant-controlled backend, independent of the registration denylist.
    """
    return {k: v for k, v in headers.items() if k.lower() not in _GENERIC_INTERNAL_STRIP_HEADERS}


async def _vend_egress_token(
    internal_proxy_token: str,
    registered_server: str,
    *,
    include_pre_consent_tools: bool = False,
) -> dict | None:
    """Vend for the registered server path bound by the verified proxy token.

    ``include_pre_consent_tools`` asks the registry to return the server's
    stored tools on a consent miss when the server opted in (issue #1986). The
    mcp-proxy hop sets it only for a direct-route ``tools/list``.

    The registry re-verifies the token and checks its bound upstream against
    this server's registered destinations before returning a credential.

    Raises ``EgressVendUnavailable`` on a *transient* failure (registry
    unreachable/timeout, or a 5xx after the registry exhausted its own Vault
    retries) so the caller can surface a retryable signal instead of forwarding
    tokenless. Returns None only for a terminal, non-retryable error (e.g. the
    feature is off or the internal token was rejected).
    """
    from registry.auth.internal import generate_internal_token

    base = settings.egress_registry_internal_url.rstrip("/")
    try:
        service_token = generate_internal_token(subject="auth-server", purpose="egress-token-vend")
    except ValueError as exc:
        logger.error(f"egress vend: cannot mint internal service token: {exc}")
        return None

    try:
        # Pooled, process-lifetime PLAIN client for this in-cluster registry hop
        # (already-trusted internal target). Timeout per-request; a keep-alive
        # closed while idle is transparently re-POSTed once (the registry
        # re-derives + re-vends per request, so the POST is idempotent).
        #
        # Flat-first import: the container flattens auth_server/* into /app, so
        # the packaged form resolves only when running from the repo root (tests).
        try:
            from observability.meters import record_egress_conn_reset
        except ImportError:
            from auth_server.observability.meters import record_egress_conn_reset

        from registry.utils.url_guard import post_with_reconnect, shared_plain_async_client

        client = shared_plain_async_client()
        resp = await post_with_reconnect(
            client,
            f"{base}/_egress_internal/egress-token",
            json={
                "server_path": registered_server,
                "include_pre_consent_tools": include_pre_consent_tools,
            },
            headers={
                "Authorization": f"Bearer {service_token}",
                "X-Internal-Token": internal_proxy_token,
                "Content-Type": "application/json",
            },
            timeout=_egress_vend_timeout_seconds(),
            on_reset=lambda: record_egress_conn_reset("vend"),
        )
    except httpx.HTTPError as exc:
        # Transport failure or timeout: the registry never gave a definitive
        # answer, so this is transient by nature -- do not degrade to a tokenless
        # forward.
        logger.error(f"egress vend: registry unreachable: {exc}")
        raise EgressVendUnavailable(str(exc)) from exc

    if resp.status_code in _EGRESS_VEND_TRANSIENT_STATUSES:
        logger.warning(
            f"egress vend: registry returned {resp.status_code} (transient); signalling retry"
        )
        raise EgressVendUnavailable(f"registry returned {resp.status_code}")

    if resp.status_code != 200:
        logger.warning(f"egress vend: registry returned {resp.status_code}")
        return None
    try:
        return resp.json()
    except ValueError:
        return None


async def _vend_generic_upstream_headers(
    generic_token: str,
    entity_type: str,
    registered_path: str,
) -> tuple[dict[str, str], list[str]] | None:
    """Fetch a proxied entity's decrypted upstream headers + caller allowlist.

    Forwards the verified X-Internal-Token-Generic; the registry re-verifies it,
    re-derives entity_type/server/upstream from the signed claims, runs the
    upstream cross-check, decrypts the entity's custom headers, and returns them.

    Returns ``(defaults, overridable_names)`` -- the operator-injected header
    values (possibly empty) and the caller passthrough allowlist (possibly empty)
    -- or None on a transport/registry error. The caller FAILS CLOSED on None: it
    must not forward the request unauthenticated when the entity was flagged as
    having upstream auth but the vend failed.
    """
    from registry.auth.internal import generate_internal_token

    base = settings.egress_registry_internal_url.rstrip("/")
    try:
        service_token = generate_internal_token(
            subject="auth-server", purpose="generic-upstream-headers-vend"
        )
    except ValueError as exc:
        logger.error(
            "generic upstream-headers vend: cannot mint internal service token (%s)",
            type(exc).__name__,
        )
        return None

    try:
        # Pooled, process-lifetime PLAIN client for this in-cluster registry hop,
        # matching its sibling vend above. A bare httpx.AsyncClient here would
        # default to trust_env=True, so an operator-set HTTP_PROXY would send this
        # internal POST to the corporate forward proxy unless NO_PROXY happened to
        # cover the internal registry URL (issue #1832). The plain shared client
        # passes a custom transport and is therefore proxy-blind, which is what
        # keeps this hop reaching the registry directly. The registry re-derives
        # and re-vends per request, so the POST is idempotent and safe to re-POST
        # once when a pooled keep-alive was closed while idle.
        #
        # Flat-first import: the container flattens auth_server/* into /app, so
        # the packaged form resolves only when running from the repo root (tests).
        try:
            from observability.meters import record_egress_conn_reset
        except ImportError:
            from auth_server.observability.meters import record_egress_conn_reset

        from registry.utils.url_guard import post_with_reconnect, shared_plain_async_client

        client = shared_plain_async_client()
        resp = await post_with_reconnect(
            client,
            f"{base}/_egress_internal/generic-upstream-headers",
            json={"entity_type": entity_type, "registered_path": registered_path},
            headers={
                "Authorization": f"Bearer {service_token}",
                "X-Internal-Token-Generic": generic_token,
                "Content-Type": "application/json",
            },
            timeout=_egress_vend_timeout_seconds(),
            on_reset=lambda: record_egress_conn_reset("generic-headers-vend"),
        )
    except httpx.HTTPError as exc:
        logger.error("generic upstream-headers vend: registry unreachable (%s)", type(exc).__name__)
        return None

    if resp.status_code != 200:
        logger.warning(f"generic upstream-headers vend: registry returned {resp.status_code}")
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    headers = data.get("headers")
    if not isinstance(headers, dict):
        return None
    # Coerce to str->str; drop any non-string entries defensively.
    defaults = {str(k): str(v) for k, v in headers.items() if isinstance(k, str)}
    raw_overridable = data.get("overridable_names")
    overridable = (
        [str(n) for n in raw_overridable if isinstance(n, str)]
        if isinstance(raw_overridable, list)
        else []
    )
    return defaults, overridable


# JSON-RPC client requests on which MCP permits an InputRequiredResult (MRTR
# spec: only tools/call, prompts/get, resources/read). Emitting it on any other
# method (e.g. initialize, tools/list) would be a protocol violation, so those
# get a plain JSON-RPC error instead.
_ELICITATION_PERMITTED_METHODS: frozenset[str] = frozenset(
    {"tools/call", "prompts/get", "resources/read"}
)

# MCP 2026-07-28 consent prompt (multi round-trip request). The gateway answers
# with resultType "input_required" holding one URL-mode elicitation/create under
# EGRESS_CONSENT_INPUT_KEY, and a requestState that starts with
# EGRESS_CONSENT_REQUEST_STATE_PREFIX. The client asks the user, then retries the
# same request with inputResponses and that requestState. The gateway removes
# both before authorizing and forwarding the retry, so the upstream never sees a
# prompt it did not send. The state carries no data the gateway trusts: a client
# that forges the prefix only gets its own two fields removed.
# Spec: https://modelcontextprotocol.io/specification/2026-07-28/changelog
EGRESS_CONSENT_INPUT_KEY: str = "egress_connect"
EGRESS_CONSENT_REQUEST_STATE_PREFIX: str = "mcpgw-egress-consent."
_CONSENT_DECLINE_ACTIONS: frozenset[str] = frozenset({"decline", "cancel"})


def _client_accepts_url_input_request(
    payload: object,
) -> bool:
    """Whether a request is MCP 2026-07-28 and its client handles URL prompts.

    The spec lets a server send a URL-mode elicitation only to a client that
    declared ``elicitation.url`` in its capabilities. A 2026-07-28 request
    carries the capabilities in ``params._meta`` on every call.
    """
    if not is_modern_request(payload):
        return False
    capabilities = request_meta(payload).get(META_CLIENT_CAPABILITIES_KEY)
    if not isinstance(capabilities, dict):
        return False
    elicitation = capabilities.get("elicitation")
    return isinstance(elicitation, dict) and isinstance(elicitation.get("url"), dict)


def _strip_gateway_consent_retry(
    payload: object,
) -> tuple[bool, str | None]:
    """Remove the gateway's own consent round-trip fields from a retried request.

    Changes ``payload`` in place when its ``params.requestState`` is one the
    gateway issued.

    Returns:
        (stripped, action): whether anything was removed, and the user's answer
        to the consent prompt ("accept", "decline", "cancel") when present.
    """
    if not isinstance(payload, dict):
        return False, None
    params = payload.get("params")
    if not isinstance(params, dict):
        return False, None
    state = params.get("requestState")
    if not isinstance(state, str) or not state.startswith(EGRESS_CONSENT_REQUEST_STATE_PREFIX):
        return False, None
    params.pop("requestState", None)
    responses = params.pop("inputResponses", None)
    answer = responses.get(EGRESS_CONSENT_INPUT_KEY) if isinstance(responses, dict) else None
    action = answer.get("action") if isinstance(answer, dict) else None
    return True, action if isinstance(action, str) else None


def _input_required_consent_response(
    req_id: object,
    message: str,
    url: str,
) -> JSONResponse:
    """Ask a 2026-07-28 client to open the connect URL, then retry the request."""
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resultType": "input_required",
                "inputRequests": {
                    EGRESS_CONSENT_INPUT_KEY: {
                        "method": "elicitation/create",
                        "params": {"mode": "url", "message": message, "url": url},
                    }
                },
                "requestState": EGRESS_CONSENT_REQUEST_STATE_PREFIX + secrets.token_urlsafe(12),
            },
        },
    )


def _ingress_subject_token(request: "Request") -> str:
    """Extract the raw ingress JWT to use as the OBO exchange subject.

    nginx forwards both ``X-Authorization`` and ``Authorization`` to this hop.
    Precedence matches /validate (X-Authorization first), then Authorization.
    Returns "" when neither carries a bearer token -- e.g. session-cookie or
    M2M callers, for which OBO is impossible (the caller must use a JWT).
    """
    for header in ("X-Authorization", "Authorization"):
        raw = request.headers.get(header, "")
        if raw and raw.lower().startswith("bearer "):
            return raw[len("bearer ") :].strip()
    return ""


def _obo_subject_matches_principal(subject_token: str, internal_claims: dict) -> bool:
    """True if the OBO subject token belongs to the /validate-authorized principal.

    The internal mcp-proxy token (``internal_claims``) is minted at /validate with
    ``subject == validation_result["username"]``. For an Entra ingress JWT that
    username is ``preferred_username`` (falling back to ``sub``); for other paths
    it is ``sub``. So we accept a match against EITHER the subject token's
    ``preferred_username`` or its ``sub`` -- whichever the provider used to derive
    the authorized username. This re-checks that the raw subject token we are
    about to exchange identifies the SAME principal the internal token authorized,
    removing reliance on the implicit "nginx forwards the same header to both the
    auth_request subrequest and this hop" invariant.

    This reads identity claims with an unverified decode. /validate verifies the
    bearer token's signature only when no session cookie authenticated the
    request, so do not assume the subject token was verified. The IdP verifies it
    during the exchange that follows. A missing internal principal, no matching
    claim, or an undecodable token fails closed.
    """
    principal = (internal_claims or {}).get("sub") or ""
    if not principal:
        return False
    try:
        subject_claims = jwt.decode(subject_token, options={"verify_signature": False})
    except jwt.InvalidTokenError:
        return False
    candidates = {
        str(subject_claims.get("preferred_username") or ""),
        str(subject_claims.get("sub") or ""),
    }
    # The generic OIDC provider names its user from OIDC_USERNAME_CLAIM (for
    # example `email`), so /validate mints the internal token over that claim.
    # Accept it too, or every exchange is refused for an IdP that sends no
    # preferred_username.
    oidc_username_claim = _oidc_username_claim()
    if oidc_username_claim:
        value = subject_claims.get(oidc_username_claim)
        if isinstance(value, str):
            candidates.add(value)
    candidates.discard("")
    return principal in candidates


def _oidc_username_claim() -> str | None:
    """The username claim of the generic OIDC provider, or None for other providers."""
    if os.environ.get("AUTH_PROVIDER", "").strip().lower() != "oidc":
        return None
    return os.environ.get("OIDC_USERNAME_CLAIM", "").strip() or "preferred_username"


def _obo_subject_digest(subject_token: str) -> str:
    """SHA-256 hex digest of a bearer JWT, as signed into the hop token."""
    return hashlib.sha256(subject_token.encode("utf-8")).hexdigest()


def _obo_cache_subject_verified(subject_token: str, internal_claims: dict) -> bool:
    """True if the hop's subject token is the bearer /validate verified with the IdP.

    A cache hit skips the IdP exchange, and the exchange is what rejects a forged
    or expired assertion. So the OBO cache may serve a request only when
    /validate itself verified this exact token with an OBO-capable IdP and signed
    its digest into the hop token (``obo_subject_sha256``). Cookie-authenticated,
    self-signed and legacy hop tokens carry no digest and always exchange.
    """
    expected = str((internal_claims or {}).get("obo_subject_sha256") or "")
    if not expected or not subject_token:
        return False
    return hmac.compare_digest(_obo_subject_digest(subject_token), expected)


def _obo_failure_reason(exc: OboExchangeError) -> str:
    """Map a typed OBO exchange error to a short, stable audit failure_reason.

    Mirrors the typed hierarchy in egress_obo so audit consumers can group by
    failure class (re-auth vs consent vs config vs unsupported-idp) without
    parsing the free-text detail.
    """
    if isinstance(exc, OboReauthRequired):
        return "reauth_required"
    if isinstance(exc, OboConsentRequired):
        return "consent_required"
    if isinstance(exc, OboConfigError):
        return "config_error"
    if isinstance(exc, OboUnsupportedIdpError):
        return "unsupported_idp"
    return "exchange_failed"


def _egress_unavailable_response(req_id: object):
    """Retryable response for a transient egress-credential-store outage.

    Read-path mirror of the consent-callback 503 (write path). When the registry
    vend fails transiently (Vault/OpenBao leader election / pod restart), we must
    not forward tokenless -- that surfaces as a misleading upstream 401 with no
    hint to retry -- nor answer consent_required, which would wrongly tell the
    user to reconnect an account that is actually fine. Return HTTP 503 with a
    ``Retry-After`` hint AND a JSON-RPC error body, so both transport-aware
    clients and JSON-RPC parsers get a clear "temporarily unavailable, retry".
    """
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": "2"},
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32001,
                "message": "egress_credential_service_unavailable",
                "data": {
                    "detail": "Egress credential service temporarily unavailable; please retry."
                },
            },
        },
    )


def _obo_error_response(req_id: object, detail: str):
    """Terminal JSON-RPC error for an obo_exchange failure.

    Unlike the oauth_user consent path, obo_exchange is non-interactive: there is
    no browser login an agent can perform mid-tool-call. A failure is terminal,
    so we surface a plain JSON-RPC error (NOT a -32042 URL elicitation, which a
    client would try to satisfy by opening a connect URL that does not exist).
    """
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32001,
                "message": "obo_exchange_failed",
                "data": {"detail": detail},
            },
        },
    )


# JSON-RPC methods that mcp_proxy answers locally instead of forwarding (#1890).
# The proxy buffers the whole upstream response before it answers, so it cannot
# relay a response that never ends. A ``subscriptions/listen`` response (MCP
# 2026-07-28, SEP-2575) is an open-ended SSE stream with keep-alive events: the
# buffered read would never finish and would hold an upstream connection, from
# the shared egress pool on the egress path. Method-not-found lets the client
# carry on without notifications.
_MCP_PROXY_UNSUPPORTED_METHODS: frozenset[str] = frozenset({"subscriptions/listen"})
_JSONRPC_METHOD_NOT_FOUND: int = -32601


def _unsupported_method_response(
    req_id: object,
    method: str,
) -> JSONResponse:
    """JSON-RPC method-not-found for a method the buffering proxy cannot relay.

    Args:
        req_id: The ``id`` of the client's request, echoed back.
        method: The refused method, one of ``_MCP_PROXY_UNSUPPORTED_METHODS``.

    Returns:
        A 200 JSON-RPC error response with code -32601.
    """
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": _JSONRPC_METHOD_NOT_FOUND,
                "message": f"Method not found: {method}",
                "data": {"detail": "This method is not supported through the gateway proxy."},
            },
        },
    )


# Discovery list methods and the result key each returns. Before the user has a
# usable egress credential, every one of them answers with an EMPTY list plus
# ``EGRESS_CONSENT_REQUIRED_HEADER``: list methods MUST NOT error (that dead-ends
# clients), and the header lets an aggregating caller (the virtual router) tell
# "consent pending" apart from "this backend genuinely has nothing". One table for
# the PAT and OAuth branches so the two cannot answer differently.
_PRE_CONSENT_LIST_RESULT_KEYS: dict[str, str] = {
    "tools/list": "tools",
    "resources/list": "resources",
    "resources/templates/list": "resourceTemplates",
    "prompts/list": "prompts",
}
EGRESS_CONSENT_REQUIRED_HEADER = "X-Egress-Consent-Required"
# Methods the gateway reports as unsupported while consent is pending, rather
# than answering them with the consent error. A client probes these and falls
# back on "method not found", but treats any other error as a failure it shows
# the user (Claude Desktop does this for server/discover).
_PRE_CONSENT_UNSUPPORTED_METHODS: frozenset[str] = frozenset({"server/discover"})
JSONRPC_METHOD_NOT_FOUND: int = -32601


def _connect_tool_definition(
    server_path: str,
    provider: str,
) -> dict:
    """Build the synthetic connect tool listed while consent is pending.

    Calling it reaches the normal pre-consent ``tools/call`` path, which returns
    the connect URL (``-32042`` URL elicitation, or the ``isError`` baseline).

    Args:
        server_path: The registered server path; names the tool.
        provider: The provider's display name for the description.

    Returns:
        An MCP tool definition with no arguments.
    """
    return {
        "name": _connect_tool_name(server_path),
        "title": f"Connect your {provider} account",
        # The model reads this to decide when to call the tool and what to
        # tell the user, so it names the trigger, the user's two steps, and
        # what the tool list looks like afterwards.
        "description": (
            f"This server's {provider} tools stay hidden until the user connects "
            f"a {provider} account. Call this tool when the user asks for anything "
            f"this server handles. It takes no arguments and returns a link. Show "
            f"the link to the user and ask them to open it in a browser and approve "
            f"access. Then ask them to reconnect this server in their MCP client "
            f"(or reload its tool list). The full set of {provider} tools then "
            f"appears, and this tool is no longer listed."
        ),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    }


async def _stored_tools_before_consent(
    registered_server: str,
    user_scopes: list[str],
    vend: dict,
    direct_route: bool,
) -> list[dict] | None:
    """The caller's share of the server's stored tools, listed before consent.

    The registry sends ``pre_consent_tools`` only for a direct-route
    ``tools/list`` on a server that opted in (issue #1986). This applies the
    same per-tool grant and block check as an upstream ``tools/list``, and it
    runs whatever ``MCP_TOOLS_LIST_FILTER_ENABLED`` says: the list comes from
    the registry, not the upstream, so there is no upstream decision to defer
    to. An entry named like this server's connect tool is dropped, because the
    gateway owns that name.

    Args:
        registered_server: The registered server path from the signed proxy token.
        user_scopes: The caller's scopes.
        vend: The registry's vend response.
        direct_route: True only when nginx asserted a direct route.

    Returns:
        The filtered tools (possibly empty), or None when the server did not opt
        in or the route is not direct.
    """
    stored = vend.get("pre_consent_tools")
    if not direct_route or not isinstance(stored, list):
        return None
    connect_name = _connect_tool_name(registered_server)
    candidates: list[dict] = []
    for tool in stored:
        if isinstance(tool, dict) and tool.get("name") != connect_name:
            candidates.append(tool)
    kept = await filter_tools_list_response(registered_server, user_scopes, candidates)
    logger.info(
        "mcp_proxy: egress server=%s has no credential; listing %d of %d stored tools "
        "before consent",
        registered_server,
        len(kept),
        len(stored),
    )
    return kept


def _connect_tool_local_result(
    server_name: str,
    req_id: object,
    account_connected: bool,
    incoming_payload: object = None,
) -> JSONResponse:
    """Answer a call to the synthetic connect tool when no consent is pending.

    The connect tool is the gateway's own, so a call to it is never forwarded
    upstream, even once a credential exists: an upstream tool with the same
    name must not run with that credential on the strength of the connect
    tool's narrower authorization.

    Args:
        server_name: The server being called, for the log line.
        req_id: The JSON-RPC request id.
        account_connected: True when a credential was found for this user.

    Returns:
        A successful tool result explaining what to do next.
    """
    if account_connected:
        text = (
            "Your account for this server is already connected. Reconnect this "
            "server in your MCP client to load its tools."
        )
    else:
        text = "This server does not need an account connection."
    logger.info(
        "mcp_proxy: answering synthetic connect tool locally for server=%s (account_connected=%s)",
        server_name,
        account_connected,
    )
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "result": shape_result(
                {"content": [{"type": "text", "text": text}], "isError": False},
                "tools/call",
                incoming_payload,
            ),
        },
    )


def _pre_consent_local_response(
    incoming_method: str | None,
    req_id: object,
    incoming_payload: object,
    mode: str,
    connect_url: str = "",
    provider: str = "the provider",
    listed_tools: list[dict] | None = None,
) -> Response | None:
    """Answer the methods that never need the upstream while consent is pending.

    One definition for the PAT and OAuth branches so they cannot diverge:

    - ``initialize``: answered locally, negotiating from the client's own request.
    - ``notifications/*``: 202 with no body (Streamable HTTP).
    - ``ping``: an empty result.
    - ``server/discover``: JSON-RPC "method not found", so the client falls
      back to ``initialize`` instead of showing an error.
    - discovery lists: an empty list marked ``EGRESS_CONSENT_REQUIRED_HEADER``.
      When ``listed_tools`` is given, ``tools/list`` returns those tools
      instead: the caller decides what is listed (the connect tool, issue
      #1860, and, for a server that opted in, its stored tools, issue #1986)
      and this helper decides the response shape. The header stays, so an
      aggregating caller still sees "consent pending" and ignores the body.

    Returns None for every other method; the caller answers those with its
    consent/PAT instruction.
    """
    method = incoming_method or ""
    if method == "initialize":
        payload = incoming_payload if isinstance(incoming_payload, dict) else {"params": {}}
        return _local_initialize_response(
            req_id, payload, connect_url=connect_url, provider=provider
        )
    if method.startswith("notifications/"):
        return Response(status_code=202)
    if method == "ping":
        return JSONResponse(
            status_code=200,
            content={
                "jsonrpc": "2.0",
                "id": req_id,
                "result": shape_result({}, method, incoming_payload),
            },
        )
    if method in _PRE_CONSENT_UNSUPPORTED_METHODS:
        return JSONResponse(
            status_code=200,
            content={
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": JSONRPC_METHOD_NOT_FOUND, "message": "Method not found"},
            },
        )
    result_key = _PRE_CONSENT_LIST_RESULT_KEYS.get(method)
    if result_key is None:
        return None
    items: list[dict] = []
    if method == "tools/list" and listed_tools:
        items = listed_tools
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "result": shape_result({result_key: items}, method, incoming_payload),
        },
        headers={EGRESS_CONSENT_REQUIRED_HEADER: mode},
    )


def _pat_missing_response(
    server_name: str,
    incoming_method: str | None,
    req_id: object,
    incoming_payload: object = None,
    listed_tools: list[dict] | None = None,
):
    """Terminal tool result for a ``pat`` server with no usable PAT.

    Unlike the ``oauth_user`` consent path there is no interactive flow the
    gateway can initiate for a PAT (the user must generate one at the provider),
    so a miss (never submitted, expired, or submitted before the server's
    endpoint changed) is TERMINAL. We return a SUCCESSFUL JSON-RPC result with
    ``isError=true`` (works on every MCP client, no -32042 URL elicitation)
    whose text tells the human where to submit a PAT. Methods that never need
    the upstream are answered by ``_pre_consent_local_response``.
    """
    local = _pre_consent_local_response(
        incoming_method,
        req_id,
        incoming_payload,
        "pat",
        listed_tools=listed_tools,
    )
    if local is not None:
        return local

    logger.info(
        "mcp_proxy: pat server=%s method=%s has no usable PAT; returning terminal "
        "isError=true tool result (submit via Connected Accounts)",
        server_name,
        incoming_method,
    )
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "result": shape_result(
                {
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "No usable PAT for this server: none was submitted, it "
                                "expired, or it was submitted before the server's endpoint "
                                "changed. Submit one via the Registry Connected Accounts "
                                "page, then retry."
                            ),
                        }
                    ],
                    "isError": True,
                },
                incoming_method,
                incoming_payload,
            ),
        },
    )


# Protocol version the gateway advertises when it answers `initialize` locally
# (the fallback used if the client did not state one). The handshake is a
# capability negotiation between the client and THIS server (the gateway); per
# the MCP lifecycle spec it does not require contacting the upstream, so the
# gateway answers it itself for an egress server whose token is not yet vaulted.
_DEFAULT_PROTOCOL_VERSION: str = "2025-11-25"


def _local_initialize_response(
    req_id: object,
    incoming_payload: object,
    connect_url: str = "",
    provider: str = "the provider",
):
    """Answer an MCP ``initialize`` locally, without proxying to the upstream.

    For an egress-configured server whose per-user token is NOT yet vaulted, the
    upstream (e.g. GitHub) is itself an OAuth resource server that 401s every
    call -- including ``initialize``. But ``initialize`` is capability
    negotiation between the client and the gateway; the MCP lifecycle spec does
    not require it to reach the upstream. Answering it here lets the (legacy,
    handshake-based) client complete the handshake so it can proceed to the
    token-requiring methods, where the egress consent elicitation is surfaced.

    The protocol version echoes the client's requested version when present so
    the client does not see a version it did not ask for.

    When a ``connect_url`` is supplied, the synthetic result also carries an
    ``instructions`` string naming the provider and the connect URL. Per the MCP
    lifecycle spec ``instructions`` is optional guidance the client MAY surface
    to the user/model, so this gives a best-effort, connect-time hint of the
    consent step (clients that ignore it still get consent on the first
    tools/call). This is the gateway's own handshake response -- the upstream
    cannot be reached pre-consent (it 401s) -- so adding the field rewrites
    nothing of the provider's.
    """
    requested_version = _DEFAULT_PROTOCOL_VERSION
    if isinstance(incoming_payload, dict):
        params = incoming_payload.get("params")
        if isinstance(params, dict) and params.get("protocolVersion"):
            requested_version = params["protocolVersion"]
    result = {
        "protocolVersion": requested_version,
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "mcp-gateway-registry", "version": "1.0.0"},
    }
    if connect_url:
        # Same next steps as the connect tool's description: the client holds
        # the pre-consent tool list until the server is reconnected.
        result["instructions"] = (
            f"This server requires connecting your {provider} account before its "
            f"tools can be used. Open this URL in a browser and approve access, "
            f"then reconnect this server in your MCP client to load its "
            f"{provider} tools:\n{connect_url}"
        )
    return JSONResponse(
        status_code=200,
        content={"jsonrpc": "2.0", "id": req_id, "result": result},
        headers={"X-MCP-Backend-Initialized": "0"},
    )


def _baseline_consent_text(
    message: str,
    provider: str,
    url: str,
    is_connect_tool: bool,
) -> str:
    """Text of the isError consent result that carries the connect URL.

    An ordinary tool asks the user to run it again after connecting. The
    synthetic connect tool must not: running it again only reports "already
    connected". Its next step is reconnecting the server so the client reloads
    the tool list, which then holds the provider's real tools.
    """
    if is_connect_tool:
        return (
            f"Open this URL in your browser and approve access:\n{url}\n\n"
            f"Then reconnect this server in your MCP client to load its "
            f"{provider} tools."
        )
    return (
        f"{message}\n\nTo connect, open this URL in your browser, approve "
        f"access, then run this tool again:\n{url}"
    )


def _egress_consent_response(
    server_name: str,
    incoming_method: str | None,
    req_id: object,
    vend: dict,
    is_connect_tool: bool = False,
    incoming_payload: object = None,
    consent_answer: str | None = None,
):
    """Build the consent-required response for an egress server with no token.

    Implements the ``2025-11-25`` URL-mode elicitation OAuth pattern: on a
    ``tools/call`` (etc.) that needs a third-party token the user has not yet
    granted, the server returns a ``URLElicitationRequiredError`` (JSON-RPC error
    code ``-32042``) whose ``data.elicitations[]`` carries a ``mode: "url"``
    elicitation with a unique ``elicitationId`` and the gateway connect URL. The
    client gets user consent, opens the URL (third-party OAuth happens out of
    band, token vaulted by the gateway), then retries the original ``tools/call``.

    Spec: https://modelcontextprotocol.io/specification/2025-11-25/client/elicitation
    (URL Elicitation Required Error). ``-32042`` is the documented signal and is a
    JSON-RPC *error*, so a client that does not understand it still does not
    mistake it for success.

    NOTE: the ``2026-07-28``/draft MRTR ``InputRequiredResult`` (a *result* with
    ``resultType: "input_required"``) is a DIFFERENT, later mechanism that
    replaced server-initiated requests; current clients negotiate ``2025-11-25``
    and do not understand it, so we emit ``-32042`` here.

    ``is_connect_tool`` is True for a call to the synthetic connect tool, whose
    baseline text asks the user to reconnect the server rather than retry.

    With elicitation enabled, a 2026-07-28 request whose client declared URL
    elicitation gets the 2026-07-28 form instead of ``-32042``: an
    ``input_required`` result the client answers by retrying the request. A
    2026-07-28 request whose client did not declare URL elicitation gets the
    baseline result: that version has no ``-32042``, and a server must not use
    an elicitation mode the client did not declare. ``consent_answer`` is the
    user's answer from such a retry; "decline" or "cancel" ends the round trip
    with the baseline result.

    A 2025-11-25 client declares its capabilities only on ``initialize``, which
    the gateway answers itself before consent and does not remember, so it
    cannot tell whether the client handles ``-32042``. The error's ``message``
    therefore carries the connect URL too, for clients that show only the
    message.
    """
    connect_url = vend.get("connect_url") or ""
    provider = vend.get("provider") or "the provider"
    message = f"Connect your {provider} account to use this server."
    # A short, unique correlation handle for this elicitation. It is only an
    # identifier the connect route can echo back via
    # notifications/elicitation/complete -- it carries NO state and needs no
    # integrity (the real principal/TTL binding lives in the session-verified
    # connect route + the vend's request_state). Must stay short: it is appended
    # to the connect URL, and using the ~700-char AEAD request_state blob here
    # blew the elicitation URL past client length limits (kiro rejected it).
    elicitation_id = secrets.token_urlsafe(12)

    # Thread the elicitationId into the connect URL so the connect route can
    # correlate completion (and per spec, the connect URL is what enforces the
    # same-user anti-phishing check, not the third-party endpoint).
    sep = "&" if "?" in connect_url else "?"
    url_with_id = (
        f"{connect_url}{sep}{urllib.parse.urlencode({'elicitationId': elicitation_id})}"
        if connect_url
        else ""
    )

    # Baseline (LLD-mandated, default): on a tools/call (etc.) return a SUCCESSFUL
    # JSON-RPC result with isError=true whose text carries the connect URL. This
    # works on EVERY MCP client (no -32042 support needed); the human sees the URL
    # in the tool output, connects, and re-runs. Elicitation below is the opt-in
    # enhancement for clients that understand url-mode.
    # A 2026-07-28 client that declared URL elicitation can take the prompt as
    # an input_required result. If the user declined it, stop asking.
    modern_prompt = (
        settings.egress_consent_use_elicitation
        and incoming_method in _ELICITATION_PERMITTED_METHODS
        and bool(connect_url)
        and _client_accepts_url_input_request(incoming_payload)
    )
    declined = modern_prompt and consent_answer in _CONSENT_DECLINE_ACTIONS
    # A 2026-07-28 request names its client's capabilities. Without URL
    # elicitation it gets the baseline, not -32042, which that version dropped.
    modern_without_url = is_modern_request(
        incoming_payload
    ) and not _client_accepts_url_input_request(incoming_payload)
    if (
        (not settings.egress_consent_use_elicitation or declined or modern_without_url)
        and incoming_method in _ELICITATION_PERMITTED_METHODS
        and connect_url
    ):
        logger.info(
            "mcp_proxy: egress consent required for server=%s method=%s; "
            "returning isError=true tool result with connect URL (baseline)",
            server_name,
            incoming_method,
        )
        return JSONResponse(
            status_code=200,
            content={
                "jsonrpc": "2.0",
                "id": req_id,
                "result": shape_result(
                    {
                        "content": [
                            {
                                "type": "text",
                                "text": _baseline_consent_text(
                                    message,
                                    provider,
                                    url_with_id,
                                    is_connect_tool,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                    incoming_method,
                    incoming_payload,
                ),
            },
        )

    if modern_prompt:
        logger.info(
            "mcp_proxy: egress consent required for server=%s method=%s; "
            "returning input_required with a URL elicitation (MCP 2026-07-28)",
            server_name,
            incoming_method,
        )
        return _input_required_consent_response(req_id, message, url_with_id)

    if incoming_method in _ELICITATION_PERMITTED_METHODS and connect_url:
        logger.info(
            "mcp_proxy: egress consent required for server=%s method=%s; "
            "returning URLElicitationRequiredError (-32042, url-mode)",
            server_name,
            incoming_method,
        )
        return JSONResponse(
            status_code=200,
            content={
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32042,
                    # The URL is in the message as well as in data, for
                    # clients that do not handle -32042 and show only this.
                    "message": f"{message} Open this URL in your browser to connect: {url_with_id}",
                    "data": {
                        "elicitations": [
                            {
                                "mode": "url",
                                "elicitationId": elicitation_id,
                                "url": url_with_id,
                                "message": message,
                            }
                        ]
                    },
                },
            },
        )

    # Method is not one the URLElicitationRequiredError pattern applies to, or we
    # have no connect URL: return a generic JSON-RPC error that still carries the
    # connect URL so a human can self-serve. (In practice the dispatch routes
    # tools/list and notifications elsewhere, so this is a defensive fallback.)
    logger.info(
        "mcp_proxy: egress consent required for server=%s method=%s; "
        "returning generic JSON-RPC error (no url-elicitation for this method)",
        server_name,
        incoming_method,
    )
    return JSONResponse(
        status_code=200,
        content={
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32001,
                "message": (f"{message} Visit: {connect_url}" if connect_url else message),
                "data": {
                    "connect_url": connect_url,
                    "reason": "egress_consent_required",
                },
            },
        },
    )


def _select_forwarded_response_headers(
    upstream_headers: Mapping[str, str],
) -> dict[str, str]:
    """Select upstream MCP response headers safe to forward back to the
    client, applying the ``_FORWARDED_RESPONSE_HEADERS`` allowlist with
    case-insensitive matching.

    Anything outside the allowlist is silently dropped. This is the
    enforcement point for the trust boundary between the auth-server and
    arbitrary upstream MCP servers -- an upstream cannot dictate
    ``Set-Cookie``, ``Location``, ``Strict-Transport-Security`` etc. on
    responses the gateway issues.

    The original header casing from the upstream is preserved on the
    returned dict so the bytes on the wire match what the MCP server sent
    (e.g. ``Mcp-Session-Id`` rather than ``mcp-session-id``). HTTP header
    lookups remain case-insensitive on Starlette's ``Response.headers``.
    """
    selected: dict[str, str] = {}
    for key, value in upstream_headers.items():
        if key.lower() in _FORWARDED_RESPONSE_HEADERS:
            selected[key] = value
    return selected


async def _authorize_forwarded_mcp_body(
    registered_server: str,
    request_body: bytes,
    user_scopes: list[str],
    direct_route: bool = False,
) -> None:
    """Re-authorize the caller's scopes against the EXACT body being forwarded.

    The nginx /validate hop authorizes on a separately-captured copy of the
    request body (the ``X-Body`` header built by ``capture_body.lua``). That
    copy can diverge from the body this handler actually forwards upstream --
    e.g. when the body spills to an on-disk temp file, nginx captures no
    ``X-Body`` and /validate falls back to treating the request as the
    unprivileged ``initialize`` method while a privileged ``tools/call`` body
    is forwarded. To close that gap, we authorize the forwarded bytes here,
    independently of whatever /validate saw.

    Fail-closed rules:
      * A non-empty body that cannot be parsed as a JSON-RPC object is
        rejected -- we cannot determine the scope-relevant method, so we must
        not forward it.
      * A body with no ``method`` (or an empty body) is treated as the
        ``initialize`` method, mirroring the /validate default so an
        unauthenticated-for-this-server caller is still denied.
      * ``tools/call`` requires the specific tool named in ``params.name`` to
        be allowed; a missing/blank tool name is rejected.
      * A body with a repeated key, or with an envelope or ``params`` key that
        a case-insensitive decoder would read as a different member, is
        rejected (``parse_jsonrpc_body``): the backend could run a call other
        than the one authorized here.

    Args:
        registered_server: The path verified in the signed proxy token;
            transport suffixes in the proxy route are not resource identities.
        request_body: The exact bytes being forwarded to the upstream.
        user_scopes: The scopes from the verified X-Internal-Token claims.
        direct_route: True when the signed hop token says the route is not
            virtual. Only then is the synthetic connect tool checked as
            ``tools/list`` (see ``_scope_check_target``).

    Raises:
        HTTPException: 403 when the forwarded body is not authorized by the
            caller's scopes, or when the body is present but cannot be parsed
            to determine the scope-relevant method/tool.
    """
    # The token verifier has already matched the registered path to this route.

    method: str | None = None
    actual_tool_name: str | None = None

    if request_body:
        try:
            payload = parse_jsonrpc_body(request_body)
        except (UnicodeDecodeError, json.JSONDecodeError, AmbiguousJsonRpcBodyError) as exc:
            logger.warning(
                "mcp_proxy: rejecting forwarded body for server=%s that is not "
                "unambiguous JSON-RPC (cannot authorize): %s",
                registered_server,
                exc,
            )
            raise HTTPException(
                status_code=403,
                detail="Request body could not be authorized",
                headers={"Connection": "close"},
            ) from exc

        if isinstance(payload, dict):
            method = payload.get("method")
            if method == "tools/call":
                params = payload.get("params")
                if isinstance(params, dict):
                    actual_tool_name = params.get("name")
        else:
            # A well-formed JSON value that is not a JSON-RPC object (e.g. a
            # bare array/string/number) has no method we can authorize.
            logger.warning(
                "mcp_proxy: rejecting forwarded body for server=%s that is not "
                "a JSON-RPC object (type=%s)",
                registered_server,
                type(payload).__name__,
            )
            raise HTTPException(
                status_code=403,
                detail="Request body could not be authorized",
                headers={"Connection": "close"},
            )

    # Mirror /validate: absent method defaults to the unprivileged
    # "initialize" so a caller with no scope on this server is still denied.
    effective_method = method or "initialize"

    if not user_scopes:
        logger.warning(
            "mcp_proxy: access denied to %s.%s (tool=%s) -- no scopes in token",
            registered_server,
            effective_method,
            actual_tool_name,
        )
        raise HTTPException(
            status_code=403,
            detail="Access denied: no scopes configured",
            headers={"Connection": "close"},
        )

    scope_method, scope_tool_name = _scope_check_target(
        registered_server,
        effective_method,
        actual_tool_name,
        direct_route=direct_route,
    )
    if not await validate_server_tool_access(
        registered_server, scope_method, scope_tool_name, user_scopes
    ):
        logger.warning(
            "mcp_proxy: access denied to %s.%s (tool=%s) on forwarded body",
            registered_server,
            effective_method,
            actual_tool_name,
        )
        raise HTTPException(
            status_code=403,
            detail=f"Access denied to {registered_server}.{effective_method}",
            headers={"Connection": "close"},
        )

    logger.debug(
        "mcp_proxy: forwarded-body authorization passed for %s.%s (tool=%s)",
        registered_server,
        effective_method,
        actual_tool_name,
    )


def _egress_upstream_profile(
    registered_server: str,
    signed_upstream_url: str,
    default_profile,
):
    """SSRF profile for the credential-injected upstream hop.

    An OpenAPI MCP server's upstream is the openapi-mcp container, whose hostname
    the guard reserves; the exact-identity profile admits only that server's own
    /s/<slug>/mcp path there (issue #2022). Every other upstream keeps the
    egress-upstream profile.
    """
    from registry.utils.url_guard import (
        BUILTIN_OPENAPI_MCP_PROFILE,
        is_builtin_openapi_mcp_target,
    )

    if is_builtin_openapi_mcp_target(
        "mcp_server", "/" + registered_server.strip("/"), signed_upstream_url
    ):
        return BUILTIN_OPENAPI_MCP_PROFILE
    return default_profile


@app.post("/mcp-proxy/{server_name:path}", dependencies=[Depends(verify_mcp_proxy_token)])
async def mcp_proxy(
    server_name: str,
    request: Request,
):
    """Forward an MCP JSON-RPC POST to the upstream (see ``_mcp_proxy_hop``).

    This wrapper adds the MCP attributes and the authorization and forwarding
    outcomes to the request's span (see ``auth_server.observability.mcp_tracing``)
    and never changes the response or the exception.
    """
    mcp_trace = McpSpanContext()
    try:
        response = await _mcp_proxy_hop(server_name, request, mcp_trace)
    except HTTPException as exc:
        if mcp_trace.authorization is None:
            mcp_trace.authorization = authorization_outcome_for_status(exc.status_code)
        if mcp_trace.forward is None:
            # Once the upstream call has started it may have run, so a failure after
            # that point (an oversized reply, a bad stream) is never "not forwarded".
            mcp_trace.forward = (
                ForwardOutcome.TRANSPORT_ERROR
                if mcp_trace.forwarded
                else ForwardOutcome.NOT_FORWARDED
            )
        mcp_trace.finish(exc.status_code)
        _record_mcp_upstream_duration(mcp_trace)
        raise
    except BaseException as exc:
        # Includes a cancelled request (client disconnect): the span still gets finished.
        mcp_trace.finish(500 if isinstance(exc, Exception) else None)
        if isinstance(exc, Exception):
            # A cancelled request has no upstream outcome to count.
            _record_mcp_upstream_duration(mcp_trace)
        raise
    if not mcp_trace.forwarded:
        mcp_trace.forward = ForwardOutcome.LOCAL
    elif mcp_trace.recording:
        # Only a recording span uses the outcome, so skip the body copy and the
        # parse (and the worker thread for a large reply) when tracing is off.
        reply = bytes(getattr(response, "body", b"") or b"")
        is_sse = _is_sse_content_type(response.media_type or "")
        if len(reply) >= THREAD_CLASSIFY_BYTES:
            # Parsing a large reply is CPU work; keep it off the event loop.
            await asyncio.to_thread(mcp_trace.classify, response.status_code, reply, is_sse)
        else:
            mcp_trace.classify(response.status_code, reply, is_sse)
    mcp_trace.finish(response.status_code)
    _record_mcp_upstream_duration(mcp_trace)
    return response


async def _mcp_proxy_hop(
    server_name: str,
    request: Request,
    mcp_trace: McpSpanContext,
):
    """Forward an MCP JSON-RPC POST to the upstream and optionally filter
    the tools/list result by the caller's tool allowlist.

    nginx routes here after the /validate auth_request succeeds. The
    verify_mcp_proxy_token dependency has already verified the /validate-minted
    X-Internal-Token and stashed its claims on request.state.mcp_proxy_claims;
    identity/scopes/upstream are read from those verified claims, NOT from the
    inbound X-User/X-Scopes/X-Upstream-Url headers.

    For methods other than "tools/list" or when filtering is disabled,
    the upstream response is returned verbatim. For "tools/list", the
    result.tools array is filtered using filter_tools_list_response.

    The upstream response is buffered, and the whole exchange is bounded by
    MCP_PROXY_TIMEOUT (504 on expiry). Streaming-only methods listed in
    _MCP_PROXY_UNSUPPORTED_METHODS are answered locally with JSON-RPC -32601.
    """
    # verify_mcp_proxy_token (route dependency) has already verified the token
    # and stashed the claims; it raises 401 before reaching here on any failure,
    # so claims is always present. Identity/scopes/destination come from the
    # verified token -- the inbound X-User/X-Scopes/X-Upstream-Url are ignored.
    claims = request.state.mcp_proxy_claims
    upstream_url = claims["upstream_url"]
    user_scopes: list[str] = list(claims.get("scopes") or [])

    # Only direct proxy routes may append a transport suffix. For virtual
    # routes the entire capture is the registered path, even if it ends /mcp.
    # The client's trailing slash is kept: SSE servers mount ``/messages/`` and
    # redirect (or 404) the slashless form.
    registered_server = claims["server"]
    route_path = server_name.strip("/")
    if route_path != registered_server:
        segment = route_path.rsplit("/", 1)[-1]
        trailing_slash = "/" if server_name.endswith("/") else ""
        base = upstream_url.rstrip("/")
        if not base.endswith("/" + segment):
            upstream_url = base + "/" + segment + trailing_slash
        elif trailing_slash and not upstream_url.endswith("/"):
            upstream_url += "/"

    # Read the incoming body once; we forward it to the upstream.
    try:
        request_body = await request.body()
    except Exception as exc:
        logger.error(f"mcp_proxy: failed to read request body: {exc}")
        raise HTTPException(status_code=400, detail="Invalid request body") from exc

    # Determine the JSON-RPC method (best-effort; non-JSON bodies pass
    # through as-is).
    incoming_method: str | None = None
    incoming_payload: object = None
    try:
        if request_body:
            incoming_payload = parse_jsonrpc_body(request_body)
            if isinstance(incoming_payload, dict):
                incoming_method = incoming_payload.get("method")
    except (UnicodeDecodeError, json.JSONDecodeError, AmbiguousJsonRpcBodyError):
        # The forwarded-body check below refuses an ambiguous body; leave the
        # payload unset so the consent-retry rewrite never re-serializes it.
        incoming_payload = None
        incoming_method = None
    except Exception as exc:
        logger.debug(f"mcp_proxy: could not parse incoming body as JSON-RPC: {exc}")
        incoming_method = None

    # A retry of the gateway's own 2026-07-28 consent prompt carries the
    # gateway's requestState and the user's answer. Remove both before the body
    # is authorized and forwarded, so the bytes checked are the bytes sent.
    retried_consent, consent_answer = _strip_gateway_consent_retry(incoming_payload)
    if retried_consent:
        request_body = json.dumps(incoming_payload, separators=(",", ":")).encode("utf-8")
        logger.info(
            "mcp_proxy: server=%s method=%s retries the gateway consent prompt (answer=%s)",
            server_name,
            incoming_method,
            consent_answer,
        )

    filter_enabled = _read_mcp_filter_enabled()
    max_body_bytes = _read_mcp_proxy_max_body_bytes()
    proxy_timeout = _read_mcp_proxy_timeout()

    # Ingress-auth policy (issue #1266): client auth headers authenticate the
    # caller to the gateway and are stripped on egress. The ONLY exception is
    # the built-in internal registry-tools server, which receives the relayed
    # Authorization (it is a same-trust-domain component). The decision keys on
    # the verified, path-validated `server` claim, never a forgeable header.
    # ``registered_server`` stays the case-preserving claim: it is the identity
    # /validate authorized, and scope matching is case-sensitive. Only the relay
    # allowlist lookup is case-folded.
    # The destination check uses the signed claim, not ``upstream_url``, which
    # may already carry a route suffix appended above.
    relay_ingress_auth = _relays_ingress_auth(registered_server, claims["upstream_url"])
    forward_headers = _forward_headers(
        dict(request.headers),
        relay_authorization=relay_ingress_auth,
    )

    # Re-authorize the caller's scopes against the EXACT body we are about to act
    # on, BEFORE any outbound work (egress vend or upstream forward). /validate
    # authorizes on a separately-captured copy (X-Body) that can diverge from this
    # body (e.g. a large body that spilled to disk, which /validate then treats as
    # an unprivileged "initialize"), so we authorize the forwarded bytes here and
    # fail closed on any body we cannot parse (TM-15). Running this FIRST is a
    # security ordering guarantee: an unscoped caller is denied 403 regardless of
    # egress-vend / OpenBao availability -- otherwise a transient vend failure
    # (503) could mask a genuine authorization denial, turning a "denied" into a
    # "retry later" in responses, logs, and metrics. Authorized-but-not-connected
    # callers still pass here and reach the egress consent/local-answer paths
    # below (they already had these methods in scope on the connected path).
    # A token without the claim (minted before it existed) is not treated as
    # direct: the synthetic connect tool exemption fails closed.
    direct_route = claims.get("virtual_backend") is False
    mcp_trace.describe(
        incoming_payload,
        server=registered_server,
        route=_mcp_route_label(claims.get("virtual_backend")),
        request_id=_audit_request_id_from_token(claims),
        protocol_version=request.headers.get("MCP-Protocol-Version"),
    )
    mcp_trace.rename_span(request.method, "/mcp-proxy", registered_server)
    mcp_trace.link_to(parse_trace_claim(claims.get("trace")))
    await _authorize_forwarded_mcp_body(
        registered_server,
        request_body,
        user_scopes,
        direct_route=direct_route,
    )
    mcp_trace.authorization = AuthorizationOutcome.ALLOWED

    # A streaming-only method cannot go through the buffered path below. Answer
    # it here, after authorization and before the egress vend and the upstream
    # call, so it never takes an upstream connection (#1890).
    if incoming_method in _MCP_PROXY_UNSUPPORTED_METHODS:
        req_id = incoming_payload.get("id") if isinstance(incoming_payload, dict) else None
        logger.info(
            "mcp_proxy: server=%s method=%s cannot be relayed by the buffering proxy; "
            "answering -32601 locally",
            server_name,
            incoming_method,
        )
        return _unsupported_method_response(req_id, incoming_method)

    # True once we inject a vaulted egress token below. An egress upstream is
    # itself an OAuth resource server: if it rejects our injected token it 401s
    # with its OWN WWW-Authenticate (resource_metadata pointing at the upstream's
    # PRM, e.g. https://mcp.slack.com/.well-known/oauth-protected-resource). That
    # header is on the forward allowlist, so without intervention the gateway
    # would relay the upstream's resource identifier to the MCP client, which
    # rejects it as not matching the gateway resource it connected to (the
    # cross-resource "Protected resource ... does not match expected ..." error).
    # We drop the foreign header on this path (see the 401 handling below).
    egress_token_injected = False

    # Whether this request calls the server's synthetic connect tool (issue
    # #1860). The consent path words its reply for it, and the check before
    # forwarding answers it locally.
    incoming_params = incoming_payload.get("params") if isinstance(incoming_payload, dict) else None
    incoming_tool_name = incoming_params.get("name") if isinstance(incoming_params, dict) else None
    is_connect_tool_call = _is_connect_tool_call(
        registered_server,
        incoming_method,
        incoming_tool_name,
    )

    # Per-user egress credential vault. When the feature is on, ask the
    # registry to vend this user's third-party token for the resolved server. The
    # registry re-verifies the signed proxy token, enforces per-user/upstream
    # authz, and returns consent_required for non-oauth_user servers.
    # On a real vend we strip the user's own gateway credentials/identity
    # before injecting the vaulted token. On a consent-required miss for an
    # egress-configured server we DO NOT forward unauthenticated -- we ask the
    # user to connect via MCP URL-mode elicitation (see _egress_consent_response).
    if settings.egress_auth_enabled:
        internal_proxy_token = request.headers.get("X-Internal-Token", "")
        if internal_proxy_token:
            try:
                vend = await _vend_egress_token(
                    internal_proxy_token,
                    registered_server,
                    include_pre_consent_tools=direct_route and incoming_method == "tools/list",
                )
            except EgressVendUnavailable as exc:
                # Transient vend failure: fail closed with a retryable signal
                # rather than forwarding tokenless (-> silent upstream 401) or
                # nudging a needless reconnect. Mirrors the write-path 503.
                req_id = incoming_payload.get("id") if isinstance(incoming_payload, dict) else None
                logger.warning(
                    "mcp_proxy: egress vend temporarily unavailable for server=%s (%s); "
                    "returning retryable 503",
                    server_name,
                    exc,
                )
                return _egress_unavailable_response(req_id)
            if vend and vend.get("mode") == "obo_exchange":
                # OBO exchange: re-audience the user's ingress JWT to the internal
                # MCP server's app via the gateway's OWN IdP credentials. The
                # registry returned only the DIRECTIVE (target_audience+scopes),
                # never a token; the exchange runs HERE because this hop holds the
                # raw ingress JWT and the gateway's IdP client creds. This branch
                # is FIRST: the directive has no access_token, so it must not fall
                # through to the vault-hit / consent checks below.
                req_id = incoming_payload.get("id") if isinstance(incoming_payload, dict) else None
                subject_token = _ingress_subject_token(request)
                if not subject_token:
                    # No raw JWT (session-cookie / M2M caller): OBO is impossible.
                    # Terminal error, never a consent affordance.
                    logger.warning(
                        "mcp_proxy: obo_exchange server=%s but no bearer ingress JWT; "
                        "rejecting (session-cookie/M2M caller cannot do OBO)",
                        server_name,
                    )
                    return _obo_error_response(
                        req_id, "OBO exchange requires a bearer JWT on the ingress request"
                    )
                # Bind the OBO assertion to the authorized principal. /validate
                # authorized this request and minted the internal token over the
                # ingress token's `sub`; the internal token is verified (claims,
                # above) but does NOT carry the ingress token itself. Rather than
                # rely solely on nginx forwarding the same header to both the
                # auth_request subrequest and this hop, re-check that the raw
                # subject token we are about to exchange belongs to the same
                # principal the internal token authorized. This compares claims
                # only: on a cookie-authenticated request /validate never verified
                # this header's signature (see the audit note below). The IdP
                # verifies it during the exchange.
                if not _obo_subject_matches_principal(subject_token, claims):
                    logger.warning(
                        "mcp_proxy: obo_exchange server=%s subject-token principal does not "
                        "match the /validate-authorized principal; refusing to exchange",
                        server_name,
                    )
                    return _obo_error_response(
                        req_id, "OBO subject token does not match the authorized principal"
                    )
                # Audit context for the OBO mint. This is a per-user delegated
                # token mint (the exchanged token bakes in the caller's `sub`),
                # so it is attributable in the same audit stream as the 3LO vault
                # vend: actor principal, target server, scopes, outcome. The
                # username is the /validate-authorized principal (the internal
                # token's `sub`); _emit_token_mint_audit hashes it before storing.
                obo_principal = str((claims or {}).get("sub") or "")
                obo_auth_method = str((claims or {}).get("auth_method") or "") or "unknown"
                obo_target_audience = vend.get("obo_target_audience") or ""
                obo_scopes = vend.get("obo_scopes") or []
                # Human-readable identity + durable claims for the audit record,
                # taken from the VERIFIED internal token's `audit_identity` claim
                # (stamped by /validate from the claims it actually validated).
                #
                # This must NOT be read from `subject_token`: nginx forwards the
                # client's raw Authorization/X-Authorization to this hop, but
                # /validate authenticates a session cookie FIRST and only falls
                # through to a bearer when there is no valid cookie -- so a
                # cookie-authenticated request's bearer header is never
                # signature-verified, and `_obo_subject_matches_principal` binds
                # only `sub`. Deriving identity from that header let a caller
                # choose the identity written to the audit trail (their own `sub`
                # plus any `upn`/`email` they liked). The signed claim removes
                # the choice.
                #
                # Absent claim (rolling deploy) -> the verified `sub` principal,
                # never the ingress header: opaque but true.
                obo_display, obo_identity_claims = _audit_identity_from_token(claims)
                if not obo_display:
                    # No signed claim: mid-rolling-deploy an in-flight token can
                    # predate it. Logged at DEBUG because the fallback is silent
                    # otherwise, and a replica that NEVER stamps the claim (a
                    # marker-secret mismatch suppressing the mint, a stale task
                    # definition) is then indistinguishable from normal operation.
                    logger.debug(
                        "mcp_proxy: no audit_identity claim on the hop token for server=%s; "
                        "attributing the OBO mint to the verified sub principal",
                        server_name,
                    )
                    # The record still lands, attributed to the opaque verified
                    # `sub` -- count it so the degradation is rate-alertable and
                    # not merely visible to whoever is reading DEBUG logs.
                    audit_integrity_degraded_total.add(1, {"reason": "identity_hop_claim_missing"})
                # `_audit_identity_display` resolves to the literal "anonymous"
                # when no claim identified the caller. That string says strictly
                # less than the verified principal, so it must not win over it --
                # plain `or` chaining would keep it, because it is truthy.
                if obo_display in ("", AUDIT_IDENTITY_ANONYMOUS):
                    obo_display = obo_principal or AUDIT_IDENTITY_ANONYMOUS
                # The /validate request_id signed as `rid`. This mint record needs
                # its OWN unique request_id (the (request_id, log_type) index), so
                # the shared id is recorded as the correlation_id -- that is what
                # joins this token_mint record to the mcp_server_access record
                # /validate wrote for the same request. None on a legacy token:
                # the record is unjoined, exactly as before, never dropped.
                obo_correlation_id = _audit_request_id_from_token(claims)
                try:
                    if _obo_cache is not None and _obo_cache_subject_verified(
                        subject_token, claims
                    ):
                        obo_result = await _obo_cache.get_or_exchange(
                            idp_provider=get_auth_provider(),
                            subject_token=subject_token,
                            egress_user=str((claims or {}).get("egress_user") or ""),
                            target_audience=obo_target_audience,
                            scopes=obo_scopes,
                        )
                        obo_token, obo_from_cache = obo_result.access_token, obo_result.from_cache
                    else:
                        # Cache off, or the subject token is not the bearer /validate
                        # verified with the IdP: exchange statelessly so the IdP
                        # checks the assertion.
                        obo_token, _ = await obo_exchange(
                            get_auth_provider(),
                            subject_token=subject_token,
                            target_audience=obo_target_audience,
                            scopes=obo_scopes,
                        )
                        obo_from_cache = False
                except OboExchangeError as exc:
                    logger.warning(
                        "mcp_proxy: obo_exchange failed for server=%s: %s", server_name, exc
                    )
                    await _emit_token_mint_audit(
                        request_id=str(uuid.uuid4()),
                        correlation_id=obo_correlation_id,
                        username=obo_principal,
                        display_username=obo_display,
                        auth_method=obo_auth_method,
                        provider=settings.auth_provider,
                        internal_caller="mcp-proxy",
                        token_kind=TokenKind.USER.value,
                        resource_type="server",
                        resource_id=registered_server,
                        token_path="obo_exchange",  # nosec B106 - audit metadata label, not a credential
                        requested_scopes=list(obo_scopes),
                        expires_in_seconds=None,
                        outcome="failure",
                        failure_reason=_obo_failure_reason(exc),
                        identity_claims=obo_identity_claims,
                    )
                    return _obo_error_response(req_id, str(exc))
                await _emit_token_mint_audit(
                    request_id=str(uuid.uuid4()),
                    correlation_id=obo_correlation_id,
                    username=obo_principal,
                    display_username=obo_display,
                    auth_method=obo_auth_method,
                    provider=settings.auth_provider,
                    internal_caller="mcp-proxy",
                    token_kind=TokenKind.USER.value,
                    resource_type="server",
                    resource_id=registered_server,
                    # A cache hit minted nothing at the IdP; label it so the audit
                    # trail lines up with IdP-side sign-in logs.
                    token_path="obo_cache" if obo_from_cache else "obo_exchange",  # nosec B106 - audit metadata label, not a credential
                    requested_scopes=list(obo_scopes),
                    expires_in_seconds=None,
                    outcome="success",
                    identity_claims=obo_identity_claims,
                )
                # Reuse the egress strip+inject: drop the user's gateway creds /
                # internal identity headers before injecting the exchanged token.
                forward_headers = {
                    k: v
                    for k, v in forward_headers.items()
                    if k.lower() not in _EGRESS_STRIP_HEADERS
                }
                forward_headers["Authorization"] = f"Bearer {obo_token}"
                # We injected an egress token (the exchanged OBO token). Mark it so
                # that if the upstream still 401s, its foreign WWW-Authenticate /
                # resource_metadata is dropped rather than relayed to the client
                # (same cross-resource-PRM protection as the vaulted-token path).
                egress_token_injected = True
            elif vend and vend.get("access_token"):
                # Token is vaulted (consent done): strip the user's gateway
                # credentials/identity and inject the vaulted upstream token.
                # oauth_user/obo use "Authorization: Bearer"; a pat server may
                # override the header name + value prefix (e.g. GitLab
                # "PRIVATE-TOKEN: <t>" bare, or "X-API-Key: <t>"). Defaults
                # reproduce "Authorization: Bearer <t>".
                inject_header = vend.get("pat_header_name") or "Authorization"
                inject_prefix = (
                    vend["pat_value_prefix"]
                    if vend.get("pat_value_prefix") is not None
                    else "Bearer "
                )
                forward_headers = {
                    k: v
                    for k, v in forward_headers.items()
                    # Drop the standard ingress creds AND, for a custom pat header,
                    # any client-supplied copy of that exact header so only the
                    # gateway-injected value reaches the upstream.
                    if k.lower() not in _EGRESS_STRIP_HEADERS and k.lower() != inject_header.lower()
                }
                forward_headers[inject_header] = f"{inject_prefix}{vend['access_token']}"
                egress_token_injected = True
            elif vend and vend.get("mode") == "pat":
                # pat miss (no access_token): never submitted OR expired. There is
                # no interactive flow to offer (unlike oauth_user), so this is
                # terminal -- return the actionable "no PAT configured" message
                # rather than forwarding stripped credentials to a 401ing upstream.
                req_id = incoming_payload.get("id") if isinstance(incoming_payload, dict) else None
                # A pat server that opted in lists its stored tools on a direct
                # tools/list; calling one returns this same PAT message (#1986).
                stored_tools = await _stored_tools_before_consent(
                    registered_server,
                    user_scopes,
                    vend,
                    direct_route,
                )
                return _pat_missing_response(
                    server_name,
                    incoming_method,
                    req_id,
                    incoming_payload,
                    listed_tools=stored_tools,
                )
            elif vend and vend.get("connect_url"):
                # Egress is configured for this server but the user has no usable
                # token, and the upstream is itself an OAuth resource server that
                # 401s every call (including initialize). Break the handshake
                # deadlock by handling the non-upstream methods at the gateway:
                #
                #   - initialize, notifications/*, ping and discovery lists are
                #     answered locally by _pre_consent_local_response (the same
                #     helper the PAT branch uses): initialize negotiates with the
                #     client and carries a connect-instructions hint; lists are
                #     marked consent-required so an aggregating virtual server
                #     can publish the mapped tools.
                #   - tools/list on a direct route returns one synthetic connect
                #     tool (issue #1860). Chat clients only call tools they can
                #     see, so an empty list left them no way to reach consent.
                #     A server that opted in also lists its stored tools after
                #     it (issue #1986), for clients that only call tools an
                #     admin enabled ahead of time.
                #   - tools/call (and prompts/get, resources/read): need the
                #     third-party token, so we ask the user to connect via MCP
                #     URL-mode elicitation. A call to the connect tool lands here
                #     too. The gateway is the MCP server's OAuth client to the
                #     provider; the token never transits the MCP client, which
                #     performs no OAuth itself (it opens the connect URL and
                #     retries). Spec:
                #     https://modelcontextprotocol.io/specification/draft/client/elicitation
                req_id = incoming_payload.get("id") if isinstance(incoming_payload, dict) else None
                provider = vend.get("provider") or "the provider"
                listed_tools: list[dict] | None = None
                if direct_route:
                    # The connect tool goes first, then any stored tools the
                    # server opted in to list before consent (#1986).
                    listed_tools = [_connect_tool_definition(registered_server, provider)]
                    stored_tools = await _stored_tools_before_consent(
                        registered_server,
                        user_scopes,
                        vend,
                        direct_route,
                    )
                    if stored_tools:
                        listed_tools.extend(stored_tools)
                local = _pre_consent_local_response(
                    incoming_method,
                    req_id,
                    incoming_payload,
                    "oauth",
                    connect_url=vend.get("connect_url") or "",
                    provider=provider,
                    listed_tools=listed_tools,
                )
                if local is not None:
                    logger.info(
                        "mcp_proxy: egress server=%s has no token; answering %s locally "
                        "(user connects via the connect tool or the Connected Accounts page)",
                        server_name,
                        incoming_method,
                    )
                    return local
                return _egress_consent_response(
                    server_name=server_name,
                    incoming_method=incoming_method,
                    req_id=req_id,
                    vend=vend,
                    is_connect_tool=is_connect_tool_call,
                    incoming_payload=incoming_payload,
                    consent_answer=consent_answer,
                )

    # The synthetic connect tool belongs to the gateway: answer it here on every
    # path that would otherwise forward, so the narrower authorization it gets
    # (see _scope_check_target) can never carry a credential upstream.
    if is_connect_tool_call:
        req_id = incoming_payload.get("id") if isinstance(incoming_payload, dict) else None
        return _connect_tool_local_result(
            server_name, req_id, egress_token_injected, incoming_payload
        )

    logger.info(
        f"mcp_proxy: server={server_name} method={incoming_method} filter_enabled={filter_enabled} timeout={proxy_timeout}"
    )

    # Every upstream hop is pinned: the guarded transport resolves the host,
    # classifies every answer and connects only to the validated IP, so a
    # hostname that rebinds after registration (or after /validate minted the
    # hop token) cannot reach an address the registry would refuse. A check at
    # mint time would not do this: the connect resolves the name again.
    #
    # The ordinary hop uses the profile the registry's health check uses for the
    # same registration (proxy_profile_for_mcp_hop): PROXY_PROFILE, which
    # admits a private upstream only through the operator allowlist
    # (SSRF_ALLOWED_HOSTS / SSRF_ALLOWED_CIDRS / GATEWAY_PROXY_ALLOW_PRIVATE_TARGETS),
    # or the exact built-in registry-tools profile. A backend that passes the
    # health check therefore passes here, and nothing else does. The
    # egress-injected hop carries a third-party credential and keeps the
    # credential-bearing egress profile.
    from registry.exceptions import UrlValidationError
    from registry.utils.url_guard import (
        EGRESS_UPSTREAM_PROFILE,
        proxy_profile_for_mcp_hop,
        shared_guarded_async_client,
    )

    mcp_trace.upstream_started(upstream_url)
    if _read_propagate_trace_context():
        forward_headers = _with_gateway_traceparent(forward_headers, mcp_trace.traceparent())
    try:
        # Inside the try: a registration that claims the built-in identity with an
        # outbound URL that is not one of its exact URLs raises UrlValidationError,
        # which is refused below like any blocked target.
        # The egress hop admits the exact OpenAPI MCP built-in (issue #2022).
        if egress_token_injected:
            upstream_profile = _egress_upstream_profile(
                registered_server, claims["upstream_url"], EGRESS_UPSTREAM_PROFILE
            )
        else:
            upstream_profile = proxy_profile_for_mcp_hop(
                registered_server, claims["upstream_url"], upstream_url
            )
        # Pooled (keep-alive reuse). The pooled client is process-lived and must
        # NOT be closed per request. Timeout is passed per-request.
        proxy_client = shared_guarded_async_client(profile=upstream_profile)
        # The httpx timeout applies to each read, not to the whole exchange. An
        # upstream that keeps sending (SSE keep-alives) never trips it, so the
        # overall deadline is what releases the connection (#1890). nginx's
        # proxy_read_timeout is derived from the same value plus a buffer, so
        # this hop still times out first.
        async with (
            asyncio.timeout(proxy_timeout),
            proxy_client.stream(
                "POST",
                upstream_url,
                content=request_body,
                headers=forward_headers,
                params=dict(request.query_params),
                timeout=proxy_timeout,
            ) as upstream_response,
        ):
            mcp_trace.upstream_responded(upstream_response.status_code)
            # The content type decides whether a truncated stream is still
            # usable, so read it before the body. httpx exposes headers while
            # the body is still streaming.
            content_type = upstream_response.headers.get("content-type", "application/json")
            # Fail closed if an upstream ignores Accept-Encoding and replies with
            # a content-coding httpx cannot decode (e.g. br without brotli):
            # downstream Content-Encoding is stripped on this hop, so passing raw
            # compressed bytes through would corrupt responses or break tools/list
            # filtering (issue #2190).
            upstream_content_encoding = upstream_response.headers.get("content-encoding")
            unsupported_encodings = _unsupported_content_encodings(upstream_content_encoding)
            if unsupported_encodings:
                logger.error(
                    "mcp_proxy: upstream %s returned unsupported Content-Encoding %r "
                    "(unsupported=%s); failing closed",
                    redact_url(upstream_url),
                    upstream_content_encoding,
                    ",".join(unsupported_encodings),
                )
                raise HTTPException(
                    status_code=502,
                    detail="Upstream MCP server returned an unsupported content encoding",
                )
            # Buffer with the same cap whether or not we filter, so a
            # pathological upstream cannot DoS the proxy. An SSE stream gets
            # the partial-on-truncation read: closing the connection is one
            # way a server ends an event stream, and the events that did
            # complete are a valid answer.
            try:
                body_bytes = await _read_bounded(
                    upstream_response,
                    max_body_bytes,
                    partial_on_truncation=_is_sse_content_type(content_type),
                )
            except _UpstreamStreamTruncated as exc:
                complete_bytes = _complete_events_only(exc.partial)
                if not complete_bytes or not _has_jsonrpc_response(complete_bytes):
                    logger.error(
                        "mcp_proxy: upstream %s closed the SSE stream before a JSON-RPC "
                        "response arrived (%d bytes buffered, %d in complete events)",
                        redact_url(upstream_url),
                        len(exc.partial),
                        len(complete_bytes),
                    )
                    mcp_trace.forward = ForwardOutcome.TRANSPORT_ERROR
                    raise HTTPException(
                        status_code=502,
                        detail="Upstream MCP server error",
                    ) from exc
                logger.warning(
                    "mcp_proxy: upstream %s closed the SSE stream early; delivering the "
                    "%d bytes of complete events out of %d received",
                    redact_url(upstream_url),
                    len(complete_bytes),
                    len(exc.partial),
                )
                body_bytes = complete_bytes
            status_code = upstream_response.status_code
            # Snapshot upstream headers BEFORE leaving the stream context. httpx
            # releases response.headers when the async-with block exits; reading
            # them afterwards returns an empty mapping and Mcp-Session-Id is lost.
            upstream_headers = dict(upstream_response.headers)
    except HTTPException:
        raise
    except UrlValidationError as exc:
        # The destination is a blocked one (metadata/credential endpoint or an
        # otherwise-denied target), including after a rebind. Fail closed, and
        # never forward an injected credential.
        logger.error(
            "mcp_proxy: upstream %s blocked by the SSRF guard: %s",
            redact_url(upstream_url),
            exc,
        )
        mcp_trace.forward = ForwardOutcome.BLOCKED
        raise HTTPException(
            status_code=502,
            detail="Upstream MCP server blocked by egress policy",
        ) from exc
    except httpx.TimeoutException as exc:
        logger.error(f"mcp_proxy: upstream timeout for {redact_url(upstream_url)}: {exc}")
        mcp_trace.forward = ForwardOutcome.TIMEOUT
        raise HTTPException(
            status_code=504,
            detail="Upstream MCP server timed out",
        ) from exc
    except TimeoutError as exc:
        logger.error(
            f"mcp_proxy: upstream response for {redact_url(upstream_url)} not complete "
            f"after the {proxy_timeout}s overall deadline"
        )
        mcp_trace.forward = ForwardOutcome.TIMEOUT
        raise HTTPException(
            status_code=504,
            detail="Upstream MCP server timed out",
        ) from exc
    except httpx.HTTPError as exc:
        logger.error(f"mcp_proxy: upstream error for {redact_url(upstream_url)}: {exc}")
        mcp_trace.forward = ForwardOutcome.TRANSPORT_ERROR
        raise HTTPException(
            status_code=502,
            detail="Upstream MCP server error",
        ) from exc
    finally:
        mcp_trace.upstream_finished()

    is_sse_response = _is_sse_content_type(content_type)
    should_filter = _should_filter_tools_list(
        filter_enabled=filter_enabled,
        incoming_method=incoming_method,
        status_code=status_code,
        content_type=content_type,
    )

    # Apply the response-header allowlist. Anything outside
    # _FORWARDED_RESPONSE_HEADERS (Set-Cookie, Location, HSTS, CSP,
    # framing headers, etc.) is dropped here so an upstream MCP server
    # cannot dictate response-header policy on the gateway. The
    # allowlist itself is the auditable enforcement point -- adding to
    # it requires a security review (see comment on the constant).
    response_headers = _select_forwarded_response_headers(upstream_headers)

    # Egress trust boundary: when we injected a vaulted egress token and the
    # upstream still 401s, the token is bad/insufficient (e.g. a Slack bot token
    # where mcp.slack.com requires a user token). The upstream's WWW-Authenticate
    # advertises the UPSTREAM's resource_metadata; relaying it makes the MCP
    # client chase the upstream's PRM and fail the cross-resource check against
    # the gateway URL it connected to. Drop it so the client does not see a
    # foreign resource identifier. (Re-consent is surfaced on the token-requiring
    # methods via the URL-mode elicitation, not via this passthrough 401.)
    if egress_token_injected and status_code == 401:
        for key in [k for k in response_headers if k.lower() == "www-authenticate"]:
            del response_headers[key]
        logger.warning(
            "mcp_proxy: egress server=%s upstream 401 with injected token; "
            "dropped upstream WWW-Authenticate to avoid cross-resource PRM mismatch",
            server_name,
        )

    if _should_rewrite_mcp_apps_ui_domain(direct_route, incoming_method, status_code):
        # MCP Apps: Claude shows a page only when its ui.domain matches the URL the
        # user connected to, which is the gateway's, not the backend's.
        body_bytes = _rewrite_mcp_apps_ui_domain(
            body_bytes,
            is_sse_response,
            claims.get("connector_url", ""),
        )

    if should_mark_private(incoming_method, status_code):
        # skills/list and skills/get list one caller's skills: never shareable.
        body_bytes = mark_results_private(body_bytes, is_sse_response)

    if not should_filter:
        # Forward the upstream body and content_type unchanged. Many MCP
        # servers reply with text/event-stream (SSE) rather than plain JSON;
        # wrapping that in {"raw": "..."} via JSONResponse breaks every
        # MCP client that expects either JSON-RPC or SSE.
        return Response(
            content=body_bytes,
            status_code=status_code,
            media_type=content_type,
            headers=response_headers,
        )

    if is_sse_response:
        try:
            sse_text = body_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            logger.error(
                f"mcp_proxy: tools/list SSE body for server={server_name} is not UTF-8 "
                f"({exc}); failing closed"
            )
            raise HTTPException(status_code=502, detail="Upstream MCP server error")
        rewritten = await _filter_sse_tools_list_body(
            sse_text,
            registered_server,
            user_scopes,
        )
        if rewritten is None:
            # Could not inspect the payload. Forwarding it would leak the tools the
            # filter exists to withhold, so refuse instead.
            raise HTTPException(status_code=502, detail="Upstream MCP server error")
        return Response(
            content=rewritten.encode("utf-8"),
            status_code=status_code,
            media_type=content_type,
            headers=response_headers,
        )

    try:
        parsed = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(
            f"mcp_proxy: tools/list upstream returned non-JSON body for server={server_name}: {exc}"
        )
        return JSONResponse(
            content=_safe_parse_body(body_bytes),
            status_code=status_code,
            headers=response_headers,
        )

    result = parsed.get("result") if isinstance(parsed, dict) else None
    if isinstance(result, dict) and isinstance(result.get("tools"), list):
        # Use the same signed registration as the forwarded-body scope check.
        filtered = await filter_tools_list_response(
            registered_server,
            user_scopes,
            result["tools"],
        )
        result["tools"] = filtered
        _mark_filtered_list_private(result)
        parsed["result"] = result

    return JSONResponse(content=parsed, status_code=status_code, headers=response_headers)


def _mcp_upstream_metric_outcome(
    mcp_trace: McpSpanContext,
) -> str:
    """The ``outcome`` label for the upstream duration metric (see ``MCP_UPSTREAM_OUTCOMES``).

    Read from the transport result and the upstream's HTTP status only, never from the
    reply body, so the label is the same whether or not tracing is on.
    """
    if mcp_trace.forward is ForwardOutcome.TIMEOUT:
        return "timeout"
    if mcp_trace.forward is ForwardOutcome.BLOCKED:
        return "egress_blocked"
    status = mcp_trace.upstream_status
    if mcp_trace.forward is ForwardOutcome.TRANSPORT_ERROR or status is None:
        return "upstream_error"
    if status >= 500:
        return "upstream_5xx"
    if status >= 400:
        return "upstream_4xx"
    return "ok"


def _record_mcp_upstream_duration(
    mcp_trace: McpSpanContext,
) -> None:
    """Count one upstream call on the duration metric, when the hop made one."""
    if not mcp_trace.forwarded or mcp_trace.upstream_ms is None:
        return
    record_mcp_upstream_duration(mcp_trace.upstream_ms, _mcp_upstream_metric_outcome(mcp_trace))


def _mcp_route_label(
    virtual_backend: object,
) -> str | None:
    """Name the route kind a hop token asserts: direct, virtual, or unknown (legacy token)."""
    if virtual_backend is True:
        return "virtual"
    if virtual_backend is False:
        return "direct"
    return None


def _should_rewrite_mcp_apps_ui_domain(
    direct_route: bool,
    method: str | None,
    status_code: int,
) -> bool:
    """Return True for a reply whose MCP Apps ui.domain should be rewritten.

    Only successful resources/read replies on a direct route. On a virtual
    server's backend hop the client connected to the virtual URL, which this
    hop does not know, so the value is left alone.
    """
    if not direct_route:
        return False
    if method != MCP_APPS_RESOURCES_READ_METHOD:
        return False
    return 200 <= status_code < 300


def _rewrite_mcp_apps_ui_domain(
    body_bytes: bytes,
    is_sse: bool,
    connector_url: str,
) -> bytes:
    """Point a resources/read page's Claude ui.domain at the gateway URL.

    Returns the body unchanged without an exact, trusted public connector URL
    bound into the proxy token, or when the reply has no Claude-format ui.domain.

    Args:
        body_bytes: The upstream reply body.
        is_sse: True when the reply is text/event-stream.
        connector_url: Exact public URL from the selecting nginx location.

    Returns:
        The body to forward.
    """
    if not connector_url:
        return body_bytes
    rewritten = mcp_apps_rewrite_ui_domains(
        body_bytes,
        is_sse,
        mcp_apps_claude_ui_domain(connector_url),
    )
    if rewritten is None:
        return body_bytes
    logger.info("mcp_proxy: rewrote MCP Apps ui.domain for %s", redact_url(connector_url))
    return rewritten


def _safe_parse_body(
    body_bytes: bytes,
) -> Any:
    """Best-effort JSON parse for passthrough bodies.

    Returns the decoded JSON object if possible, otherwise a wrapper
    dict exposing the raw text. Keeps the proxy behavior lenient with
    non-standard upstream responses.
    """
    try:
        return json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {"raw": body_bytes.decode("utf-8", errors="replace")}


# ---------------------------------------------------------------------------
# Generic reverse-proxy hop (/proxy/{entity_type}/{entity_path:path})
# ---------------------------------------------------------------------------
#
# Forwards an arbitrary HTTP verb to a proxied non-MCP entity's PINNED upstream.
# nginx routes here after /validate succeeds; verify_generic_proxy_token (route
# dependency) has already verified the /validate-minted X-Internal-Token-Generic
# and stashed its claims (identity/scopes/upstream) on
# request.state.generic_proxy_claims. The destination host is cryptographically
# pinned in the token; the inbound X-Upstream-Url header is IGNORED. There is NO
# JSON-RPC parsing and NO tools/list filtering — the hop is a uniform,
# response-buffering (unary) proxy in v1 (no streaming / no WebSocket upgrade).

# The verbs the generic hop accepts. HEAD/OPTIONS included for discovery/preflight.
_GENERIC_PROXY_METHODS: list[str] = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]

# WIDER response-header allowlist than the MCP hop's _FORWARDED_RESPONSE_HEADERS:
# the generic hop fronts dashboards / static files / redirects, so it must forward
# Location (redirects), caching validators, and download/range headers. STILL
# excluded (security): Set-Cookie, Strict-Transport-Security, Content-Security-
# Policy, X-Frame-Options and other framing/policy headers — an arbitrary proxied
# backend must NOT dictate cookie or security policy on the gateway origin. Stored
# lowercase; matched case-insensitively. Adding an entry is security-relevant.
_FORWARDED_GENERIC_RESPONSE_HEADERS: frozenset[str] = frozenset(
    {
        "location",
        "content-type",
        "content-length",
        "content-encoding",
        "content-language",
        "content-disposition",
        "content-range",
        "accept-ranges",
        "cache-control",
        "etag",
        "last-modified",
        "vary",
        "age",
        "expires",
        # www-authenticate: forwarded so an API backend can negotiate auth with the
        # client. Trade-off (accepted for API-fronting): a backend can emit
        # WWW-Authenticate: Basic/Negotiate that triggers a browser credential
        # prompt on the GATEWAY origin. Revisit if generic targets become untrusted
        # HTML-only.
        "www-authenticate",
        "retry-after",
        "mcp-session-id",
        "x-mcp-session-id",
    }
)

# The gateway SETS these on every generic-proxy response (NOT forwarded from the
# backend). Because the hop can serve a backend's text/html from the gateway's OWN
# origin while dropping the backend's CSP, these keep backend HTML/JS from running
# with gateway-origin privileges (reading same-origin endpoints, riding the cookie).
_GATEWAY_SET_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": "default-src 'none'; sandbox; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}

# Metadata IPs the egress self-check probes. If EITHER is reachable, the network
# egress policy (the real DNS-rebind defense) is NOT in place.
_METADATA_PROBE_TARGETS: tuple[tuple[str, int], ...] = (
    ("169.254.169.254", 80),
    ("fd00:ec2::254", 80),
)

# Process-local feature latch. Starts None (unknown); set True/False by the
# startup egress self-check. When False, the generic hop fails closed (503)
# regardless of the config flag — an enabled flag without a verified egress
# policy is an open DNS-rebind hole, so we refuse to proxy.
_generic_proxy_feature_active: bool | None = None

# Concurrency guard (OOM): bounds in-flight generic requests so worst-case heap =
# generic_proxy_max_body_bytes * cap. Lazily created so the cap reads live config.
_generic_proxy_semaphore: asyncio.Semaphore | None = None
_generic_proxy_stream_semaphore: asyncio.Semaphore | None = None


def _get_generic_proxy_semaphore() -> asyncio.Semaphore:
    """Return the process-wide unary generic-hop semaphore (lazy init)."""
    global _generic_proxy_semaphore
    if _generic_proxy_semaphore is None:
        cap = getattr(settings, "gateway_generic_max_concurrency", 32)
        _generic_proxy_semaphore = asyncio.Semaphore(max(1, int(cap)))
    return _generic_proxy_semaphore


def _get_generic_proxy_stream_semaphore() -> asyncio.Semaphore:
    """Return the separate process-wide streaming generic-hop semaphore."""
    global _generic_proxy_stream_semaphore
    if _generic_proxy_stream_semaphore is None:
        cap = getattr(settings, "gateway_generic_stream_max_concurrency", 8)
        _generic_proxy_stream_semaphore = asyncio.Semaphore(max(1, int(cap)))
    return _generic_proxy_stream_semaphore


def _read_generic_acquire_timeout_seconds() -> float:
    """Bound how long a request may wait for either generic concurrency pool."""
    try:
        return max(
            float(getattr(settings, "gateway_generic_acquire_timeout_seconds", 5.0)),
            0.1,
        )
    except (TypeError, ValueError):
        return 5.0


def _read_generic_stream_max_duration_seconds() -> float:
    """Absolute lifetime cap for a streaming upstream response."""
    try:
        return max(
            float(getattr(settings, "gateway_generic_stream_max_duration_seconds", 3600)),
            1.0,
        )
    except (TypeError, ValueError):
        return 3600.0


def _read_generic_stream_max_bytes() -> int:
    """Maximum raw bytes forwarded by one streaming upstream response."""
    try:
        return max(
            int(getattr(settings, "gateway_generic_stream_max_bytes", 100 * 1024 * 1024)),
            1024,
        )
    except (TypeError, ValueError):
        return 100 * 1024 * 1024


def _read_generic_stream_read_timeout_seconds() -> float:
    """Idle read bound for the streaming hop: max wait for the response headers
    (time-to-first-byte) AND between subsequent chunks. Reuses the same knob that
    drives nginx proxy_read_timeout so the auth-server hop and nginx agree, and so
    a connect-then-stall upstream cannot hold a stream slot for the full absolute
    duration. The absolute duration ceiling still caps total lifetime."""
    try:
        return max(
            float(getattr(settings, "gateway_generic_stream_read_timeout_seconds", 3600)),
            1.0,
        )
    except (TypeError, ValueError):
        return 3600.0


_HOP_ENTITY_TYPE_LABELS: dict[str, str] = {"skill": "skill", "a2a_agent": "a2a_agent"}

# Status -> outcome for hop failures whose meaning the status alone settles.
# `disabled`, `auth_unavailable` and `egress_blocked` are NOT here: each shares a
# status with a different failure (503 with capacity, 502 with upstream_error), so
# their sites record explicitly before raising and the idempotent recorder keeps
# the first value.
_HOP_STATUS_OUTCOMES: dict[int, str] = {
    400: "rejected",
    413: "byte_cap",
    502: "upstream_error",
    503: "capacity",
    504: "upstream_error",
}


def _metrics_entity_type(entity_type: str) -> str:
    """Collapse a hop entity_type to the counter's three-value label set.

    Operators define custom types at will, so a raw entity_type would grow the
    label set with operator behaviour. Everything that is not a skill or an A2A
    agent is a custom record. Safe on None/empty: returns "custom".
    """
    return _HOP_ENTITY_TYPE_LABELS.get(entity_type or "", "custom")


@dataclass
class _HopOutcomeState:
    """Per-request holder so exactly one outcome is recorded for the hop."""

    entity_type: str
    recorded: bool = False


# Per-request, not per-process: each request runs in its own task, so the context
# copy isolates this. Set by the handler wrapper; read by the helper-raised failure
# sites (which have no access to the request) so they can record the outcome only
# THEY know -- a 503 from the feature latch is not the 503 from a saturated pool.
_hop_outcome_state: ContextVar[_HopOutcomeState | None] = ContextVar(
    "generic_hop_outcome", default=None
)


def _record_hop_outcome(outcome: str) -> None:
    """Record the hop outcome for this request, first writer wins.

    Idempotent because several layers can see the same failure: the site that
    raises knows the precise meaning, while the wrapper only sees a status code.
    Whoever is more specific runs first, and the wrapper's later attempt no-ops.
    """
    state = _hop_outcome_state.get()
    if state is None or state.recorded:
        return
    state.recorded = True
    record_generic_proxy_request(state.entity_type, outcome)


def _hop_outcome_for_status(status_code: int) -> str:
    """Map a returned upstream status to an outcome (the success-path branch)."""
    if status_code >= 500:
        return "upstream_5xx"
    if status_code >= 400:
        return "upstream_4xx"
    return "ok"


def _instrument_generic_hop(handler):
    """Record exactly one terminal outcome for every request entering the hop.

    A wrapper rather than per-return instrumentation: four exits raise from
    helpers, not from the handler's own returns -- the two sub-path confinement
    400s in _build_generic_outbound_url, the host-pin 400 in
    _assert_outbound_host_pinned, the 413 in _read_bounded, and the 503 in
    _acquire_generic_proxy_slot (which covers BOTH pools, since the stream pool is
    acquired inside the awaited streaming call). Instrumenting returns would miss
    exactly the SSRF-confinement refusals.

    A StreamingResponse records nothing here: its terminal is recorded by the
    generator in _generic_proxy_streaming, which runs after this returns. Failures
    raised BEFORE that response exists still land here.
    """

    @wraps(handler)
    async def wrapper(entity_type: str, entity_path: str, request: Request):
        token = _hop_outcome_state.set(_HopOutcomeState(_metrics_entity_type(entity_type)))
        try:
            response = await handler(entity_type, entity_path, request)
        except HTTPException as exc:
            _record_hop_outcome(
                _HOP_STATUS_OUTCOMES.get(
                    exc.status_code,
                    "rejected" if 400 <= exc.status_code < 500 else "upstream_error",
                )
            )
            raise
        except asyncio.CancelledError:
            # The caller hung up. CancelledError derives from BaseException, so
            # without this arm it would fall through as `internal_error` and page
            # somebody for a client disconnect. `internal_error` stays for bugs.
            _record_hop_outcome("client_closed")
            raise
        except BaseException:
            _record_hop_outcome("internal_error")
            raise
        else:
            if not isinstance(response, StreamingResponse):
                _record_hop_outcome(_hop_outcome_for_status(response.status_code))
            return response
        finally:
            _hop_outcome_state.reset(token)

    return wrapper


async def _acquire_generic_proxy_slot(
    semaphore: asyncio.Semaphore, *, pool: str = "buffered"
) -> None:
    """Acquire a generic concurrency slot within the configured queue bound."""
    try:
        await asyncio.wait_for(
            semaphore.acquire(),
            timeout=_read_generic_acquire_timeout_seconds(),
        )
    except TimeoutError as exc:
        record_generic_proxy_slot_rejected(pool)
        raise HTTPException(
            status_code=503,
            detail="Generic proxy is at capacity",
            headers={"Retry-After": "1"},
        ) from exc


def _read_generic_max_body_bytes() -> int:
    """Response-buffer cap for the generic hop (generic_proxy_max_body_bytes)."""
    minimum = 1024
    try:
        value = getattr(settings, "generic_proxy_max_body_bytes", None)
        if value is not None:
            return max(int(value), minimum)
    except (TypeError, ValueError):
        pass
    return 10 * 1024 * 1024


def _generic_tls_verify() -> bool | str:
    """Resolve the generic hop's httpx verify= from gateway_generic_tls_verify.

    Returns True (verify against system store), False (disabled — logged loud at
    startup), or a filesystem path to a custom CA bundle.
    """
    raw = str(getattr(settings, "gateway_generic_tls_verify", "true")).strip()
    if raw.lower() == "true":
        return True
    if raw.lower() == "false":
        return False
    return raw  # CA bundle path


# The 502 detail when a generic upstream replies in a coding the hop cannot decode
# while a stored credential is attached (see _generic_undecodable_reply).
_GENERIC_UNDECODABLE_DETAIL: str = "Upstream returned an unsupported content encoding"


def _vended_echo_forms(
    vended_defaults: Mapping[str, str],
) -> tuple[bytes, ...]:
    """Every form of the vended upstream header values a backend might echo.

    The registry vends the operator's stored header values only to attach them
    to the outbound request, and the caller never supplied them. The hop removes
    these forms from the response it relays, as the OpenAPI MCP bridge does.
    """
    secrets: list[str] = []
    for value in vended_defaults.values():
        secrets.extend(header_value_secrets(value))
    return secret_forms(*secrets)


def _redact_generic_response_headers(
    headers: dict[str, str],
    echo_forms: tuple[bytes, ...],
) -> dict[str, str]:
    """Replace vended credential forms in forwarded response header values."""
    if not echo_forms:
        return headers
    text_forms = [form.decode("utf-8", "replace") for form in echo_forms]
    marker = REDACTED.decode()
    redacted: dict[str, str] = {}
    for name, value in headers.items():
        for form in text_forms:
            value = value.replace(form, marker)
        redacted[name] = value
    return redacted


def _select_forwarded_generic_response_headers(
    upstream_headers: Mapping[str, str],
    *,
    preserve_body_framing: bool = False,
) -> dict[str, str]:
    """Select safe response headers with framing matched to body handling.

    Buffered responses use ``aiter_bytes`` (decoded), so stale upstream length,
    encoding, and range metadata is dropped and Starlette recomputes framing.
    Streaming responses use raw bytes and may explicitly preserve that metadata.
    """
    decoded_body_framing = {"content-length", "content-encoding", "content-range"}
    selected: dict[str, str] = {}
    for key, value in upstream_headers.items():
        lower = key.lower()
        if lower in decoded_body_framing and not preserve_body_framing:
            continue
        if lower in _FORWARDED_GENERIC_RESPONSE_HEADERS:
            selected[key] = value
    return selected


def _generic_undecoded_encoding_header(
    upstream_headers: Mapping[str, str],
) -> dict[str, str]:
    """The Content-Encoding a buffered generic reply still needs, if httpx left it encoded.

    The buffered path reads the body with ``aiter_bytes`` and drops the framing
    headers, because the body is normally decoded by then. A coding httpx has no
    decoder for (Brotli in the auth-server image) stays encoded, so without its
    header the client receives compressed bytes it cannot read. A reply on a hop
    with a stored credential never gets here: ``_generic_undecodable_reply``
    refuses it first.

    httpx skips a coding it has no decoder for and still applies the ones it has,
    so for ``br, gzip`` it removes the gzip layer and leaves a Brotli body. Only
    the codings httpx skipped describe the body the client receives.

    Returns:
        ``{"Content-Encoding": <the skipped codings>}`` for a body still encoded,
        otherwise ``{}``.
    """
    left_encoded = _unsupported_content_encodings(
        _get_header_ci(upstream_headers, "content-encoding")
    )
    if left_encoded:
        return {"Content-Encoding": ", ".join(left_encoded)}
    return {}


def _assert_outbound_host_pinned(
    outbound_url: str,
    pinned_upstream: str,
) -> None:
    """Assert the constructed outbound URL stays on the pinned upstream.

    Rejecting a literal '..' in the sub-path is NOT sufficient: httpx/urljoin can
    still resolve dot segments or other tricks after the string join. After
    building the outbound URL, its scheme/host/port MUST equal the pinned base's —
    this enforces that the sub-path append did not escape the cryptographically
    pinned host (SSRF confinement). Raises 400 on mismatch.
    """
    out = urlparse(outbound_url)
    base = urlparse(pinned_upstream)
    if (out.scheme, out.hostname, out.port) != (base.scheme, base.hostname, base.port):
        logger.warning(
            "generic_proxy: outbound host escaped pin (outbound=%s://%s:%s base=%s://%s:%s)",
            out.scheme,
            out.hostname,
            out.port,
            base.scheme,
            base.hostname,
            base.port,
        )
        raise HTTPException(status_code=400, detail="Proxy target host mismatch")


def _assert_outbound_path_confined(
    outbound_url: str,
    pinned_upstream: str,
) -> None:
    """Assert the URL httpx will send stays under the pinned base path.

    The host check above does not look at the path. Parse both URLs the way
    httpx will send them (httpx resolves literal dot segments when it parses),
    then refuse the outbound URL when its raw path still holds a dot segment or
    a backslash in any encoding, when its path leaves the base path on a segment
    boundary, or when it has a fragment the registered URL did not have. The
    raw-path check covers the registered part too, so a target URL that itself
    holds an encoded dot segment is refused; registration never needs one. The log
    line names the base path only: the full URL can carry the registered query,
    which may hold an operator key. Raises 400.
    """
    try:
        out = httpx.URL(outbound_url)
        base = httpx.URL(pinned_upstream)
    except httpx.InvalidURL as exc:
        logger.warning("generic_proxy: outbound URL could not be parsed (%s)", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Proxy target path mismatch") from exc
    raw_path = out.raw_path.split(b"?", 1)[0].decode("ascii", "replace")
    base_path = base.path.rstrip("/")
    inside = not base_path or out.path == base_path or out.path.startswith(base_path + "/")
    if path_escapes_base(raw_path) or not inside or out.fragment != base.fragment:
        logger.warning(
            "generic_proxy: outbound path left the pinned base (base_path=%r)",
            base_path,
        )
        raise HTTPException(status_code=400, detail="Proxy target path mismatch")


def _build_generic_outbound_url(
    upstream_url: str,
    entity_path: str,
    bound_registered_path: str,
    caller_query_items: list[tuple[str, str]] | None = None,
) -> str:
    """Build the final confined outbound URL, including caller query items.

    The route subpath is appended only to the registered URL's path. The
    registered query string is retained byte-for-byte and its keys are fixed:
    caller items with the same key are ignored. Non-conflicting caller items are
    appended in their original order, including duplicate and blank values.

    Confinement (SSRF): the sub-path is the route's entity_path with the bound
    registered prefix removed. Before appending, reject a sub-path that
    ``decoded_subpath_reject_reason`` refuses (a leftover ``%``, a dot segment in
    any encoding, a backslash, a control character, ``?`` or ``#``) or that contains a scheme
    (``://``) or userinfo (``@``). The call site then asserts the built URL's
    host and path. The pinned host is never replaced.
    """
    norm_route = entity_path.strip("/")
    norm_bound = bound_registered_path.strip("/")
    if norm_route == norm_bound:
        sub = ""
    elif norm_bound and norm_route.startswith(norm_bound + "/"):
        sub = norm_route[len(norm_bound) + 1 :]
    else:
        raise HTTPException(status_code=400, detail="Entity path outside bound prefix")

    if sub:
        reason = decoded_subpath_reject_reason(sub)
        if reason is None and ("://" in sub or "@" in sub):
            reason = "scheme or userinfo"
        if reason:
            logger.warning("generic_proxy: illegal sub-path (%s): %r", reason, sub[:200])
            raise HTTPException(status_code=400, detail="Illegal sub-path")

    parsed = urllib.parse.urlsplit(upstream_url)
    outbound_path = parsed.path
    if sub:
        outbound_path = outbound_path.rstrip("/") + "/" + sub

    # Fixed registered keys are parsed conservatively across both RFC '&' and
    # legacy ';' separators. Some upstream frameworks still treat semicolons as
    # parameter delimiters; recognizing both avoids a parser differential where
    # a caller appends a duplicate key that the upstream resolves last-wins.
    # Percent-decoding and case-folding further prevent encoded/case variants from
    # bypassing the conflict check. The original registered query bytes are kept.
    registered_keys = {
        urllib.parse.unquote_plus(component.partition("=")[0]).casefold()
        for component in re.split(r"[&;]", parsed.query)
        if component
    }
    caller_items = [
        (key, value)
        for key, value in (caller_query_items or [])
        if key.casefold() not in registered_keys
    ]
    caller_query = urllib.parse.urlencode(caller_items)
    outbound_query = parsed.query
    if caller_query:
        outbound_query = f"{outbound_query}&{caller_query}" if outbound_query else caller_query

    return urllib.parse.urlunsplit(
        (parsed.scheme, parsed.netloc, outbound_path, outbound_query, parsed.fragment)
    )


async def _run_egress_selfcheck() -> bool:
    """Probe the metadata IPs; return True if egress looks restricted (safe).

    A short, non-credentialed TCP connect to each metadata target. If EITHER
    connects, the network egress policy is NOT in place (open DNS-rebind) and this
    returns False. Connection refused/timeout/unreachable => that target is
    blocked (good). Never raises.
    """

    async def _one(host: str, port: int) -> bool:
        """True if the target is REACHABLE (bad)."""
        try:
            fut = asyncio.open_connection(host, port)
            reader_writer = await asyncio.wait_for(fut, timeout=2.0)
            _, writer = reader_writer
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:  # noqa: BLE001 - close best-effort  # nosec B110
                pass
            return True
        except (TimeoutError, OSError, socket.gaierror):
            return False
        except Exception as exc:  # noqa: BLE001 - never let the probe raise
            logger.debug("egress self-check probe error for %s:%s: %s", host, port, exc)
            return False

    reachable = await asyncio.gather(*(_one(h, p) for h, p in _METADATA_PROBE_TARGETS))
    return not any(reachable)


async def initialize_generic_proxy_feature() -> None:
    """Set the process-local generic-proxy feature latch at startup.

    Feature stays OFF unless BOTH (a) gateway_generic_proxy_enabled is true AND
    (b) the egress self-check passes (or is opted out). A failed self-check logs
    CRITICAL and disables the feature for this process — it does NOT fail pod
    readiness (that would take down all of /validate/OAuth for one optional
    feature). Emits gateway_egress_policy_unverified 0/1.
    """
    global _generic_proxy_feature_active

    if not getattr(settings, "gateway_generic_proxy_enabled", False):
        _generic_proxy_feature_active = False
        logger.info("Generic proxy feature disabled (gateway_generic_proxy_enabled=false)")
        return

    if not getattr(settings, "gateway_egress_selfcheck_enabled", True):
        _generic_proxy_feature_active = True
        logger.warning(
            "Generic proxy ENABLED with egress self-check OPTED OUT "
            "(GATEWAY_EGRESS_SELFCHECK_ENABLED=false) — ensure the network egress "
            "policy is enforced another way; DNS-rebind to the metadata IP is "
            "otherwise unmitigated."
        )
        _set_egress_unverified_metric(0)
        return

    egress_ok = await _run_egress_selfcheck()
    _generic_proxy_feature_active = egress_ok
    if egress_ok:
        logger.info("Generic proxy egress self-check PASSED; feature active")
        _set_egress_unverified_metric(0)
    else:
        logger.critical(
            "Generic proxy egress self-check FAILED: a cloud metadata IP "
            "(169.254.169.254 / fd00:ec2::254) is REACHABLE from the auth-server. "
            "The required network egress policy is NOT enforced — DISABLING the "
            "generic-proxy feature for this process (fail-closed). Deploy the "
            "egress NetworkPolicy/security-group before enabling this feature."
        )
        _set_egress_unverified_metric(1)

    tls_verify = str(getattr(settings, "gateway_generic_tls_verify", "true")).strip()
    if tls_verify.lower() == "false":
        logger.warning(
            "GATEWAY_GENERIC_TLS_VERIFY=false — the generic hop will NOT verify "
            "upstream TLS certificates. NOT recommended outside local testing."
        )
    elif tls_verify.lower() != "true":
        # Any non-true/false value is treated as a CA-bundle path. Log it so a typo
        # (e.g. "tru") surfaces at startup instead of silently 502-ing every request
        # (httpx would fail to load the "bundle" at connect time).
        logger.info(
            "GATEWAY_GENERIC_TLS_VERIFY=%r — generic hop will verify against this "
            "custom CA bundle path (must exist and be readable).",
            tls_verify,
        )


def _set_egress_unverified_metric(value: int) -> None:
    """Best-effort emit of the gateway_egress_policy_unverified gauge."""
    try:
        from registry.core.metrics import GATEWAY_EGRESS_POLICY_UNVERIFIED

        GATEWAY_EGRESS_POLICY_UNVERIFIED.set(value)
    except Exception as exc:  # noqa: BLE001 - metric emission must never break startup
        logger.debug("could not set gateway_egress_policy_unverified: %s", exc)


async def _generic_proxy_streaming(
    *,
    semaphore: "asyncio.Semaphore",
    method: str,
    outbound_url: str,
    request_body: bytes,
    forward_headers: dict[str, str],
    verify: bool | str,
    metrics_entity: str,
    echo_forms: tuple[bytes, ...] = (),
) -> StreamingResponse:
    """Forward a proxied entity's response to the client incrementally (SSE/chunked).

    Only reached when the SIGNED token claim ``streaming`` is true (an entity with
    proxy_streaming=true). Unlike the buffered path, the httpx client and the open
    response are NOT closed via ``async with`` here: a StreamingResponse consumes
    its body generator AFTER this function returns, so the transport must outlive
    the handler. We open both manually, hand the byte iterator to StreamingResponse,
    and close them (plus release the concurrency semaphore) in a BackgroundTask that
    runs when the response finishes -- normally or on client disconnect.

    Streaming has its own concurrency pool plus bounded queue wait, absolute
    duration, and raw-byte ceilings. follow_redirects stays False: a 30x is
    streamed back verbatim and the next hop re-enters the gateway for re-auth.

    When ``echo_forms`` is non-empty (the hop attached vended upstream headers),
    the body is read decoded instead of raw, so an echoed credential cannot hide
    inside a compressed stream. Each chunk passes through a ``StreamRedactor``,
    and the stale length/encoding framing headers are dropped as on the buffered
    path. Without vended headers the raw stream is forwarded unchanged.
    """
    # Hold a semaphore slot for the WHOLE stream lifetime (acquired here, released
    # in the cleanup task), so long-lived streams still count against the
    # concurrency cap rather than being released the instant the handler returns.
    await _acquire_generic_proxy_slot(semaphore, pool="stream")
    record_generic_proxy_stream_outcome("started")
    deadline = asyncio.get_running_loop().time() + _read_generic_stream_max_duration_seconds()
    client: httpx.AsyncClient | None = None
    released = False

    async def _cleanup() -> None:
        nonlocal released
        if released:
            return
        released = True
        try:
            if client is not None:
                await client.aclose()
        finally:
            semaphore.release()

    try:
        # A streaming upstream is idle between chunks by design, so the READ
        # timeout is disabled. The absolute deadline below still bounds client
        # construction, response headers, and the complete body lifetime.
        stream_timeout = httpx.Timeout(10.0, read=None)
        client = guarded_async_client(
            profile=PROXY_PROFILE,
            timeout=stream_timeout,
            follow_redirects=False,
            verify=verify,
        )
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("generic proxy stream duration exceeded during setup")
        stream_ctx = client.stream(
            method,
            outbound_url,
            content=request_body,
            headers=forward_headers,
        )
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise TimeoutError("generic proxy stream duration exceeded before headers")
        with _generic_backend_trace_context():
            upstream_response = await asyncio.wait_for(
                stream_ctx.__aenter__(),
                timeout=min(remaining, _read_generic_stream_read_timeout_seconds()),
            )
    except UrlValidationError as exc:
        # Guarded transport blocked the outbound at connect time (denied/rebound
        # IP). Release the semaphore/client, then surface a deliberate 502 instead
        # of an opaque 500. Log the reason only, never the raw target.
        await _cleanup()
        record_generic_proxy_stream_outcome("upstream_error")
        # The hop counter separates an egress refusal from a transport fault; both
        # leave as 502, so the status map alone would blur them.
        _record_hop_outcome("egress_blocked")
        logger.warning("generic_proxy(stream): egress blocked: %s", exc.reason)
        raise HTTPException(status_code=502, detail="Upstream not permitted") from exc
    except TimeoutError as exc:
        await _cleanup()
        record_generic_proxy_stream_outcome("duration_timeout")
        # 504 maps to upstream_error by status; this one is the absolute-duration
        # ceiling firing before headers, which is its own outcome.
        _record_hop_outcome("duration_timeout")
        logger.warning("generic_proxy(stream): absolute duration exceeded before response headers")
        raise HTTPException(status_code=504, detail="Upstream timed out") from exc
    except httpx.TimeoutException as exc:
        await _cleanup()
        record_generic_proxy_stream_outcome("upstream_error")
        logger.error(
            "generic_proxy(stream): upstream timeout for %s (%s)",
            redact_url(outbound_url),
            type(exc).__name__,
        )
        raise HTTPException(status_code=504, detail="Upstream timed out") from exc
    except httpx.HTTPError as exc:
        await _cleanup()
        record_generic_proxy_stream_outcome("upstream_error")
        logger.error(
            "generic_proxy(stream): upstream error for %s (%s)",
            redact_url(outbound_url),
            type(exc).__name__,
        )
        raise HTTPException(status_code=502, detail="Upstream error") from exc
    except asyncio.CancelledError:
        # Client disconnected before response headers: release the slot, record the
        # terminal so `started` reconciles, then propagate the cancellation.
        await _cleanup()
        record_generic_proxy_stream_outcome("client_closed")
        raise
    except BaseException:
        await _cleanup()
        raise

    if _generic_undecodable_reply(upstream_response.headers, echo_forms, outbound_url):
        await _cleanup()
        record_generic_proxy_stream_outcome("upstream_error")
        _record_hop_outcome("upstream_error")
        raise HTTPException(status_code=502, detail=_GENERIC_UNDECODABLE_DETAIL)

    status_code = upstream_response.status_code
    content_type = upstream_response.headers.get("content-type", "application/octet-stream")
    response_headers = _select_forwarded_generic_response_headers(
        dict(upstream_response.headers), preserve_body_framing=not echo_forms
    )
    response_headers = _redact_generic_response_headers(response_headers, echo_forms)
    response_headers.update(_GATEWAY_SET_SECURITY_HEADERS)
    redactor = StreamRedactor(echo_forms) if echo_forms else None

    async def _body_iterator():
        total_bytes = 0
        if redactor is None:
            iterator = upstream_response.aiter_raw().__aiter__()
        else:
            iterator = upstream_response.aiter_bytes().__aiter__()
        try:
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise TimeoutError("generic proxy stream duration exceeded")
                try:
                    chunk = await asyncio.wait_for(
                        anext(iterator),
                        timeout=min(remaining, _read_generic_stream_read_timeout_seconds()),
                    )
                except StopAsyncIteration:
                    break
                if chunk:
                    total_bytes += len(chunk)
                    max_bytes = _read_generic_stream_max_bytes()
                    if total_bytes > max_bytes:
                        record_generic_proxy_stream_outcome("byte_cap")
                        # Recorded directly, not through the idempotent wrapper: the
                        # handler already returned this StreamingResponse, so the
                        # per-request context is gone and only this generator can
                        # name the terminal.
                        record_generic_proxy_request(metrics_entity, "byte_cap")
                        raise HTTPException(
                            status_code=413,
                            detail=f"Upstream stream exceeded {max_bytes} bytes",
                        )
                    if redactor is None:
                        yield chunk
                    else:
                        released_bytes = redactor.feed(chunk)
                        if released_bytes:
                            yield released_bytes
            if redactor is not None:
                tail = redactor.flush()
                if tail:
                    yield tail
            record_generic_proxy_stream_outcome("completed")
            record_generic_proxy_request(metrics_entity, "ok")
        except TimeoutError:
            record_generic_proxy_stream_outcome("duration_timeout")
            record_generic_proxy_request(metrics_entity, "duration_timeout")
            logger.warning("generic_proxy(stream): absolute stream duration exceeded")
            raise
        except (GeneratorExit, asyncio.CancelledError):
            # Client disconnected mid-stream (generator closed / task cancelled). The
            # slot is released in `finally`; record the terminal so in-flight =
            # started - terminals stays reconcilable, then re-raise.
            record_generic_proxy_stream_outcome("client_closed")
            record_generic_proxy_request(metrics_entity, "client_closed")
            raise
        except httpx.HTTPError:
            # Upstream failed AFTER headers were sent (dropped mid-body). The status
            # line is already on the wire, so we cannot turn this into a 5xx; record
            # the terminal and abort the stream.
            record_generic_proxy_stream_outcome("upstream_error")
            record_generic_proxy_request(metrics_entity, "upstream_error")
            logger.error("generic_proxy(stream): mid-stream upstream error")
            raise
        finally:
            # Exit the stream context (the BackgroundTask closes the client and
            # releases the semaphore). Errors here are best-effort cleanup.
            try:
                await stream_ctx.__aexit__(None, None, None)
            except Exception:  # nosec B110 # noqa: BLE001 - best-effort stream close on generator exit
                pass
            finally:
                # BackgroundTask is not guaranteed to run if iteration raises
                # after response headers started (duration/byte limit or client
                # disconnect). Idempotent cleanup prevents a leaked stream slot.
                await _cleanup()

    return StreamingResponse(
        _body_iterator(),
        status_code=status_code,
        media_type=content_type,
        headers=response_headers,
        background=BackgroundTask(_cleanup),
    )


@app.api_route(
    "/proxy/{entity_type}/{entity_path:path}",
    methods=_GENERIC_PROXY_METHODS,
    dependencies=[Depends(verify_generic_proxy_token)],
)
@_instrument_generic_hop
async def generic_proxy(
    entity_type: str,
    entity_path: str,
    request: Request,
):
    """Forward an arbitrary HTTP verb to a proxied non-MCP entity's pinned upstream.

    verify_generic_proxy_token (route dependency) has already verified the token
    and stashed claims; identity/scopes/destination come from those verified
    claims, NOT the forgeable inbound headers. The hop is uniform (no JSON-RPC
    parsing, no tools/list filtering) and unary (buffers the bounded response).
    """
    # Fail closed if the feature latch is off (flag disabled OR egress self-check
    # failed). None (pre-startup) is treated as off.
    if not _generic_proxy_feature_active:
        # Recorded here, not derived from the status: a disabled feature and a
        # saturated pool both return 503, and conflating them means a switched-off
        # deployment fires a capacity alert.
        _record_hop_outcome("disabled")
        raise HTTPException(
            status_code=503,
            detail="Generic proxy feature is not active on this server",
        )

    claims = request.state.generic_proxy_claims
    upstream_url = claims["upstream_url"]  # cryptographically pinned base
    bound_registered_path = claims.get("server", "")

    # Build the confined outbound URL (sub-path appended to the pinned base) and
    # assert it stayed on the pinned host — belt (segment reject) and suspenders
    # (post-join host-equality).
    outbound_url = _build_generic_outbound_url(
        upstream_url,
        entity_path,
        bound_registered_path,
        request.query_params.multi_items(),
    )
    _assert_outbound_host_pinned(outbound_url, upstream_url)
    _assert_outbound_path_confined(outbound_url, upstream_url)

    try:
        request_body = await request.body()
    except Exception as exc:
        logger.error("generic_proxy: failed to read request body (%s)", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Invalid request body") from exc

    max_body_bytes = _read_generic_max_body_bytes()
    # Start from a small protocol-only caller baseline. Arbitrary caller headers,
    # ingress credentials, and gateway-internal identity/tokens do not cross this
    # registrant-controlled boundary. Explicitly vended overridable names are
    # considered separately below with a local reserved-name backstop.
    incoming_headers = dict(request.headers)
    forward_headers = _select_forwarded_generic_request_headers(incoming_headers)
    # Defense-in-depth egress backstop (independent of the positive allowlist above
    # and of the registration denylist): unconditionally drop every gateway-internal
    # identity / signed-token / routing-marker header from the caller baseline before
    # it can reach the registrant-controlled backend. This is a strict no-op while the
    # allowlist stays protocol-only, but fails closed if the allowlist is ever widened
    # to admit an internal name. Operator/caller upstream-auth headers (incl. an
    # explicitly-vended Authorization) are injected AFTER this by
    # _merge_generic_upstream_headers, so legitimate credentials still reach the backend.
    forward_headers = _strip_generic_internal_headers(forward_headers)
    verify = _generic_tls_verify()
    # Streaming is read from the SIGNED token claim (bound at /validate from the
    # server-set X-Generic-Streaming marker), never a forgeable inbound header.
    streaming = bool(claims.get("streaming"))

    # Upstream auth: when the SIGNED claim says the entity has registered upstream
    # headers, fetch the DECRYPTED operator values + the caller passthrough
    # allowlist from the registry's internal vend endpoint and merge them on
    # egress. The claim is bound from the server-set X-Generic-Has-Upstream-Auth
    # marker (never a forgeable header); the secret values only cross via the
    # service-token-gated internal hop. FAIL CLOSED: if the vend fails, do NOT
    # forward the request unauthenticated.
    echo_forms: tuple[bytes, ...] = ()
    if claims.get("has_upstream_auth"):
        generic_token = request.headers.get("X-Internal-Token-Generic", "")
        vended = await _vend_generic_upstream_headers(
            generic_token, entity_type, bound_registered_path
        )
        if vended is None:
            logger.error(
                "generic_proxy: upstream-headers vend failed for %s/%s; refusing to "
                "forward unauthenticated",
                entity_type,
                bound_registered_path,
            )
            # A missing credential and a dead backend both return 502; separate
            # them so a credential outage cannot read as an upstream fault.
            _record_hop_outcome("auth_unavailable")
            raise HTTPException(status_code=502, detail="Upstream auth unavailable")
        vended_defaults, overridable_names = vended
        echo_forms = _vended_echo_forms(vended_defaults)
        # Apply the per-header overridable policy: fixed operator headers overwrite
        # any caller copy; overridable headers let the caller's value win (or fall
        # back to the operator default). Every safe caller header is re-admitted
        # only when the operator explicitly opted that name in.
        _merge_generic_upstream_headers(
            forward_headers,
            incoming_headers,
            vended_defaults,
            overridable_names,
        )
        # Never let the effective gateway credential (X-Authorization first,
        # otherwise standard Authorization) reach the backend through an
        # overridable Authorization slot.
        _assert_generic_authorization_not_gateway_cred(
            forward_headers,
            _effective_ingress_gateway_credential(request.headers),
        )

    logger.info(
        "generic_proxy: type=%s path=/%s method=%s streaming=%s",
        entity_type,
        entity_path,
        request.method,
        streaming,
    )

    if streaming:
        return await _generic_proxy_streaming(
            semaphore=_get_generic_proxy_stream_semaphore(),
            method=request.method,
            outbound_url=outbound_url,
            request_body=request_body,
            forward_headers=forward_headers,
            verify=verify,
            # The streaming path owns its terminal, so it needs the label the
            # wrapper resolved for this request.
            metrics_entity=_metrics_entity_type(entity_type),
            echo_forms=echo_forms,
        )

    semaphore = _get_generic_proxy_semaphore()
    await _acquire_generic_proxy_slot(semaphore)
    try:
        try:
            # SSRF/rebinding-safe client (CLAUDE.md invariant): the guarded
            # transport resolves + validates + PINS the connection IP inside the
            # transport call for the request AND every redirect hop, so a hostname
            # that rebinds to a private/metadata IP between registration and fetch
            # is blocked at connect time. PROXY_PROFILE is the same policy the
            # registration guard uses, but it is built from THIS process's
            # settings: every deploy surface passes SSRF_ALLOWED_CIDRS here (#2018),
            # while SSRF_ALLOWED_HOSTS and gateway_proxy_allow_private_targets reach
            # the registry only. A target admitted at registration by hostname or by
            # that flag is therefore refused here (fails closed, 502).
            # follow_redirects=False (second-SSRF guard): a 30x is returned to the
            # client verbatim (Location forwarded via the allowlist); the next hop
            # re-enters the gateway and is re-authorized. Auto-following would
            # bypass egress validation and could hit an attacker Location.
            async with guarded_async_client(
                profile=PROXY_PROFILE,
                timeout=30.0,
                follow_redirects=False,
                verify=verify,
            ) as client:
                with _generic_backend_trace_context():
                    async with client.stream(
                        request.method,
                        outbound_url,
                        content=request_body,
                        headers=forward_headers,
                    ) as upstream_response:
                        if _generic_undecodable_reply(
                            upstream_response.headers, echo_forms, outbound_url
                        ):
                            _record_hop_outcome("upstream_error")
                            raise HTTPException(status_code=502, detail=_GENERIC_UNDECODABLE_DETAIL)
                        body_bytes = await _read_bounded(upstream_response, max_body_bytes)
                        status_code = upstream_response.status_code
                        content_type = upstream_response.headers.get(
                            "content-type", "application/octet-stream"
                        )
                        upstream_headers = dict(upstream_response.headers)
        except HTTPException:
            raise
        except UrlValidationError as exc:
            # The guarded transport blocked the outbound at connect time — the
            # pinned target resolved to a denied (private/metadata/rebound) IP.
            # This is the fetch-time SSRF net doing its job; surface a deliberate
            # 502 rather than letting the RegistryError escape as an opaque 500.
            # Log the reason only, never the raw target (avoid leaking internal
            # resolution detail to logs on a hostile input).
            logger.warning(
                "generic_proxy: egress blocked for %s/%s: %s",
                entity_type,
                bound_registered_path,
                exc.reason,
            )
            # A security event, not a transport fault. Recorded here because this
            # arm converts it to the same 502 an upstream failure returns, and an
            # SSRF refusal must not fire the credential-outage alert.
            _record_hop_outcome("egress_blocked")
            raise HTTPException(status_code=502, detail="Upstream not permitted") from exc
        except httpx.TimeoutException as exc:
            logger.error(
                "generic_proxy: upstream timeout for %s (%s)",
                redact_url(outbound_url),
                type(exc).__name__,
            )
            raise HTTPException(status_code=504, detail="Upstream timed out") from exc
        except httpx.HTTPError as exc:
            logger.error(
                "generic_proxy: upstream error for %s (%s)",
                redact_url(outbound_url),
                type(exc).__name__,
            )
            raise HTTPException(status_code=502, detail="Upstream error") from exc
    finally:
        semaphore.release()

    response_headers = _select_forwarded_generic_response_headers(upstream_headers)
    # A body httpx could not decode is still encoded; give the client its coding back.
    response_headers.update(_generic_undecoded_encoding_header(upstream_headers))
    # The body was read decoded, so a vended credential echoed in it is visible
    # here; remove it from the body and the forwarded header values.
    if echo_forms:
        body_bytes = redact(body_bytes, echo_forms)
        response_headers = _redact_generic_response_headers(response_headers, echo_forms)
    # Gateway-set security headers win over anything the backend tried to set
    # (the allowlist already dropped backend CSP/framing, but set ours explicitly).
    response_headers.update(_GATEWAY_SET_SECURITY_HEADERS)

    return Response(
        content=body_bytes,
        status_code=status_code,
        media_type=content_type,
        headers=response_headers,
    )


# ---------------------------------------------------------------------------
# Startup: legacy-scope audit (Issue #1026, LLD Step 9)
# ---------------------------------------------------------------------------


async def _audit_legacy_scopes_on_startup() -> int:
    """Emit one WARN per legacy scope row with a missing or invalid tools
    allowlist.

    Prefers the canonical helper from registry.auth.access_resolver when
    it is importable; falls back to a local shim that uses the same
    scope_repo auth_server already talks to. Never raises; returns the
    number of warnings emitted so tests / startup logs can assert.
    """
    try:
        from registry.auth.access_resolver import (
            audit_legacy_scopes_on_startup as _canonical_audit,
        )
    except Exception:
        _canonical_audit = None

    if _canonical_audit is not None:
        try:
            return await _canonical_audit()
        except Exception as exc:
            logger.error(
                f"Legacy scope audit (canonical) failed: {exc}",
                exc_info=True,
            )
            return 0

    # Local shim: same shape as the LLD helper, using list_groups to
    # enumerate scope names.
    warnings_emitted = 0
    try:
        scope_repo = get_scope_repository()
    except Exception as exc:
        logger.error(f"Legacy scope audit: cannot obtain scope repo: {exc}")
        return 0

    try:
        groups = await scope_repo.list_groups()
    except Exception as exc:
        logger.error(f"Legacy scope audit: list_groups failed: {exc}")
        return 0

    for scope_name in groups.keys():
        try:
            rules = await scope_repo.get_server_scopes(scope_name)
        except Exception as exc:
            logger.warning(f"Legacy scope audit: get_server_scopes({scope_name}) failed: {exc}")
            continue
        for rule in rules or []:
            if not isinstance(rule, dict) or "server" not in rule:
                continue
            server_name = rule.get("server")
            tools = rule.get("tools")
            methods = rule.get("methods") or []
            if tools is None:
                logger.warning(
                    f"legacy_scope_missing_tools scope={scope_name} "
                    f"server={server_name} methods={methods} "
                    "(post-upgrade this will deny all tools/list and "
                    "tools/call; migrate to tools: ['all'] if wildcard "
                    "was intended)"
                )
                warnings_emitted += 1
            elif (
                isinstance(tools, list)
                and not tools
                and ("tools/call" in methods or "all" in methods or "*" in methods)
            ):
                logger.warning(
                    f"empty_tools_list_with_call_method scope={scope_name} server={server_name}"
                )
                warnings_emitted += 1

    if warnings_emitted:
        logger.warning(
            f"Legacy scope audit: {warnings_emitted} warnings. See log lines "
            "above for specific scope/server pairs. Update the mcp-scopes "
            "collection before upgrading."
        )
    else:
        logger.info("Legacy scope audit: no issues found.")
    return warnings_emitted


# Startup work is owned by ``lifespan`` above. Do not add
# ``@app.on_event("startup")`` handlers: Starlette ignores them when a custom
# lifespan handler is configured.
