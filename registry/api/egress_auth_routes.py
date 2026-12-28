"""Egress credential vault API routes.

- POST /internal/egress-token: internal vend endpoint for auth_server's
  mcp_proxy hop.
- POST/GET /servers/{path}/egress-auth: operator config (admin-only).
- POST /egress-auth/initiate, GET /oauth2/egress/callback,
  GET/DELETE /egress-auth/connections/...: end-user consent + management.

Security model for POST /internal/egress-token:
- validate_internal_auth gates the caller (auth_server presents a fresh
  mcp-registry-audience service token) -- bound to the internal network.
- The forwarded X-Internal-Token (the mcp-proxy token /validate minted) is
  RE-VERIFIED here; sub + auth_method are taken from the verified claims,
  never from the request body.
- Non-per-user auth_method is rejected so a static-key/federation caller
  can never address a per-user vault bucket.
- claims["server"], the selected version ID, and its exact outbound endpoint
  are checked against the live registration and write-time credential binding.
"""

import logging
import re
import secrets
from datetime import UTC, datetime, timedelta
from html import escape
from typing import Annotated, Any
from urllib.parse import urlencode, urlparse

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from registry.auth.csrf import verify_csrf_token_flexible
from registry.auth.dependencies import browser_session_context, nginx_proxied_auth
from registry.auth.internal import validate_internal_auth
from registry.auth.proxied_token import verify_generic_proxy_token, verify_mcp_proxy_token
from registry.auth.resource_binding import mcp_proxy_route_binding
from registry.common.log_redaction import redact_url
from registry.core.config import settings
from registry.core.schemas import _validate_obo_egress_config
from registry.egress_auth import oauth_engine
from registry.egress_auth.browser_binding import (
    clear_consent_cookie,
    new_browser_binding,
    read_browser_secret,
    set_consent_cookie,
)
from registry.egress_auth.factory import get_egress_auth_service
from registry.egress_auth.providers import (
    PROVIDER_REGISTRY,
    list_provider_names,
    resolve_provider,
)
from registry.egress_auth.schemas import (
    OAuthProviderConfig,
    OAuthState,
    StoredToken,
    TokenEndpointAuthStyle,
)
from registry.egress_auth.service import (
    ConsentStartedInAnotherBrowser,
    EgressAuthError,
    EgressAuthService,
    EgressClientNotRegistered,
    ReplayGuardUnavailable,
    VaultPrincipal,
    vault_auth_method,
    vault_principal,
)
from registry.egress_auth.state_codec import InvalidState, decode_state
from registry.egress_auth.upstream_binding import (
    linked_version,
    registered_destinations,
    selected_upstream,
)
from registry.exceptions import UrlValidationError
from registry.repositories.factory import (
    get_agent_repository,
    get_custom_entity_repository,
    get_server_repository,
    get_skill_repository,
)
from registry.schemas.proxy_mixin import (
    credential_url_identity,
    resolve_proxy_target,
)
from registry.secrets import keys
from registry.secrets.factory import get_secret_store
from registry.secrets.interfaces import SecretStoreError
from registry.services.openapi_ownership import (
    managed_openapi_slug,
    points_at_own_hub,
)
from registry.services.server_service import server_service
from registry.utils.credential_encryption import (
    decrypt_custom_headers,
    encrypt_credential,
    validate_custom_header_name,
)
from registry.utils.tool_schema import (
    stored_tool_to_mcp,
)
from registry.utils.url_guard import (
    CREDENTIALED_OAUTH_PROFILE,
    PROXY_PROFILE,
    normalize_url_identity,
    validate_url,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# pat provider is a vault-key segment + display key (never resolved against the
# OAuth provider registry), so it is constrained to a short slug so a junk or
# oversized value cannot bloat the key.
_PAT_PROVIDER_RE = re.compile(r"^[a-z0-9_-]{1,64}$")

# The only server fields configure_egress_auth assigns. The save is field-scoped
# so the route itself adds nothing else to the write: it makes outbound provider
# calls between reading the server and writing it back, and a full-document write
# would revert fields another writer (the health checker's tool list and version)
# stored meanwhile. ServerService.update_server may still extend the write for a
# proxied server: it re-pins the proxy target and adds proxy_resolved_ips,
# proxy_target_host and proxy_disabled_reason (clearing the last). Those come from
# the service, not from this route, and the write always carries updated_at.
_EGRESS_CONFIG_FIELDS: tuple[str, ...] = (
    "egress_auth_mode",
    "egress_list_tools_before_consent",
    "egress_oauth",
)

# pat lifetime is mandatory and bounded: no "never expires". The cap defaults to
# 30 days and is set by EGRESS_PAT_MAX_TTL_DAYS (settings.egress_pat_max_ttl_days).
_PAT_MAX_TTL_SECONDS: int = 30 * 24 * 3600
# RFC 9207 issuer identifiers are short URLs; cap what an operator may store.
MAX_EXPECTED_ISSUER_LENGTH: int = 2048
# What the gateway records next to a client_id it registered with RFC 7591 DCR,
# so a later save can tell whether that client still fits the config.
_DCR_METADATA_KEYS: tuple[str, ...] = ("dcr_provider", "dcr_redirect_uri", "dcr_scopes")
_TTL_UNIT_SECONDS: dict[str, int] = {"minutes": 60, "hours": 3600, "days": 86400}
# Most stored tools one pre-consent tools/list returns (issue #1986). Bounds the
# vend response and the per-tool filter the mcp-proxy hop runs on it.
MAX_PRE_CONSENT_TOOLS: int = 500
# Egress modes whose users have a pre-consent state that can list stored tools.
LIST_BEFORE_CONSENT_MODES: tuple[str, ...] = ("oauth_user", "pat")
# The fields of a provider OAuth config that its stored client secret is bound to.
# A blank client_secret on save keeps the stored one only while these are unchanged.
OAUTH_CLIENT_SECRET_BINDING_FIELDS: tuple[str, ...] = (
    "provider",
    "client_id",
    "authorize_url",
    "token_url",
)


def _derive_pat_inject_header(server: dict) -> tuple[str, str]:
    """Derive the (header_name, value_prefix) the PAT is injected with.

    The PAT is injected into the SAME header the server's Backend Authentication
    uses -- it is the same upstream, so the header contract is one thing. This
    mirrors the registry's own health-check / tool-listing inject in
    ``registry/core/mcp_client.py``:

      - ``bearer``  -> ``<auth_header_name or "Authorization">: Bearer <PAT>``
      - ``api_key`` -> ``<auth_header_name or "X-API-Key">: <PAT>`` (bare, no prefix)
      - anything else (``none``/unset) -> ``Authorization: Bearer <PAT>`` (safe default)

    So an operator configures the header ONCE, in Backend Authentication, and
    ``pat`` egress inherits it; there is no separate egress header config.

    Args:
        server: The server dict (carries ``auth_scheme`` / ``auth_header_name``).

    Returns:
        ``(header_name, value_prefix)`` for the inject.
    """
    scheme = server.get("auth_scheme") or "none"
    if scheme == "bearer":
        return server.get("auth_header_name") or "Authorization", "Bearer "
    if scheme == "api_key":
        return server.get("auth_header_name") or "X-API-Key", ""
    # Backend Auth is none/unset: nothing to inherit -> safe default.
    return "Authorization", "Bearer "


def _pat_max_ttl_days() -> int:
    """Configured PAT lifetime cap in days (EGRESS_PAT_MAX_TTL_DAYS, default 30)."""
    return int(getattr(settings, "egress_pat_max_ttl_days", _PAT_MAX_TTL_SECONDS // 86400))


def _resolve_pat_ttl_seconds(
    ttl_value: int,
    ttl_unit: str,
    max_ttl_days: int | None = None,
) -> int:
    """Validate a user-supplied PAT lifetime and return it in seconds.

    Rejects a non-positive value, an unknown unit, and any window over the
    configured cap (EGRESS_PAT_MAX_TTL_DAYS, 30 days by default). Infinite
    lifetime is not representable (there is no 'never' unit).

    Args:
        ttl_value: Positive integer amount of the validity window.
        ttl_unit: One of ``minutes`` | ``hours`` | ``days``.
        max_ttl_days: Cap in days; ``None`` reads the setting.

    Returns:
        The lifetime in seconds (1 .. cap).

    Raises:
        ValueError: If the unit is unknown, the value is non-positive, or the
            resulting window exceeds the cap.
    """
    if ttl_unit not in _TTL_UNIT_SECONDS:
        raise ValueError("ttl_unit must be one of: minutes, hours, days")
    if ttl_value <= 0:
        raise ValueError("ttl_value must be a positive integer")
    days = _pat_max_ttl_days() if max_ttl_days is None else max_ttl_days
    seconds = ttl_value * _TTL_UNIT_SECONDS[ttl_unit]
    if seconds > days * 86400:
        raise ValueError(f"PAT lifetime may not exceed {days} days")
    return seconds


def _resolve_target_principal(
    body_sub: str | None,
    body_auth_method: str | None,
    user_context: dict,
) -> VaultPrincipal | None:
    """Resolve the vault principal ``(auth_method, sub)`` for a PAT read or mutation.

    The vault key is partitioned by ``(auth_method, sub, provider, server_path)``,
    where ``auth_method`` is the canonical INGRESS auth method the target user logs
    in with (``oauth2`` for every per-user IdP), NOT the egress mode. The vend path
    reads the target's canonical ``auth_method`` from their verified claims, so a
    mutation MUST write to that same partition or the credential silently never
    vends.

    Self (no override): the caller's own principal, from ``vault_principal``.
    Admin on-behalf (``body_sub`` supplied): admin-gated, and the admin MUST also
    state the target's ``auth_method`` -- the caller's own (admin's) method is NOT
    assumed. It is canonicalized the same way, so a target named by a raw IdP
    method (``jwt``, ``keycloak``) lands in the bucket the target's vend reads.
    Fail closed: a non-admin override is 403, and an on-behalf request missing the
    target ``auth_method`` is 400.

    Args:
        body_sub: Optional ``sub`` override from the request body / query.
        body_auth_method: Optional target ``auth_method`` (required with a
            ``sub`` override; ignored for self-submit).
        user_context: The verified ``nginx_proxied_auth`` context.

    Returns:
        The resolved vault principal, or None when the target owns no per-user
        bucket (the caller answers 403).

    Raises:
        HTTPException: 403 if a non-admin supplied ``sub``; 400 if an admin
            override omits ``auth_method``.
    """
    if not body_sub:
        return vault_principal(user_context)
    if not user_context.get("is_admin"):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="only an admin may submit a PAT on another user's behalf",
        )
    if not body_auth_method:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=(
                "auth_method is required when submitting a PAT on another "
                "user's behalf (the target's ingress auth method, e.g. oauth2)"
            ),
        )
    return vault_principal({"auth_method": body_auth_method, "egress_user": body_sub})


async def _openapi_envelope_response(
    server: dict,
    auth_method: str,
    sub: str,
) -> "EgressTokenResponse":
    """Vend the caller's per-user keys for an OpenAPI MCP server as one signed envelope."""
    from registry.auth.openapi_mcp_sync import ENVELOPE_HEADER
    from registry.repositories.factory import get_openapi_server_repository
    from registry.services.openapi_user_credentials import build_envelope

    slug = managed_openapi_slug(server)
    if not points_at_own_hub(server):
        # The envelope carries every per-user key in plain text (signed, not
        # encrypted), so it goes only to the server's own hub. A record repointed
        # anywhere else gets nothing (issue #2022).
        logger.warning(
            "egress vend: refusing per-user keys for %s: it does not point at its own hub",
            server.get("path"),
        )
        return EgressTokenResponse(consent_required=True)
    stored = await get_openapi_server_repository().get(slug) if slug else None
    if stored is None or stored.path != server.get("path"):
        logger.warning("egress vend: OpenAPI MCP server record missing for %s", server.get("path"))
        return EgressTokenResponse(consent_required=True)
    envelope = await build_envelope(stored, auth_method, sub)
    return EgressTokenResponse(
        access_token=envelope, pat_header_name=ENVELOPE_HEADER, pat_value_prefix=""
    )


def _vend_refused(
    detail: str,
    server_path: str,
    claims: dict,
    approved_url: str = "",
) -> HTTPException:
    """Log one egress vend refusal with the context an operator needs, return the 403.

    Names the server, signed version and route mode, and the (redacted) signed
    and approved destinations, so version skew, a stale pin and a deleted linked
    version can be told apart. None of these values are secrets.
    """
    logger.warning(
        "egress vend REFUSED (%s): server=%s claim_server=%r version_id=%r "
        "virtual_backend=%r signed_upstream=%s approved_upstream=%s",
        detail,
        server_path,
        claims.get("server"),
        claims.get("version_id"),
        claims.get("virtual_backend"),
        redact_url(claims.get("upstream_url") or ""),
        redact_url(approved_url) if approved_url else "-",
    )
    return HTTPException(status.HTTP_403_FORBIDDEN, detail=detail)


def _feature_enabled_or_404() -> None:
    if not settings.egress_auth_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="egress auth disabled")


def _callback_url() -> str:
    return settings.egress_oauth_callback_base.rstrip("/") + "/oauth2/egress/callback"


def _callback_sign_in_required() -> HTMLResponse:
    """Response for a consent callback completed by a browser with no live session."""
    return HTMLResponse(
        "<h3>Connection not saved: you are not signed in.</h3>"
        "<p>Sign in to the registry in this browser as the user who started the "
        "connection, then start connecting again.</p>",
        status_code=401,
    )


def _callback_server_not_configured() -> HTMLResponse:
    """Response for a consent callback whose server or OAuth config is gone."""
    return HTMLResponse("<h3>Connection failed: server not configured.</h3>", status_code=400)


def _callback_no_code() -> HTMLResponse:
    """Response for a provider redirect that carries no authorization code."""
    return HTMLResponse(
        "<h3>Connection not saved: the provider did not approve it.</h3>"
        "<p>The sign-in at the provider was cancelled or failed. Start connecting "
        "again to retry.</p>",
        status_code=400,
    )


def _callback_other_browser() -> HTMLResponse:
    """Response for a consent callback completed outside the browser that started it."""
    return HTMLResponse(
        "<h3>Connection not saved: this is not the browser that started it.</h3>"
        "<p>A connection has to finish in the browser where you clicked connect. "
        "A link copied to another browser, or opened after signing in again "
        "elsewhere, cannot finish it. Start connecting again from this browser.</p>",
        status_code=400,
    )


def _callback_temporarily_unavailable() -> HTMLResponse:
    """Response for a consent callback the registry could not finish or burn safely."""
    return HTMLResponse(
        "<h3>Connection not saved: the registry is temporarily unavailable.</h3>"
        "<p>The registry could not record this sign-in, so it saved nothing. "
        "Wait a minute, then start connecting again.</p>",
        status_code=503,
    )


def _callback_not_completed() -> HTMLResponse:
    """Response for a consent the service refused: expired, replayed or misconfigured.

    The reason goes to the registry log only: an ``EgressAuthError`` message can
    carry internal detail (decryption hints, wrapped upstream errors). The page
    names what an operator can act on instead. "Connection failed", the earlier
    wording, read as a network fault and sent people to DNS, TLS and firewalls,
    none of which is ever the cause once the request reached the registry.
    """
    return HTMLResponse(
        "<h3>Could not complete the connection.</h3>"
        "<p>The request reached the registry, so this is not a network problem. "
        "Either the sign-in took too long and the request expired, or this "
        "server's egress OAuth configuration is incomplete.</p>"
        "<p>Close this tab and try connecting again. If it fails a second time, "
        "check the server's egress OAuth client ID and client secret. An "
        "administrator can find the specific reason in the registry logs.</p>",
        status_code=400,
    )


def _refuse_after_unexpected_error(
    st: OAuthState,
    code_present: bool,
    exc: Exception,
) -> HTMLResponse:
    """Log an error the callback does not handle and return the retryable 503 page.

    The caller expires the consent cookie on the returned page, which is what
    kills a state whose nonce the error kept from being consumed: without its
    cookie the state fails the browser binding. An error after
    ``begin_callback`` finds the nonce already consumed.

    Args:
        st: The decoded consent state.
        code_present: Whether the provider sent an authorization code.
        exc: The error the callback raised.

    Returns:
        The retryable 503 page.
    """
    logger.error(
        "egress callback failed unexpectedly server=%s purpose=%s code_present=%s: %s",
        st.server_path,
        st.purpose,
        code_present,
        type(exc).__name__,
        exc_info=exc,
    )
    return _callback_temporarily_unavailable()


def _build_connect_url(server_path: str) -> str:
    """Build the session-verified elicitation front-door URL for a server.

    This is the ``url`` the MCP client opens for URL-mode elicitation. It points
    at the gateway's own ``/oauth2/egress/connect`` (mounted at the registry
    root, with ROOT_PATH), which verifies the opener's session before starting
    the provider consent -- so the client itself performs NO OAuth/DCR.
    """
    base = settings.registry_url.rstrip("/")
    path = server_path if server_path.startswith("/") else "/" + server_path
    return f"{base}/oauth2/egress/connect?{urlencode({'server': path})}"


def _build_request_state(
    user_id: str,
    auth_method: str,
    provider: str,
    server_path: str,
    client_id_audit: str,
) -> str | None:
    """Build the MRTR ``requestState`` blob the client echoes on retry.

    Reuses the egress AEAD ``OAuthState`` codec: the blob is integrity-protected
    and carries the principal + server + issue time, satisfying the MRTR
    requirement to reject tampered, replayed, or cross-user retries. It carries
    no ``pkce_verifier`` (this is the client<->gateway retry binding, not a
    provider-leg state). Returns None if state cannot be built (non-fatal: the
    elicitation still works via the unchanged bearer + vault re-check on retry).
    """
    from datetime import UTC, datetime

    from registry.egress_auth.schemas import OAuthState
    from registry.egress_auth.state_codec import encode_state

    try:
        state = OAuthState(
            user_id=user_id,
            auth_method=auth_method,
            client_id=client_id_audit,
            provider=provider,
            server_path=server_path,
            session_id="",
            pkce_verifier=None,
            nonce=secrets.token_urlsafe(16),
            issued_at=datetime.now(UTC).isoformat(),
        )
        return encode_state(state)
    except Exception as exc:
        logger.warning(f"egress vend: could not build request_state type={type(exc).__name__}")
        return None


def _blocked_tool_names(
    tool_overrides: object,
) -> set[str]:
    """Return the tool names a server's ``tool_overrides`` marks blocked.

    Mirrors ``get_blocked_tools`` in the server repository, on a document the
    caller already holds, so no second read is needed.
    """
    if not isinstance(tool_overrides, dict):
        return set()
    blocked: set[str] = set()
    for name, entry in tool_overrides.items():
        if isinstance(entry, dict) and entry.get("blocked") is True:
            blocked.add(name)
    return blocked


def _pre_consent_tool_list(
    server: dict,
    selected: dict,
    direct_route: bool,
    wanted: bool,
) -> list[dict] | None:
    """Stored tools to list before consent, or None to keep today's response.

    Issue #1986: some clients only call tools an admin enabled ahead of time,
    so a pre-consent list holding only the connect tool gives them nothing to
    call. A server that opts in lists its stored tools instead, the way a
    virtual route already does.

    Returns None unless the mcp-proxy hop asked (it asks only for a direct-route
    tools/list), the route is direct, and the server opted in. Blocked tools are
    dropped here. The caller's per-tool grants are applied by the mcp-proxy hop.

    Args:
        server: The active server document.
        selected: The version document the route is bound to (``server`` itself
            for the active version).
        direct_route: True only when the signed proxy token carries
            ``virtual_backend`` and it is False. A token without the claim is
            not treated as direct, matching the mcp-proxy hop.
        wanted: ``include_pre_consent_tools`` from the request.

    Returns:
        MCP tool entries, possibly empty, or None.
    """
    if not wanted or not direct_route:
        return None
    if server.get("egress_list_tools_before_consent") is not True:
        return None
    # A linked inactive version may lack its own tool_list; it borrows the
    # active version's, as virtual server mappings do.
    raw = selected.get("tool_list") if "tool_list" in selected else server.get("tool_list")
    if not isinstance(raw, list) or not raw:
        logger.warning(
            "egress vend: %s lists tools before consent but has no stored tool_list",
            server.get("path"),
        )
        return None
    blocked = _blocked_tool_names(server.get("tool_overrides"))
    tools: list[dict] = []
    for entry in raw[:MAX_PRE_CONSENT_TOOLS]:
        converted = stored_tool_to_mcp(entry)
        if converted is not None and converted["name"] not in blocked:
            tools.append(converted)
    logger.info(
        "egress vend: returning %d stored tools before consent for %s",
        len(tools),
        server.get("path"),
    )
    return tools


class EgressTokenRequest(BaseModel):
    """Body for POST /internal/egress-token.

    server_path identifies the registered server whose selected version and exact
    outbound destination are checked against the signed proxy token. Identity
    (sub/auth_method) is re-derived from that token, never the request body.
    """

    server_path: str
    include_pre_consent_tools: bool = Field(
        default=False,
        description="Set by the mcp-proxy hop on a direct-route tools/list. Asks the "
        "registry to return the server's stored tools on a consent miss when the server "
        "opted in (egress_list_tools_before_consent). A hint only: the registry still "
        "decides from the verified token's route binding and the stored opt-in.",
    )


class EgressTokenResponse(BaseModel):
    """Vend result. ``access_token`` is None on a clean miss (consent required).

    On a consent-required miss for a properly egress-configured server, the
    registry returns ``connect_url`` so mcp_proxy can send the user to connect.
    No provider authorize URL is returned: a consent must start in the browser
    that finishes it, and the vend has no browser. ``connect_url`` is None when
    the server isn't egress-configured / the caller isn't a per-user principal
    (nothing to connect)."""

    access_token: str | None = None
    consent_required: bool = False
    connect_url: str | None = Field(
        default=None,
        description="Session-verified gateway front door for MCP URL-mode "
        "elicitation (``GET /oauth2/egress/connect?server=<path>``). The mcp_proxy "
        "hop puts this in the ``elicitation/create`` ``url`` field. This route "
        "re-verifies the opener's gateway session against the elicited principal "
        "(anti-phishing), binds the consent to the opener's browser, and needs NO "
        "client-side OAuth/DCR -- so it works with providers like Entra that do "
        "not support RFC 7591 DCR.",
    )
    request_state: str | None = Field(
        default=None,
        description="Opaque AEAD blob the MCP client echoes back on retry "
        "(MRTR ``requestState``). Binds the principal + server + issue time so a "
        "tampered/replayed/cross-user retry is rejected. Built with the egress "
        "OAuth state codec.",
    )
    provider: str | None = Field(
        default=None,
        description="Provider key (github/google/entra/...) for the human-readable "
        "elicitation message.",
    )
    # obo_exchange directive (returned instead of a token; the exchange runs in
    # auth_server, which holds the gateway's IdP creds and the raw ingress JWT).
    mode: str | None = Field(
        default=None,
        description="Egress mode for this server: 'obo_exchange' when the caller "
        "should perform a same-IdP OBO token exchange instead of a vault vend.",
    )
    obo_target_audience: str | None = Field(
        default=None,
        description="obo_exchange: the 'aud' the auth_server requests in the OBO exchange.",
    )
    obo_scopes: list[str] | None = Field(
        default=None,
        description="obo_exchange: audience-scoped scopes for the exchange request.",
    )
    # pat: the header the vended PAT is injected into and its value prefix,
    # derived at vend time from the server's Backend Auth scheme, so mcp_proxy
    # can build "<pat_header_name>: <pat_value_prefix><PAT>" instead of the
    # hard-coded "Authorization: Bearer". Only set on a pat hit.
    pat_header_name: str | None = Field(
        default=None,
        description="pat: HTTP header to inject the PAT into (e.g. Authorization, PRIVATE-TOKEN).",
    )
    pat_value_prefix: str | None = Field(
        default=None,
        description="pat: value prefix before the PAT (e.g. 'Bearer ' or '' for a bare token).",
    )
    pre_consent_tools: list[dict[str, Any]] | None = Field(
        default=None,
        description="MCP tool entries (name, description, inputSchema) from the selected "
        "version's stored tool_list, blocked tools removed. Set only on a consent miss "
        "when the request asked, the route is direct and the server opted in. Not "
        "filtered by the caller's tool grants: the mcp-proxy hop applies those.",
    )


class GenericUpstreamHeadersRequest(BaseModel):
    """Body for POST /internal/generic-upstream-headers.

    entity_type + registered_path identify the proxied entity whose stored
    upstream headers are vended. Identity and the pinned upstream are NOT trusted
    from the body -- they are re-derived from the forwarded generic-proxy token.
    """

    entity_type: str
    registered_path: str


class GenericUpstreamHeadersResponse(BaseModel):
    """Decrypted upstream auth headers for the generic hop to inject on egress.

    ``headers`` is empty only when the live, exactly matched entity has no stored
    operator defaults (for example, it has only valid caller-overridable slots
    on HTTPS, or has no credential-header configuration at all).
    Missing/inactive/targetless entities and credential failures are errors,
    never empty successful responses.

    ``overridable_names`` is the caller passthrough allowlist (the entity's
    ``custom_header_overridable_names``): on egress the hop forwards a
    caller-supplied header ONLY if its name is in this set, and lets the caller's
    value win over an operator default of the same name. Names only, no secret --
    they gate which caller headers survive; they never carry a value.
    """

    headers: dict[str, str] = Field(default_factory=dict)
    overridable_names: list[str] = Field(default_factory=list)


def _proxyable_repo_for(entity_type: str):
    """Return the repository that owns an entity type, or None for unknown types.

    a2a_agent/skill/mcp_server map to their dedicated repos; every other token is
    a custom-entity descriptor name and lives in the custom-entity repo.
    """
    if entity_type == "a2a_agent":
        return get_agent_repository()
    if entity_type == "skill":
        return get_skill_repository()
    if entity_type == "mcp_server":
        return get_server_repository()
    # Custom entities carry their descriptor name as the type token.
    return get_custom_entity_repository()


@router.post(
    "/internal/generic-upstream-headers",
    response_model=GenericUpstreamHeadersResponse,
)
async def vend_generic_upstream_headers(
    body: GenericUpstreamHeadersRequest,
    _caller: Annotated[str, Depends(validate_internal_auth)],
    x_internal_token: Annotated[str | None, Header(alias="X-Internal-Token-Generic")] = None,
) -> GenericUpstreamHeadersResponse:
    """Vend an entity's decrypted static upstream headers for the generic hop.

    Security model (mirrors POST /internal/egress-token):
    - validate_internal_auth gates the caller (auth_server presents a fresh
      internal service token) -- bound to the internal network.
    - The forwarded X-Internal-Token-Generic is RE-VERIFIED here; the entity
      identity (entity_type/server) and the pinned upstream come from the
      verified claims, never from the request body.
    - The token's upstream_url is cross-checked against the entity's registered
      effective target, so a forged X-Resolved-Generic-Upstream (minted via a
      direct /validate call) cannot cause headers to be vended for an
      attacker-controlled host.
    - The plaintext header VALUES leave the registry ONLY over this internal,
      service-token-gated hop; they are never rendered into nginx or logged.

    Missing, inactive, targetless, mismatched, or undecryptable entities fail
    closed with a non-2xx response. An empty 200 is reserved for a live entity
    that genuinely has no configured upstream credential headers.
    """
    if not x_internal_token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="missing X-Internal-Token-Generic")

    # Independently re-verify the generic-proxy token; identity + pinned upstream
    # are the verified claims, never asserted body fields.
    claims = verify_generic_proxy_token(x_internal_token)
    entity_type = claims.get("entity_type") or ""
    registered_path = claims.get("server") or ""
    token_upstream = claims.get("upstream_url") or ""

    # The body must agree with the signed claims (defence-in-depth; the claims win).
    if body.entity_type != entity_type or body.registered_path != registered_path:
        logger.warning(
            "generic upstream-headers: body/token mismatch (body=%s/%s token=%s/%s); refusing",
            body.entity_type,
            body.registered_path,
            entity_type,
            registered_path,
        )
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="entity mismatch")

    # Registered path is the entity's stored id (skills/custom/agents key on it).
    path = registered_path if registered_path.startswith("/") else "/" + registered_path

    repo = _proxyable_repo_for(entity_type)
    entity = await repo.get(path)
    if entity is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="proxied entity not found")

    doc = entity.model_dump() if hasattr(entity, "model_dump") else dict(entity)

    # Must still be a live proxied entity resolving to a target (not disabled,
    # auto-disabled, federated, or targetless). An empty 200 here would make the
    # proxy forward without credentials, silently downgrading authentication.
    effective_target = resolve_proxy_target(entity_type, doc)
    if not effective_target:
        raise HTTPException(
            status.HTTP_409_CONFLICT, detail="proxied entity is inactive or has no target"
        )

    # Compare the complete canonical target (scheme, host, effective port, path,
    # and query), not only the origin. Credentials registered for /v1 or one
    # tenant query must never be vended to /v2 or another tenant on the same host.
    try:
        token_target = normalize_url_identity(token_upstream)
        registered_target = normalize_url_identity(effective_target)
    except Exception as exc:
        logger.warning(
            "generic upstream-headers REFUSED: invalid target identity for %s/%s: %s",
            entity_type,
            registered_path,
            type(exc).__name__,
        )
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="upstream not registered for this entity"
        ) from exc
    if token_target != registered_target:
        logger.warning(
            "generic upstream-headers REFUSED: token target %r does not exactly match "
            "registered target %r for %s/%s",
            redact_url(token_upstream),
            redact_url(effective_target),
            entity_type,
            registered_path,
        )
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="upstream not registered for this entity"
        )

    # Backstop the stored set against the never-forward gateway-cred/internal
    # denylist (registration validation already blocks these, but a bypass-written
    # doc -- direct DB write, migration -- must not slip one through). Applies to
    # BOTH the operator DEFAULTS and the overridable allowlist: only
    # ``Authorization`` is allowed among reserved names (its fixed form is rejected
    # at validation and its bearer is guarded by the equal-token check at the hop);
    # every other reserved name is dropped so the hop can never inject / forward a
    # gateway-internal header (X-Internal-Token*, X-User, ...) to the backend.
    from registry.constants import (
        CALLER_OVERRIDABLE_RESERVED_HEADER_NAMES,
        RESERVED_CUSTOM_HEADER_NAMES,
    )

    def _allowed_upstream_name(name: str) -> bool:
        lower = name.lower()
        return (
            lower not in RESERVED_CUSTOM_HEADER_NAMES
            or lower in CALLER_OVERRIDABLE_RESERVED_HEADER_NAMES
        )

    raw_registered = doc.get("custom_header_names") or []
    raw_overridable = doc.get("custom_header_overridable_names") or []
    raw_encrypted = doc.get("custom_headers_encrypted") or []
    if not isinstance(raw_registered, list) or not isinstance(raw_overridable, list):
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credential metadata is invalid",
        )
    try:
        registered_names = [validate_custom_header_name(name) for name in raw_registered]
        overridable_names = [validate_custom_header_name(name) for name in raw_overridable]
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credential metadata is invalid",
        ) from exc

    registered_names = [name for name in registered_names if _allowed_upstream_name(name)]
    overridable_names = [name for name in overridable_names if _allowed_upstream_name(name)]
    registered_lower = [name.lower() for name in registered_names]
    overridable_lower_list = [name.lower() for name in overridable_names]
    if (
        len(set(registered_lower)) != len(registered_lower)
        or len(set(overridable_lower_list)) != len(overridable_lower_list)
        or not set(overridable_lower_list).issubset(registered_lower)
    ):
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credential metadata is invalid",
        )

    # Never vend a stored secret OR permit a caller credential passthrough to a
    # cleartext target. Check storage presence before decryption so corrupted
    # ciphertext cannot bypass the transport requirement.
    has_credential_headers = bool(raw_encrypted or registered_names or overridable_names)
    if has_credential_headers and urlparse(registered_target).scheme != "https":
        logger.warning(
            "generic upstream-headers REFUSED: credential headers configured for non-HTTPS "
            "target on %s/%s",
            entity_type,
            registered_path,
        )
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="upstream credential headers require an HTTPS target",
        )

    try:
        decrypted = decrypt_custom_headers(raw_encrypted, strict=True)
    except ValueError as exc:
        logger.error(
            "generic upstream-headers REFUSED: stored credential decryption failed for %s/%s: %s",
            entity_type,
            registered_path,
            exc,
        )
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credentials are unavailable",
        ) from exc

    allowed_decrypted = [header for header in decrypted if _allowed_upstream_name(header["name"])]
    decrypted_lower_list = [header["name"].lower() for header in allowed_decrypted]
    if len(set(decrypted_lower_list)) != len(decrypted_lower_list):
        logger.error(
            "generic upstream-headers REFUSED: duplicate stored credential names for %s/%s",
            entity_type,
            registered_path,
        )
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credential metadata is invalid",
        )

    headers = {header["name"]: header["value"] for header in allowed_decrypted}
    unexpected_headers = sorted(
        name for name in headers if name.lower() not in set(registered_lower)
    )
    if unexpected_headers:
        logger.error(
            "generic upstream-headers REFUSED: inconsistent stored credential names for %s/%s",
            entity_type,
            registered_path,
        )
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credential metadata is invalid",
        )

    # Every non-overridable registered name is a fixed operator header and must
    # have produced a plaintext value. Overridable names with no encrypted row
    # are legitimate caller-only slots and therefore are intentionally excluded
    # from this expectation.
    overridable_lower = {name.lower() for name in overridable_names}
    expected_fixed = {
        name.lower(): name for name in registered_names if name.lower() not in overridable_lower
    }
    decrypted_lower = {name.lower() for name in headers}
    missing_fixed = [name for lower, name in expected_fixed.items() if lower not in decrypted_lower]
    if missing_fixed:
        logger.error(
            "generic upstream-headers REFUSED: missing stored fixed header values for %s/%s: %s",
            entity_type,
            registered_path,
            sorted(missing_fixed),
        )
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="stored upstream credentials are incomplete",
        )

    # Log names + count only -- never the header values.
    logger.info(
        "generic upstream-headers vended for %s/%s: defaults=%s overridable=%s",
        entity_type,
        registered_path,
        sorted(headers.keys()),
        sorted(overridable_names),
    )
    return GenericUpstreamHeadersResponse(headers=headers, overridable_names=overridable_names)


@router.post("/internal/egress-token", response_model=EgressTokenResponse)
async def vend_egress_token(
    body: EgressTokenRequest,
    _caller: Annotated[str, Depends(validate_internal_auth)],
    x_internal_token: Annotated[str | None, Header(alias="X-Internal-Token")] = None,
) -> EgressTokenResponse:
    """Vend a per-user egress access token for the mcp_proxy hop.

    Returns 401 if the feature is off or the forwarded mcp-proxy token is
    missing/invalid; a clean miss (no connection, non-per-user caller, upstream
    mismatch, etc.) returns ``consent_required=True`` with no token.
    """
    if not settings.egress_auth_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="egress auth disabled")

    if not x_internal_token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="missing X-Internal-Token")

    # Independently re-verify the mcp-proxy token; identity is the verified
    # claim, never an asserted body field.
    claims = verify_mcp_proxy_token(x_internal_token)
    token_upstream = claims.get("upstream_url") or ""

    # Only real per-user principals may vend. The method is canonicalized the way
    # every registry route canonicalizes it (vault_auth_method, vault_principal).
    if vault_auth_method(claims) is None:
        logger.info(
            "egress vend: non-per-user auth_method %r -> consent", claims.get("auth_method")
        )
        return EgressTokenResponse(consent_required=True)

    # The proxy passes the registered backend's full path without a leading
    # slash (e.g. "peer/jira"). Preserve every segment so the vault key and
    # upstream allowlist belong to that backend, never its peer prefix.
    server_path = body.server_path if body.server_path.startswith("/") else "/" + body.server_path
    if claims.get("server") != server_path.strip("/"):
        raise _vend_refused("server binding mismatch", server_path, claims)

    server = await get_server_repository().get(server_path)
    if server is None:
        return EgressTokenResponse(consent_required=True)

    egress_mode = server.get("egress_auth_mode")
    if egress_mode not in ("oauth_user", "obo_exchange", "pat") or not server.get("egress_oauth"):
        return EgressTokenResponse(consent_required=True)

    binding = mcp_proxy_route_binding(claims)
    if binding is None:
        raise _vend_refused("version binding missing", server_path, claims)
    version_id, virtual_backend = binding
    selected = await linked_version(server, server_path, version_id) if version_id else server
    if selected is None:
        raise _vend_refused("version not registered", server_path, claims)

    try:
        approved_url = selected_upstream(selected, virtual_backend)
    except ValueError as exc:
        raise _vend_refused("version has no endpoint", server_path, claims) from exc
    if token_upstream != approved_url:
        raise _vend_refused(
            "upstream not registered for this version", server_path, claims, approved_url
        )
    # The credential must have been approved for this exact destination.
    requested_upstream = approved_url
    egress_oauth = server["egress_oauth"]
    # Stored tools for a pre-consent tools/list (issue #1986). Built only on the
    # two consent-miss returns below, never for a successful vend.
    direct_route = claims.get("virtual_backend") is False

    # obo_exchange: return the exchange DIRECTIVE, not a token. The actual IdP
    # token exchange runs in auth_server (which holds the gateway's own IdP
    # credentials and the raw ingress JWT); the registry never sees the JWT and
    # holds no per-user token for this mode. Stateless -- no vault lookup.
    if egress_mode == "obo_exchange":
        # Defense in depth: re-validate the STORED directive before vending it to
        # the exchange engine. The write path validates on persist, but a directive
        # written before that enforcement existed (or by any other mutation path)
        # must never be exchanged for a delegated token to a disallowed audience.
        # Fail closed: a stored directive that no longer passes the floor is a
        # refusal, never a silent passthrough.
        try:
            _validate_obo_egress_config(
                egress_oauth.get("target_audience"), egress_oauth.get("scopes")
            )
        except ValueError as exc:
            logger.warning(
                "egress vend REFUSED: stored obo_exchange directive for %s is not allowlisted: %s",
                server_path,
                exc,
            )
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                detail="obo_exchange target audience is not allowed for this server",
            ) from exc
        return EgressTokenResponse(
            mode="obo_exchange",
            obo_target_audience=egress_oauth.get("target_audience"),
            obo_scopes=egress_oauth.get("scopes") or [],
        )

    # The vault principal, from the verified claims through the same
    # vault_principal every registry route uses. obo_exchange returned above
    # without one: it is stateless, never reads the vault, and the exchange keys
    # on the raw ingress JWT. The user id is the ``egress_user`` claim /validate
    # stamped (_canonical_egress_user in the auth server), with deliberately NO
    # fallback to ``sub``: the mcp-proxy token's ``sub`` is the login username, a
    # different identifier namespace from the one the consent path wrote, so
    # falling back would key the vault on a second identity for the same human
    # (silent miss, 0 tools). A per-user caller without the claim (a token minted
    # before it existed, which expires within one short token TTL) is refused and
    # logged.
    principal = vault_principal(claims)
    if principal is None:
        logger.warning(
            "egress vend: per-user auth_method %r with no egress_user claim for %s "
            "-> consent (refusing to key the vault on the token's username sub)",
            claims.get("auth_method"),
            server_path,
        )
        return EgressTokenResponse(consent_required=True)
    auth_method, sub = principal

    # pat: vend the stored per-user PAT. This branch runs BEFORE oauth_user so a
    # pat server is never routed through svc.get_valid_token (which resolves an
    # OAuth provider and rejects a token stored with client_id=None). A miss
    # (never submitted OR expired) is TERMINAL: set mode="pat" so auth_server
    # emits the PAT-missing message; NO connect_url (not interactive).
    if egress_mode == "pat" and managed_openapi_slug(server):
        # An OpenAPI MCP server (issue #2022): one key per per-user target, packed
        # into a signed envelope for the container. Always minted, even empty, so
        # the server's shared targets keep working for a caller with no keys.
        return await _openapi_envelope_response(server, auth_method, sub)

    if egress_mode == "pat":
        provider = egress_oauth.get("provider")
        token = await get_egress_auth_service().get_pat(
            auth_method=auth_method,
            user_id=sub,
            provider=provider,
            server_path=server_path,
            requested_upstream=requested_upstream,
        )
        if token is not None:
            # The PAT is injected into the SAME header the server's Backend
            # Authentication uses (same upstream, one header contract). Derived
            # from auth_scheme/auth_header_name; no separate egress header config.
            header_name, value_prefix = _derive_pat_inject_header(server)
            return EgressTokenResponse(
                access_token=token,
                pat_header_name=header_name,
                pat_value_prefix=value_prefix,
            )
        return EgressTokenResponse(
            consent_required=True,
            mode="pat",
            pre_consent_tools=_pre_consent_tool_list(
                server,
                selected,
                direct_route=direct_route,
                wanted=body.include_pre_consent_tools,
            ),
        )

    svc = get_egress_auth_service()
    try:
        access_token = await svc.get_valid_token(
            auth_method=auth_method,
            user_id=sub,
            server_path=server_path,
            egress_oauth=egress_oauth,
            requested_upstream=requested_upstream,
            # This is the END-USER runtime hop, so it may only vend an entry a user
            # consented for egress -- never the identity the registry borrows.
            purpose=keys.EGRESS_PURPOSE,
        )
    except SecretStoreError as exc:
        # The store already rode out a bounded backoff (transient Vault/OpenBao
        # blip during an HA leader election / pod restart) and still failed. This
        # is NOT a miss: the user may well have a vaulted token we just can't read
        # right now. Returning consent_required here would wrongly tell them to
        # reconnect; a 500 would surface to the caller as an opaque tokenless
        # upstream 401. Instead fail closed with a retryable 503, mirroring the
        # consent-callback write path, so the vend hop can hand back a clear
        # "temporarily unavailable, retry" signal instead of a silent failure.
        logger.warning(
            "egress vend: token store temporarily unavailable for %s: %s", server_path, exc
        )
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="egress credential store temporarily unavailable",
        ) from exc
    if access_token is not None:
        return EgressTokenResponse(access_token=access_token)

    # Miss: no usable token (never connected, or refresh dead). Hand back the
    # session-verified gateway front door (MCP URL-mode elicitation) the client
    # opens verbatim; it starts the provider consent in the user's browser and
    # binds it there. The vend builds no provider authorize URL: it has no
    # browser to bind, so that consent could never complete. The matching
    # ``request_state`` is an AEAD blob the client echoes back on retry; it binds
    # the principal + server + issue time so a tampered/replayed/cross-user retry
    # is rejected (MRTR requestState integrity requirement).
    provider = egress_oauth.get("provider")
    connect_url = _build_connect_url(server_path)
    request_state = _build_request_state(
        user_id=sub,
        auth_method=auth_method,
        provider=provider or "",
        server_path=server_path,
        client_id_audit=claims.get("client_id") or "",
    )

    return EgressTokenResponse(
        consent_required=True,
        connect_url=connect_url,
        request_state=request_state,
        provider=provider,
        pre_consent_tools=_pre_consent_tool_list(
            server,
            selected,
            direct_route=direct_route,
            wanted=body.include_pre_consent_tools,
        ),
    )


# ---------------------------------------------------------------------------- #
# Public endpoints. Operator config + end-user consent/connections.
# ---------------------------------------------------------------------------- #


class EgressConfigRequest(BaseModel):
    """Configure egress auth on a server (admin/registrant)."""

    egress_auth_mode: str = "oauth_user"  # "none" | "oauth_user" | "obo_exchange" | "pat"
    egress_provider: str = ""
    client_id: str = ""
    client_secret: str | None = None  # write-only; encrypted, never echoed
    scopes: list[str] = []
    custom_authorize_url: str | None = None
    custom_token_url: str | None = None
    custom_scope_separator: str | None = None
    custom_token_auth_style: str | None = None
    custom_resource: str | None = None  # RFC 8707 resource indicator (custom only)
    expected_issuer: str | None = None  # RFC 9207 issuer of the provider (any provider)
    # obo_exchange only: the internal MCP server's audience (IdP-shaped).
    target_audience: str | None = None
    # oauth_user and pat only: list the stored tools on a direct-route tools/list
    # before the user connects (issue #1986). Like every field here, omitting it
    # on a POST resets it, because the request replaces the whole config.
    list_tools_before_consent: bool = False
    # oauth_user with a dynamic-client-registration provider only: register a new
    # client even when the stored one still fits (e.g. the provider revoked it).
    # Ignored by every other provider and mode.
    re_register: bool = False


def _egress_config_view(server: dict) -> dict:
    """Non-secret view of a server's egress config + the callback URL to register."""
    eo = server.get("egress_oauth") or {}
    return {
        "path": server.get("path"),
        "egress_auth_mode": server.get("egress_auth_mode", "none"),
        "egress_provider": eo.get("provider"),
        "scopes": eo.get("scopes", []),
        "target_audience": eo.get("target_audience"),
        "callback_url": _callback_url(),
        "custom_authorize_url": eo.get("custom_authorize_url"),
        "custom_token_url": eo.get("custom_token_url"),
        "custom_scope_separator": eo.get("custom_scope_separator"),
        "custom_token_auth_style": eo.get("custom_token_auth_style"),
        "custom_resource": eo.get("custom_resource"),
        "expected_issuer": eo.get("expected_issuer"),
        "list_tools_before_consent": server.get("egress_list_tools_before_consent") is True,
    }


def _require_admin(user_context: dict) -> None:
    if not user_context.get("is_admin"):
        raise HTTPException(status.HTTP_403_FORBIDDEN, detail="admin required")


def _validated_expected_issuer(
    value: str | None,
) -> str | None:
    """Validate an RFC 9207 / RFC 8414 issuer identifier, or return None.

    An issuer is an https URL with no query and no fragment. Blank means not set.

    Raises:
        HTTPException: 400 when the value is set but is not a valid issuer.
    """
    issuer = (value or "").strip()
    if not issuer:
        return None
    parsed = urlparse(issuer)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
        or len(issuer) > MAX_EXPECTED_ISSUER_LENGTH
    ):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="expected_issuer rejected: must be an https URL without a query or fragment",
        )
    return issuer


def _validate_custom_provider_urls(
    custom_authorize_url: str | None,
    custom_token_url: str | None,
    custom_resource: str | None,
) -> None:
    """Reject a ``custom`` provider's URLs unless they are safe to call.

    Raises:
        HTTPException: 400 naming the rejected field.
    """
    for field, url, profile in (
        ("custom_authorize_url", custom_authorize_url, PROXY_PROFILE),
        ("custom_token_url", custom_token_url, CREDENTIALED_OAUTH_PROFILE),
    ):
        try:
            validate_url(url or "", profile=profile, require_https=True, resolve=False)
        except UrlValidationError as exc:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST, detail=f"{field} rejected: {exc}"
            ) from exc
    if custom_resource:
        pr = urlparse(custom_resource)
        if pr.scheme != "https" or not pr.netloc or pr.fragment:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                detail="custom_resource rejected: must be an absolute https URI without a fragment",
            )


def _apply_provider_scopes(
    cfg: OAuthProviderConfig,
    eo: dict,
) -> None:
    """Fill in the provider's default scopes and union in its required ones, in place.

    Defaults apply only when the operator supplies no scopes, so explicit scopes
    always win. Required scopes are appended whatever the operator sent: a
    default would not help an explicit list that omits a mandatory scope, and
    for Atlassian's Rovo MCP that omission fails only after the user submits
    consent, with an opaque invalid_request that names no scope. Appending keeps
    the configured order, so an already-correct list is unchanged. Doing this
    once, here, means the persisted entry, the DCR registration and the
    authorize URL all see the same scope list.
    """
    if not eo["scopes"] and cfg.default_scopes:
        eo["scopes"] = list(cfg.default_scopes)
    if cfg.required_scopes:
        eo["scopes"] = list(eo["scopes"]) + [
            s for s in cfg.required_scopes if s not in eo["scopes"]
        ]


def _oauth_client_binding(
    config: dict,
) -> dict[str, str]:
    """Return the fields of a provider OAuth config that its client secret is bound to.

    The endpoints come from resolve_provider, so a built-in provider's fixed
    URLs and a custom provider's custom_* URLs compare the same way, and stale
    custom_* values sent with a built-in provider are ignored. A config that
    does not resolve returns empty values, which no valid new config matches,
    so its stored secret is never kept (fail closed).

    Args:
        config: A stored or newly built provider config (EgressOAuthConfig shape).

    Returns:
        A dict keyed by OAUTH_CLIENT_SECRET_BINDING_FIELDS.
    """
    try:
        cfg = resolve_provider(config)
    except ValueError:
        return dict.fromkeys(OAUTH_CLIENT_SECRET_BINDING_FIELDS, "")
    return {
        "provider": config.get("provider") or "",
        "client_id": (config.get("client_id") or "").strip(),
        "authorize_url": credential_url_identity(cfg.authorize_url),
        "token_url": credential_url_identity(cfg.token_url),
    }


def _reusable_prior_secret(
    prior_config: dict | None,
    eo: dict,
) -> str | None:
    """Return the stored ciphertext a blank client_secret may keep.

    Args:
        prior_config: The stored provider config, or None on first save.
        eo: The new config, already validated and resolvable.

    Returns:
        The stored ciphertext, or None when nothing is stored.

    Raises:
        HTTPException: 400 when a secret is stored but the client it belongs
            to (provider, client_id, authorize or token URL) changed.
    """
    prior_config = prior_config or {}
    prior_secret = prior_config.get("client_secret_encrypted")
    if not prior_secret:
        return None
    before = _oauth_client_binding(prior_config)
    after = _oauth_client_binding(eo)
    changed: list[str] = []
    for field in OAUTH_CLIENT_SECRET_BINDING_FIELDS:
        if before[field] != after[field]:
            changed.append(field)
    if changed:
        # Log nothing read from the configs: they also hold the client secret.
        # The 400 below names the changed fields for the caller.
        logger.info("refused to keep a stored OAuth client secret: the client changed")
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=(
                f"client_secret required: {', '.join(changed)} changed. A stored secret "
                "is kept only while provider, client_id and the authorize and token "
                "URLs are unchanged."
            ),
        )
    return prior_secret


def _apply_client_secret(
    eo: dict,
    provider: str,
    custom_token_auth_style: str | None,
    client_id: str,
    client_secret: str | None,
    prior_config: dict | None,
) -> None:
    """Set ``client_secret_encrypted`` on ``eo`` for a provider with a static client.

    A public client (RFC 7591 token_endpoint_auth_method=none, e.g. a DCR-minted
    MCP client like Datadog's) has no secret by design. Only the ``custom``
    provider can select that style here; a built-in that is NONE-style because
    it mandates DCR never reaches this function. A blank ``client_secret`` keeps
    the secret stored in ``prior_config`` only while the client it belongs to is
    unchanged (``_reusable_prior_secret``).

    Raises:
        HTTPException: 400 when a required client_id or client_secret is missing,
            or when a blank client_secret would keep a stored secret for a
            changed client.
    """
    is_public_client = provider == "custom" and custom_token_auth_style == "none"  # nosec B105 - auth style enum value, not a credential
    if is_public_client:
        if not (client_id or "").strip():
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                detail="client_id required when custom_token_auth_style is 'none'",
            )
        eo["client_secret_encrypted"] = None
        return
    if client_secret:
        eo["client_secret_encrypted"] = encrypt_credential(client_secret)
    else:
        eo["client_secret_encrypted"] = _reusable_prior_secret(prior_config, eo)
    if not eo["client_secret_encrypted"]:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="client_secret required")


def _require_dcr_support(
    provider: str,
    dcr_supported: bool,
) -> None:
    """Refuse a dynamic-client-registration provider where no registration can run.

    The client must come from RFC 7591 registration, which only the per-user
    egress route performs (it needs the server's stored client). Backend-auth
    discovery identities share ``build_oauth_provider_config`` and land here.

    Raises:
        HTTPException: 400 when the caller cannot register a client.
    """
    if not dcr_supported:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=f"provider '{provider}' uses dynamic client registration, which is "
            "supported only for per-user egress (oauth_user)",
        )


def _stored_dcr_client_reusable(
    stored: dict,
    provider: str,
    redirect_uri: str,
    scopes: list[str],
) -> bool:
    """Decide whether the server's stored client_id still fits this config.

    Reuse needs all of: the client was registered for this provider, with this
    callback URL, and for a scope set that covers the requested scopes (an
    authorization server may limit a client to its registered scope, RFC 7591
    section 2). A config saved before the gateway recorded this metadata carries
    only ``client_id``. Its provider check falls back to the config's own
    ``provider`` field, and the unknown callback URL and scopes are not checked,
    so it stays reusable for the same provider.
    """
    if not stored.get("client_id"):
        return False
    if (stored.get("dcr_provider") or stored.get("provider")) != provider:
        return False
    registered_uri = stored.get("dcr_redirect_uri")
    if registered_uri is not None and registered_uri != redirect_uri:
        return False
    registered_scopes = stored.get("dcr_scopes")
    if registered_scopes is not None and not set(scopes) <= set(registered_scopes):
        return False
    return True


def _dcr_client_to_reuse(
    body: EgressConfigRequest,
    stored: dict,
    provider: str,
    redirect_uri: str,
    scopes: list[str],
) -> str | None:
    """Return the client_id to keep, or None when a new client must be registered.

    A ``client_id`` that differs from the stored one is an operator override and is
    used as-is. A blank one, or the stored one sent back (the admin UI echoes it on
    every save), is not an override: the stored client is kept unless ``re_register``
    is set or it no longer fits (see ``_stored_dcr_client_reusable``).

    Raises:
        HTTPException: 400 when ``re_register`` is combined with an override
            ``client_id``.
    """
    if body.client_id and body.client_id != stored.get("client_id"):
        if body.re_register:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                detail="re_register cannot be combined with a client_id that differs "
                "from the stored one",
            )
        return body.client_id
    if body.re_register:
        return None
    if _stored_dcr_client_reusable(stored, provider, redirect_uri, scopes):
        return stored["client_id"]
    return None


async def _fetch_dcr_metadata(
    cfg: OAuthProviderConfig,
    registering: bool,
) -> dict | None:
    """Fetch and check the provider's protected-resource metadata, if it has any.

    The metadata is fatal only when a registration is about to happen, because
    the registration endpoint is discovered from it. When the stored client is
    being kept, a save must not depend on the provider's metadata endpoint, so
    an unreachable or rejected document only skips scope validation. A bad scope
    then still fails, later, at the consent screen.

    Raises:
        HTTPException: 502 when registering and the metadata cannot be used.
    """
    if not cfg.protected_resource_metadata_url:
        return None
    try:
        return await oauth_engine.fetch_protected_resource_metadata(cfg)
    except oauth_engine.OAuthEngineError as exc:
        if registering:
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY,
                detail=f"could not fetch protected-resource metadata: {exc}",
            ) from exc
        logger.warning(
            "egress scope validation skipped for provider %s: protected-resource "
            "metadata unavailable (%s)",
            cfg.name,
            exc,
        )
        return None


def _check_scopes_supported(
    scopes: list[str],
    prm: dict | None,
) -> None:
    """Reject scopes the resource does not advertise, before anything is registered.

    Raises:
        HTTPException: 400 naming the unsupported scopes.
    """
    if prm is None:
        return
    unsupported = oauth_engine.validate_scopes_against_prm(scopes, prm)
    if unsupported:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="requested scopes are not supported by this provider: "
            + ", ".join(sorted(unsupported)),
        )


def _apply_reused_dcr_client(
    eo: dict,
    body: EgressConfigRequest,
    stored: dict,
    client_id: str,
) -> None:
    """Put a kept client on ``eo``, carrying its registration metadata forward."""
    eo["client_id"] = client_id
    if body.client_secret:
        eo["client_secret_encrypted"] = encrypt_credential(body.client_secret)
    else:
        eo["client_secret_encrypted"] = stored.get("client_secret_encrypted")
    if client_id != stored.get("client_id"):
        return
    for key in _DCR_METADATA_KEYS:
        if stored.get(key) is not None:
            eo[key] = stored[key]


async def _register_new_dcr_client(
    cfg: OAuthProviderConfig,
    eo: dict,
    prm: dict | None,
    redirect_uri: str,
) -> None:
    """Register a new client at the provider and record what it was registered for.

    Raises:
        HTTPException: 502 when registration fails.
    """
    scopes = list(eo.get("scopes") or [])
    try:
        client_id, client_secret = await oauth_engine.register_dcr_client(
            cfg=cfg,
            redirect_uri=redirect_uri,
            scopes=scopes,
            prm=prm,
        )
    except oauth_engine.OAuthEngineError as exc:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            detail=f"dynamic client registration failed: {exc}",
        ) from exc
    logger.info(
        "egress DCR: registered a new client for provider %s, redirect %s",
        eo["provider"],
        redact_url(redirect_uri),
    )
    eo["client_id"] = client_id
    eo["client_secret_encrypted"] = encrypt_credential(client_secret) if client_secret else None
    eo["dcr_provider"] = eo["provider"]
    eo["dcr_redirect_uri"] = redirect_uri
    eo["dcr_scopes"] = scopes


def _finalize_dcr_secret(
    cfg: OAuthProviderConfig,
    eo: dict,
) -> None:
    """Drop the secret of a public DCR client; require one for a confidential client.

    A NONE-style client authenticates with PKCE alone, so it keeps no secret even
    though some authorization servers (Atlassian's among them) return one anyway:
    persisting a credential the token leg never reads is needless exposure.

    Raises:
        HTTPException: 502 when a confidential client has no secret.
    """
    if cfg.token_endpoint_auth_style == TokenEndpointAuthStyle.NONE:
        eo["client_secret_encrypted"] = None
    elif not eo.get("client_secret_encrypted"):
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            detail="DCR returned no client_secret for a confidential client",
        )


async def _register_or_reuse_dcr_client(
    cfg: OAuthProviderConfig,
    eo: dict,
    body: EgressConfigRequest,
    server: dict,
) -> None:
    """Complete ``eo`` with a client for a ``requires_dcr`` provider, in place.

    The provider mandates RFC 7591 DCR, so there is no valid static operator app:
    the gateway registers its own client here, at config time, and persists the
    client_id on the server entry (one client per server, shared by all users;
    only the vaulted token is per-user). The stored client is kept while it still
    fits the provider, callback URL and scopes, so a plain re-save does not churn
    registrations. Scopes are validated before any registration, so a bad config
    never leaves an orphaned client at the authorization server.

    Raises:
        HTTPException: 400 for an invalid request or unsupported scopes, 502 when
            the provider's metadata or registration endpoint fails.
    """
    stored = server.get("egress_oauth") or {}
    redirect_uri = _callback_url()
    scopes = list(eo.get("scopes") or [])
    reuse_cid = _dcr_client_to_reuse(body, stored, eo["provider"], redirect_uri, scopes)
    prm = await _fetch_dcr_metadata(cfg, registering=reuse_cid is None)
    _check_scopes_supported(scopes, prm)
    if reuse_cid:
        _apply_reused_dcr_client(eo, body, stored, reuse_cid)
    else:
        await _register_new_dcr_client(cfg, eo, prm, redirect_uri)
    _finalize_dcr_secret(cfg, eo)


def build_oauth_provider_config(
    *,
    provider: str,
    client_id: str,
    client_secret: str | None,
    scopes: list[str],
    custom_authorize_url: str | None = None,
    custom_token_url: str | None = None,
    custom_scope_separator: str | None = None,
    custom_token_auth_style: str | None = None,
    custom_resource: str | None = None,
    expected_issuer: str | None = None,
    prior_config: dict | None = None,
    dcr_supported: bool = False,
) -> dict:
    """Validate and build a provider OAuth config (the ``EgressOAuthConfig`` shape)
    with the client_secret encrypted. Shared by per-user egress (``oauth_user``)
    and backend-auth discovery so the SSRF/validation stays in one place.

    Raises ``HTTPException(400)`` on invalid input. ``client_secret`` blank keeps
    the secret stored in ``prior_config`` only while provider, client_id and the
    resolved authorize and token URLs are unchanged (edit); a custom public
    client carries no secret. A
    ``requires_dcr`` provider is refused unless ``dcr_supported``; the caller then
    completes the client with ``_register_or_reuse_dcr_client``.
    """
    if provider not in list_provider_names():
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=f"unknown provider; valid: {list_provider_names()}",
        )
    eo: dict = {
        "provider": provider,
        "client_id": client_id,
        "scopes": scopes,
        "custom_authorize_url": custom_authorize_url,
        "custom_token_url": custom_token_url,
        "custom_scope_separator": custom_scope_separator,
        "custom_token_auth_style": custom_token_auth_style,
        "custom_resource": custom_resource,
        "expected_issuer": _validated_expected_issuer(expected_issuer),
    }
    if provider == "custom":
        _validate_custom_provider_urls(custom_authorize_url, custom_token_url, custom_resource)
    try:
        cfg = resolve_provider(eo)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    _apply_provider_scopes(cfg, eo)
    if cfg.requires_dcr:
        _require_dcr_support(provider, dcr_supported)
        return eo
    _apply_client_secret(
        eo, provider, custom_token_auth_style, client_id, client_secret, prior_config
    )
    return eo


def provider_requires_dcr(
    provider: str,
) -> bool:
    """Return whether a built-in provider gets its client from dynamic registration.

    An unknown or ``custom`` provider returns False, so the caller's normal
    validation (``build_oauth_provider_config``) still reports it.
    """
    cfg = PROVIDER_REGISTRY.get(provider)
    return bool(cfg and cfg.requires_dcr)


def build_discovery_dcr_config(
    *,
    server: dict,
    provider: str,
    scopes: list[str],
    expected_issuer: str | None = None,
) -> dict:
    """Build a discovery-identity OAuth config that reuses the server's egress client.

    A dynamic-client-registration provider (``atlassian-rovo``) has no client an
    operator can type in, and only the per-user egress save registers one. The
    discovery consent returns through the same egress callback URL, so the client
    egress registered fits it as long as it was registered for this provider and
    for scopes that cover the requested ones. That is the check egress applies
    before reusing its own client.

    Args:
        server: The stored server document, including ``egress_oauth``.
        provider: The provider requested for discovery.
        scopes: The requested discovery scopes; empty means the provider defaults.
        expected_issuer: Optional issuer pin, validated as for egress.

    Returns:
        The discovery ``oauth`` config, carrying the egress ``client_id`` and no secret.

    Raises:
        HTTPException: 400 when the server has no fitting egress client yet.
    """
    egress = server.get("egress_oauth") or {}
    if server.get("egress_auth_mode") != "oauth_user" or not egress.get("client_id"):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=f"provider '{provider}' uses dynamic client registration. Save this "
            f"server's per-user egress configuration with provider '{provider}' first, "
            "so the gateway registers a client that discovery can reuse",
        )
    eo = build_oauth_provider_config(
        provider=provider,
        client_id=egress["client_id"],
        client_secret=None,
        scopes=scopes,
        expected_issuer=expected_issuer,
        dcr_supported=True,
    )
    if not _stored_dcr_client_reusable(egress, provider, _callback_url(), eo["scopes"]):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="the server's egress client was registered for another provider, "
            "callback URL or a narrower scope set. Save the egress configuration "
            f"with provider '{provider}' and these scopes first",
        )
    for key in ("dcr_provider", "dcr_redirect_uri", "dcr_scopes"):
        eo[key] = egress.get(key)
    logger.info(
        "discovery identity reuses the egress DCR client for provider %s on %s",
        provider,
        server.get("path"),
    )
    return eo


@router.post("/servers/{server_path:path}/egress-auth")
async def configure_egress_auth(
    request: Request,
    server_path: str,
    body: EgressConfigRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Configure (or disable) per-user egress OAuth on a server. Admin only.

    The client_secret is Fernet-encrypted and never returned. Returns the
    callback URL the operator must register in the provider's OAuth app.
    """
    _feature_enabled_or_404()
    _require_admin(user_context)

    if not server_path.startswith("/"):
        server_path = "/" + server_path

    server = await server_service.get_server_info(server_path, include_credentials=True)
    if not server:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="server not found")
    if managed_openapi_slug(server):
        # The OpenAPI MCP server service sets this server's egress mode from its
        # targets' credential modes (issue #2022); a manual change would break it.
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail="egress auth for an OpenAPI MCP server is set per target with credential_mode",
        )

    if body.egress_auth_mode == "none":
        server["egress_auth_mode"] = "none"
        server["egress_oauth"] = None
    elif body.egress_auth_mode == "oauth_user":
        eo = build_oauth_provider_config(
            provider=body.egress_provider,
            client_id=body.client_id,
            client_secret=body.client_secret,
            scopes=body.scopes,
            custom_authorize_url=body.custom_authorize_url,
            custom_token_url=body.custom_token_url,
            custom_scope_separator=body.custom_scope_separator,
            custom_token_auth_style=body.custom_token_auth_style,
            custom_resource=body.custom_resource,
            expected_issuer=body.expected_issuer,
            prior_config=server.get("egress_oauth"),
            dcr_supported=True,
        )
        cfg = resolve_provider(eo)
        if cfg.requires_dcr:
            await _register_or_reuse_dcr_client(cfg, eo, body, server)
        server["egress_auth_mode"] = "oauth_user"
        server["egress_oauth"] = eo
    elif body.egress_auth_mode == "obo_exchange":
        target = (body.target_audience or "").strip()
        # Enforce the always-on obo target-audience/scope floor on the live write
        # path (the ServerInfo model validator is never instantiated in prod, so
        # this is the only enforcement point). Fail closed: any malformed,
        # gateway-own, first-party, or scope-mismatched audience is rejected
        # before it can be persisted and later vended to the exchange engine.
        try:
            _validate_obo_egress_config(target, body.scopes)
        except ValueError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        # Same-IdP exchange: no per-server provider/client_id/secret. Only the
        # target audience and (optional) audience-scoped scopes are stored.
        server["egress_auth_mode"] = "obo_exchange"
        server["egress_oauth"] = {
            "target_audience": target,
            "scopes": body.scopes,
        }
    elif body.egress_auth_mode == "pat":
        # pat needs only a provider slug as the vault-namespace/display key. No
        # SSRF check, no client_secret, no resolve_provider (there is no OAuth
        # endpoint). The provider is slug-constrained because it becomes a
        # vault-key segment.
        provider = (body.egress_provider or "").strip()
        if not _PAT_PROVIDER_RE.fullmatch(provider):
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                detail="pat mode requires a provider slug matching ^[a-z0-9_-]{1,64}$ "
                "(namespace/display key)",
            )
        # The PAT inject header is NOT configured here: it is inherited from the
        # server's Backend Authentication (auth_scheme/auth_header_name) at vend
        # time (see _derive_pat_inject_header), since it is the same upstream.
        server["egress_auth_mode"] = "pat"
        server["egress_oauth"] = {"provider": provider, "scopes": body.scopes or []}
    else:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="invalid egress_auth_mode")

    if body.list_tools_before_consent and server["egress_auth_mode"] not in (
        LIST_BEFORE_CONSENT_MODES
    ):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail="list_tools_before_consent requires egress_auth_mode oauth_user or pat",
        )
    server["egress_list_tools_before_consent"] = body.list_tools_before_consent
    logger.info(
        "egress config: %s list_tools_before_consent=%s",
        server_path,
        body.list_tools_before_consent,
    )

    if not await server_service.update_server(
        server_path, server, updated_fields=list(_EGRESS_CONFIG_FIELDS)
    ):
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail="update failed")
    return _egress_config_view(server)


@router.get("/servers/{server_path:path}/egress-auth")
async def get_egress_auth_config(
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """Read a server's egress config (secret stripped). Admin only."""
    _feature_enabled_or_404()
    _require_admin(user_context)
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    server = await server_service.get_server_info(server_path, include_credentials=False)
    if not server:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="server not found")
    return _egress_config_view(server)


class EgressPatSetRequest(BaseModel):
    """Body for PUT /servers/{path}/egress-pat. Write-only secret.

    There is intentionally NO ``expires_at`` field and NO "never" option: the
    caller states a duration (``ttl_value`` + ``ttl_unit``) and the gateway
    computes the absolute ``expires_at``.
    """

    secret: str  # the PAT / API key; required, non-empty
    ttl_value: int  # REQUIRED positive integer validity amount
    ttl_unit: str  # REQUIRED: "minutes" | "hours" | "days"
    sub: str | None = None  # admin-only: submit on another user's behalf
    # admin-only, REQUIRED with sub: the target's ingress auth method (the vault
    # partition the target vends from, e.g. oauth2). Ignored for self-submit.
    auth_method: str | None = None


def _pat_status_view(
    server_path: str,
    token: StoredToken | None,
) -> dict:
    """Presence-only status for a stored PAT (the secret is NEVER included).

    Args:
        server_path: The slash-prefixed server path.
        token: The stored entry, or None on a miss.

    Returns:
        ``configured``/``expires_at``/``expired`` only. ``expired`` is computed
        from ``expires_at`` vs now so the UI can prompt a re-submit before a tool
        call fails.
    """
    if token is None:
        return {"path": server_path, "configured": False, "expires_at": None, "expired": False}
    expired = bool(token.expires_at) and EgressAuthService._is_expired(token.expires_at)
    return {
        "path": server_path,
        "configured": True,
        "expires_at": token.expires_at,
        "expired": expired,
    }


async def _resolve_pat_server(
    server_path: str,
) -> tuple[str, dict]:
    """Fetch a server and confirm it is configured for ``pat``.

    Args:
        server_path: The (possibly slash-less) server path.

    Returns:
        A tuple of the normalized ``server_path`` and the server dict.

    Raises:
        HTTPException: 404 if the server does not exist; 409 if it is not in
            ``pat`` mode.
    """
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    server = await server_service.get_server_info(server_path, include_credentials=True)
    if not server:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="server not found")
    if server.get("egress_auth_mode") != "pat" or not server.get("egress_oauth"):
        raise HTTPException(status.HTTP_409_CONFLICT, detail="server is not configured for pat")
    if managed_openapi_slug(server):
        # One key per target, bound to the target's base URL (issue #2022).
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            detail="this is an OpenAPI MCP server: submit a key per target at "
            "/api/openapi-servers/{slug}/targets/{name}/my-credential",
        )
    return server_path, server


@router.put("/servers/{server_path:path}/egress-pat")
async def set_egress_pat(
    request: Request,
    server_path: str,
    body: EgressPatSetRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Submit (or replace) the caller's per-user PAT for a ``pat`` server.

    The PAT is write-only: it is stored, never returned. ``sub`` comes from the
    verified ingress identity; only an admin may override it via ``body.sub``.
    A mandatory, bounded lifetime (``ttl_value`` + ``ttl_unit``, capped at
    ``EGRESS_PAT_MAX_TTL_DAYS``, 30 days by default) is enforced here and
    re-checked at vend.
    """
    _feature_enabled_or_404()
    if not body.secret:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="secret is required")
    # sub override is admin-only (403 for a non-admin, 400 if it omits the target
    # auth_method); self-submit derives the principal from the verified identity.
    principal = _resolve_target_principal(body.sub, body.auth_method, user_context)
    try:
        ttl_seconds = _resolve_pat_ttl_seconds(body.ttl_value, body.ttl_unit)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    server_path, server = await _resolve_pat_server(server_path)

    # The resolved principal is the vault partition (the target's for an
    # on-behalf write); a caller without one can never own a per-user PAT.
    if principal is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="this caller cannot store a per-user PAT"
        )

    provider = server["egress_oauth"]["provider"]
    try:
        destinations = await registered_destinations(server, server_path)
    except ValueError as exc:
        # 503, not 409: a linked version document is missing or has no endpoint,
        # which is a server-side configuration fault the caller cannot resolve by
        # retrying or by changing the request.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="server versions are not available"
        ) from exc
    now = datetime.now(UTC)
    token = StoredToken(
        access_token=body.secret,
        token_type="Bearer",  # nosec B106 - token type label, not a credential
        created_at=now.isoformat(),
        expires_at=(now + timedelta(seconds=ttl_seconds)).isoformat(),
        bound_upstreams=destinations,
    )
    # A PAT is the user's own runtime credential, so it is written to the egress address
    # space. It cannot land on a discovery entry: those have their own addresses.
    try:
        await get_secret_store().put_token(
            principal.auth_method,
            principal.user_id,
            provider,
            server_path,
            token,
            purpose=keys.EGRESS_PURPOSE,
        )
    except SecretStoreError as exc:
        # Fail closed: nothing partially written.
        logger.error("egress pat submit: secret store write failed for %s", server_path)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="secret store unavailable"
        ) from exc
    logger.info(
        "egress pat submit: stored PAT for server=%s provider=%s (expires_at=%s)",
        server_path,
        provider,
        token.expires_at,
    )
    return {
        "path": server_path,
        "configured": True,
        "sub": principal.user_id,
        "updated_at": now.isoformat(),
        "expires_at": token.expires_at,
    }


@router.get("/servers/{server_path:path}/egress-pat")
async def get_egress_pat_status(
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    sub: str | None = None,
    auth_method: str | None = None,
):
    """Report whether the caller has a stored PAT and when it expires.

    Never returns the secret. A non-admin passing ``?sub=`` is rejected 403; an
    admin passing ``?sub=`` must also pass ``?auth_method=`` (the target's).
    """
    _feature_enabled_or_404()
    principal = _resolve_target_principal(sub, auth_method, user_context)
    server_path, server = await _resolve_pat_server(server_path)
    if principal is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="this caller cannot own a per-user PAT"
        )
    provider = server["egress_oauth"]["provider"]
    try:
        token = await get_egress_auth_service().get_pat_status(
            auth_method=principal.auth_method,
            user_id=principal.user_id,
            provider=provider,
            server_path=server_path,
        )
    except SecretStoreError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="secret store unavailable"
        ) from exc
    return _pat_status_view(server_path, token)


@router.delete("/servers/{server_path:path}/egress-pat")
async def delete_egress_pat(
    request: Request,
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    sub: str | None = None,
    auth_method: str | None = None,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Delete the caller's stored PAT. Idempotent.

    An admin may target another user via ``?sub=`` + ``?auth_method=`` (the
    target's ingress auth method); a non-admin passing ``?sub=`` is rejected 403.
    """
    _feature_enabled_or_404()
    principal = _resolve_target_principal(sub, auth_method, user_context)
    server_path, server = await _resolve_pat_server(server_path)
    if principal is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="this caller cannot own a per-user PAT"
        )
    provider = server["egress_oauth"]["provider"]
    try:
        await get_egress_auth_service().delete_pat(
            auth_method=principal.auth_method,
            user_id=principal.user_id,
            provider=provider,
            server_path=server_path,
        )
    except SecretStoreError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="secret store unavailable"
        ) from exc
    return {"path": server_path, "configured": False}


@router.get("/egress-auth/available-servers")
async def list_available_egress_servers(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """List egress-enabled servers the current user can access (for the
    Connected Accounts dropdown).

    Returns servers with ``egress_auth_mode`` in (``oauth_user``, ``pat``) AND a
    valid ``egress_oauth`` config, intersected with the user's accessible
    servers, so a user is never offered a server they cannot reach. A ``pat``
    server is offered so the UI can present a "Submit token" affordance.
    Tokens/secrets are never included -- only path, display name, provider, and
    the egress mode.
    """
    _feature_enabled_or_404()

    # Only per-user principals can connect an account, the same rule the initiate
    # route applies; non-per-user callers (e.g. federation/network-trusted) get an
    # empty list rather than an error.
    if vault_principal(user_context) is None:
        return []

    # "*" in accessible_servers = unrestricted (admin); otherwise the user only
    # sees servers whose path is explicitly granted. accessible_servers stores
    # names WITHOUT a leading slash (e.g. "slack") while server paths carry one
    # (e.g. "/slack"), so compare on the slash-stripped form.
    accessible = user_context.get("accessible_servers") or []
    unrestricted = "*" in accessible
    accessible_norm = {s.lstrip("/") for s in accessible}
    all_servers = await server_service.get_all_servers()
    results: list[dict] = []
    for path, server in all_servers.items():
        mode = server.get("egress_auth_mode")
        if mode not in ("oauth_user", "pat") or not server.get("egress_oauth"):
            continue
        if managed_openapi_slug(server):
            # OpenAPI MCP servers take one key per target through
            # /api/openapi-servers/{slug}/targets/{name}/my-credential (issue #2022).
            continue
        if not unrestricted and str(path).lstrip("/") not in accessible_norm:
            continue
        eo = server.get("egress_oauth") or {}
        results.append(
            {
                "server_path": path,
                "server_name": server.get("server_name") or path,
                "provider": eo.get("provider") or "custom",
                "egress_auth_mode": mode,
                # Server-built gateway front door, using settings.registry_url so
                # the browser never guesses the base URL (correct on all deploy
                # surfaces). Only oauth_user can use /oauth2/egress/connect; a pat
                # server 400s there, so its connect_url is None (the UI routes pat
                # to the Connected Accounts token form instead).
                "connect_url": _build_connect_url(path) if mode == "oauth_user" else None,
            }
        )
    results.sort(key=lambda r: r["server_name"].lower())
    return results


@router.get("/egress/obo-identifier-uris")
async def get_obo_identifier_uris(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """List the Entra Application ID URIs the operator must register.

    Each server that logs the client in at the gateway via a per-server PRM has a
    per-server resource URL -- the value the gateway advertises in its PRM and
    validates as the ingress ``aud``. On Entra this is EVERY server (issue #990),
    plus ``obo_exchange`` / the 3LO ``oauth_user`` ingress leg on any provider,
    and every enabled **virtual** server (its ``/virtual/<id>/mcp`` connection URL
    is an ingress login endpoint exactly like a registered server's).
    With ``PER_SERVER_PRM_ALL_PROVIDERS`` on, every **enabled** server on every
    provider is listed; a disabled server is left out because its per-server PRM
    route 404s (the list comes from the same predicate the route uses, see
    ``server_serves_per_server_prm``). With the setting off, the historical
    gating applies unchanged.
    On Entra, every one of those URLs must be present in the gateway app's
    ``identifierUris`` list. This endpoint returns the exact set so the operator
    can keep Entra in sync as servers are added/removed -- the registry side is
    automatic; only this list is manual.

    NOT gated on egress being enabled: on an Entra ingress-only deployment
    (egress off -- the default) plain servers still need per-server App ID URIs,
    and the operator needs this list to register them. Available whenever a
    per-server PRM is advertised, i.e. on Entra, when egress auth is enabled, or
    when ``PER_SERVER_PRM_ALL_PROVIDERS`` is on; otherwise (lenient IdP + egress
    off, no per-server PRMs) it returns an empty list rather than 404, so the
    caller always gets a definitive answer.

    Admin only. Returns ``{"identifier_uris": [...], "count": N}``.
    """
    _require_admin(user_context)

    from registry.api.wellknown_routes import (
        server_serves_per_server_prm,
        virtual_server_needs_per_server_prm,
    )
    from registry.auth.oauth_metadata import build_per_server_resource_url
    from registry.core.config import settings
    from registry.services.virtual_server_service import get_virtual_server_service

    servers = await server_service.get_all_servers(include_inactive=True)
    uris: list[str] = []
    for path, info in (servers or {}).items():
        if not server_serves_per_server_prm(info):
            continue
        append_mcp = info.get("append_mcp_path") is not False
        uris.append(
            build_per_server_resource_url(settings.registry_url, path, append_mcp=append_mcp)
        )
    # Virtual servers live in their own collection. Only enabled ones have an
    # nginx location (and therefore a 401 to discover from), so a disabled one
    # needs no App ID URI.
    for vs in await get_virtual_server_service().list_virtual_servers():
        if not vs.is_enabled:
            continue
        if not await virtual_server_needs_per_server_prm(vs.backend_paths):
            continue
        uris.append(build_per_server_resource_url(settings.registry_url, vs.path))
    uris = sorted(set(uris))
    return {"identifier_uris": uris, "count": len(uris)}


class InitiateRequest(BaseModel):
    server_path: str


@router.post("/egress-auth/initiate")
async def initiate_consent(
    request: Request,
    body: InitiateRequest,
    response: Response,
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Begin the OAuth consent for the current user; returns the authorize URL.

    Also sets this consent's cookie on the response, so the consent completes
    only in the browser that called this route (the frontend's same-origin XHR
    stores it in that browser). The caller is the request's own browser session
    (``browser_session_context``: the session cookie, never a bearer or an
    internal token), so a bearer caller, which skips CSRF, cannot get a state
    bound to the user plus its matching consent secret. CSRF still applies to
    the browser caller.
    """
    _feature_enabled_or_404()
    server_path = body.server_path
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    server = await server_service.get_server_info(server_path, include_credentials=True)
    if (
        not server
        or server.get("egress_auth_mode") != "oauth_user"
        or not server.get("egress_oauth")
    ):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, detail="server has no per-user egress auth configured"
        )

    # Web-only, enforced: the consent cookie must land in the user's browser.
    user_context = await browser_session_context(request)
    if user_context is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            detail="connecting an account must start from a signed-in browser session",
        )

    # The vault principal (canonical auth_method; the auth-server's egress_user)
    # must match the one the vend reads from the mcp-proxy token so one human maps
    # to one vault bucket regardless of token type / provider. See #933.
    principal = vault_principal(user_context)
    if principal is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN, detail="this caller cannot connect a per-user account"
        )

    binding = new_browser_binding()
    try:
        url = await get_egress_auth_service().build_consent_url(
            auth_method=principal.auth_method,
            user_id=principal.user_id,
            client_id_audit=user_context.get("client_id") or "",
            session_id=user_context.get("session_id") or "",
            server_path=server_path,
            egress_oauth=server["egress_oauth"],
            server=server,
            browser_binding=binding.digest,
        )
    except ValueError as exc:
        # 503, not 409: a linked version document is missing or has no endpoint,
        # which is a server-side configuration fault the caller cannot resolve by
        # retrying or by changing the request.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, detail="server versions are not available"
        ) from exc
    except EgressClientNotRegistered as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except EgressAuthError as exc:
        # build_consent_url now validates the client secret before redirecting, so a
        # server missing it fails here instead of after a pointless round trip to
        # the provider. Same redaction rule as the callback: the exception text can
        # embed SECRET_KEY hints, so log the type and return a fixed message.
        logger.warning(f"egress consent refused server={server_path} type={type(exc).__name__}")
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            detail=(
                "server's egress OAuth configuration is incomplete: the client "
                "secret is missing or unreadable. Set it on the server's egress "
                "auth config and try again."
            ),
        ) from exc
    set_consent_cookie(response, request, binding)
    return {"authorize_url": url}


@router.get("/oauth2/egress/callback")
async def egress_callback(
    request: Request,
    code: str = "",
    state: str = "",
    iss: str = "",
):
    """Provider redirect target. No ingress auth (reached via nginx -> registry,
    no /validate), so the browser's session cookie is resolved here: the token is
    stored only when the browser that started the consent (it holds the consent
    cookie) is authenticated as the principal bound in the signed+encrypted
    state. Verifies state (single-use + TTL + browser binding + account-swap),
    exchanges the code, and stores the token.

    The state is decoded once, here, and its single-use nonce is consumed once,
    right after, by ``EgressAuthService.begin_callback``: before the ``code``
    check and before any other refusal, so every exit after it has already
    burned the state (a provider error such as ``?error=access_denied`` sends
    only the state). Every response after the decode expires that consent's
    cookie. When the replay store cannot burn the state, or the callback raises
    an error it does not handle, the response is a 503 that still expires the
    cookie: without its cookie the state fails the browser binding, so nobody
    can complete it.

    ``iss`` is the RFC 9207 issuer the provider names in its reply. It is checked
    against the ``expected_issuer`` snapshot in the state when one is configured."""
    if not state:
        return HTMLResponse("<h3>Connection failed: missing code/state.</h3>", status_code=400)

    # Feature gate applies to BOTH purposes. Discovery borrows a vaulted per-user
    # token, so EGRESS_AUTH_ENABLED is a hard requirement for it too; exempting it
    # here previously let a discovery consent write into the egress vault on a
    # deployment whose vend path was switched off. It runs before the decode so
    # that every exit after the decode is one that expires the consent cookie.
    _feature_enabled_or_404()

    # The provider+server are bound in the signed state; the server's egress
    # config (client_id/secret for the code exchange) is resolved from the state's
    # server_path. The only decode of this state.
    try:
        st = decode_state(state)
    except InvalidState:
        return HTMLResponse("<h3>Connection failed: invalid state.</h3>", status_code=400)

    try:
        try:
            await get_egress_auth_service().begin_callback(st)
        except EgressAuthError as exc:
            # Replayed, expired, or not a consent state: nothing to complete.
            logger.warning(f"egress callback refused the state type={type(exc).__name__}")
            response = _callback_no_code() if not code else _callback_not_completed()
        else:
            # The provider declined or failed (the user cancelled, for example)
            # when there is no code; the state is already burned.
            response = (
                await _complete_callback(request, code, st, iss or None)
                if code
                else _callback_no_code()
            )
    except ReplayGuardUnavailable as exc:
        # begin_callback runs before any code exchange or vault write, so neither
        # happened. The message names only the database error type, never the
        # nonce.
        logger.error(
            "egress callback refused server=%s purpose=%s code_present=%s: %s",
            st.server_path,
            st.purpose,
            bool(code),
            exc,
        )
        response = _callback_temporarily_unavailable()
    except Exception as exc:
        # Anything else (an unhandled error from session resolution, the server
        # lookup, or the service) would otherwise escape as a 500 that keeps the
        # consent cookie, and with it a state the browser binding still accepts.
        response = _refuse_after_unexpected_error(st, bool(code), exc)
    clear_consent_cookie(response, request, st.browser_binding)
    return response


async def _complete_callback(
    request: Request,
    code: str,
    st: OAuthState,
    response_issuer: str | None,
) -> HTMLResponse:
    """Run the callback checks for a consumed consent state and store the token.

    The caller has already consumed the state's nonce (``begin_callback``), so
    every refusal here only returns its page.

    Args:
        request: The callback request; carries the session and consent cookies.
        code: The provider's authorization code.
        st: The decoded consent state.
        response_issuer: The RFC 9207 ``iss`` the provider sent, or None.

    Returns:
        The page to show: connected, or why the connection was not saved.
    """
    server = await server_service.get_server_info(st.server_path, include_credentials=True)
    if not server:
        return _callback_server_not_configured()
    # Resolve the code-exchange config from the state-bound purpose: discovery
    # uses the server's own backend-auth oauth config, egress uses egress_oauth.
    if st.purpose == "discovery":
        oauth_cfg = (server.get("oauth_discovery") or {}).get("oauth")
    else:
        oauth_cfg = server.get("egress_oauth")
    if not oauth_cfg:
        return _callback_server_not_configured()
    # Account-swap guard: the browser completing the provider redirect must be
    # live as the principal bound in the state. Fail closed with no session or an
    # unresolvable one: otherwise a consent link minted by one user and opened in
    # another (unauthenticated) browser stores the second browser's upstream
    # token in the first user's bucket. The browser's session comes from its
    # session cookie only (browser_session_context); a session cookie sent more
    # than once is refused like a missing one: another host under the parent
    # domain can add the second, and the browser's order of the two is that
    # host's to choose. Compare on the vault principal so the guard matches the
    # principal the consent state was bound to at initiate.
    ctx = await browser_session_context(request)
    principal = vault_principal(ctx) if ctx is not None else None
    if principal is None:
        return _callback_sign_in_required()

    try:
        conn = await get_egress_auth_service().handle_callback(
            code=code,
            state=st,
            egress_oauth=oauth_cfg,
            principal=principal,
            browser_secret=read_browser_secret(request, st.browser_binding),
            response_issuer=response_issuer,
        )
    except ConsentStartedInAnotherBrowser:
        # Not a configuration fault: the browser holds no cookie for this consent.
        # Either the link was carried to another browser, or someone else started
        # the consent and is trying to land their provider account in this user's
        # vault.
        logger.warning("egress callback refused: consent completed outside its starting browser")
        return _callback_other_browser()
    except EgressAuthError as exc:
        # Detail to server logs only. Do NOT reflect the exception text into the
        # browser response: EgressAuthError messages embed internal state (e.g.
        # decryption / SECRET_KEY hints, wrapped upstream errors) -- a
        # stack-trace/internal-detail exposure. Show a generic message.
        logger.warning(f"egress callback failed type={type(exc).__name__}")
        return _callback_not_completed()
    except SecretStoreError as exc:
        # The code exchange SUCCEEDED but persisting the token to the secret store
        # (Vault/OpenBao) failed — the store already retried transient blips (HA
        # leader election / pod restart), so landing here means the write did not
        # persist. Critically, DO NOT fall through to the success page: that would
        # tell the user they are "Connected" while no token was vaulted, leaving
        # them with a silent "0 tools" and no signal to retry. Surface a clear,
        # retryable error instead. Detail to logs only (may wrap internal store
        # addresses). 503 == transient/backing-store issue, please retry.
        logger.error("egress callback: code exchange ok but secret store write failed: %s", exc)
        return HTMLResponse(
            "<h3>Connection not saved.</h3>"
            "<p>We couldn't store your connection because of a temporary storage "
            "issue. Please close this tab and try connecting again in a minute.</p>",
            status_code=503,
        )

    # The egress consent is the web Connected-Accounts / MCP URL-mode elicitation
    # flow: the token is now vaulted, so show the close-tab page and let the user
    # retry their original request. HTML-escape the interpolated values: the
    # server_path is admin-registrant-supplied and validate_server_path blocks
    # nginx metacharacters but not '<'/'>' (a different sink), so escape here to
    # keep a crafted path (e.g. /<svg onload=...>) from executing in the browser.
    return HTMLResponse(
        f"<h3>Connected {escape(conn.provider)} for {escape(conn.server_path)}.</h3>"
        "<p>You can close this tab and retry your request.</p>"
    )


@router.get("/egress-auth/connections")
async def list_connections(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
):
    """List the current user's egress connections (tokens stripped)."""
    _feature_enabled_or_404()
    principal = vault_principal(user_context)
    if principal is None:
        return []
    conns = await get_egress_auth_service().list_connections(
        auth_method=principal.auth_method,
        user_id=principal.user_id,
    )
    return [c.model_dump() for c in conns]


@router.delete("/egress-auth/connections/{provider}/{server_path:path}")
async def disconnect(
    request: Request,
    provider: str,
    server_path: str,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
):
    """Delete the current user's vault entry for (provider, server_path)."""
    _feature_enabled_or_404()
    if not server_path.startswith("/"):
        server_path = "/" + server_path
    # A caller without a per-user principal owns no vault entry, so there is
    # nothing to delete; the answer is the same as for an entry already gone.
    principal = vault_principal(user_context)
    if principal is not None:
        await get_egress_auth_service().disconnect(
            auth_method=principal.auth_method,
            user_id=principal.user_id,
            provider=provider,
            server_path=server_path,
            purpose=keys.EGRESS_PURPOSE,
        )
    return {"status": "revoked"}
