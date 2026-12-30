"""Mint and verify short-lived internal JWTs for nginx->backend hops.

The auth-server ``/validate`` endpoint is the only component that holds both the
validated caller identity/scopes and (once nginx forwards ``$backend_url``) the
resolved upstream URL. It mints a short-lived HS256 JWT over those fields, signed
with the shared ``SECRET_KEY`` (the same key/pattern as
``registry/auth/internal.py``). nginx forwards the token to the backend route via
the existing ``auth_request_set`` plumbing. The backend route verifies the token
and treats the claims as the source of truth for identity/scopes/destination,
ignoring inbound ``X-User`` / ``X-Scopes`` / ``X-Upstream-Url`` headers entirely.
"""

import logging
import os
import time

import jwt as pyjwt
from fastapi import HTTPException, Request, status

from registry.auth.resource_binding import MCP_TRANSPORT_SEGMENTS, mcp_proxy_route_binding
from registry.utils.url_guard import decoded_subpath_reject_reason

logger = logging.getLogger(__name__)

# Reuse the existing internal issuer (matches registry/auth/internal.py).
_ISSUER: str = "mcp-auth-server"

# Audience for the /mcp-proxy hop. Distinct from the "mcp-registry" audience used
# by registry/auth/internal.py service-to-service tokens, so one cannot be
# replayed for the other (PyJWT verify_aud rejects audience mismatches).
MCP_PROXY_AUDIENCE: str = "mcp-proxy"
MCP_PROXY_TOKEN_USE: str = "mcp-proxy"

# Audience for the registry /api/ hop. Distinct from both "mcp-proxy" (above) and
# the "mcp-registry" service-to-service audience, so a registry-UI token cannot be
# replayed as an mcp-proxy token, a service token, or vice-versa.
MCP_REGISTRY_UI_AUDIENCE: str = "mcp-registry-ui"
MCP_REGISTRY_UI_TOKEN_USE: str = "mcp-registry-ui"

# Ceiling on every internal token /validate mints. nginx reads the /validate
# response that carries these tokens into the 64 KiB proxy_buffer_size of
# ``location = /validate`` (issue #1939); 40 KiB leaves 20 KiB of
# ``VALIDATE_RESPONSE_HEADER_BUDGET`` for the other auth headers. A bearer's
# inline groups stay under it, because nginx caps one inbound header at 32 KiB
# and re-encoding those groups yields a token near 32 KiB at most. Nothing else
# bounds the groups that come from server-side sources:
# ``REGISTRY_API_KEYS`` entries, the MongoDB ``idp_m2m_clients`` and
# ``idp_user_groups`` enrichment, or a large scope catalog in the scopes claim.
INTERNAL_TOKEN_MAX_BYTES: int = 40 * 1024

# Ceiling on the headers of a whole /validate response, which nginx reads into the
# same 64 KiB buffer; a larger response is an opaque "upstream sent too big header"
# 500 there. Each token is capped above, but X-Scopes and the tokens together could
# still exceed the buffer, so ``server._enforce_validate_header_budget`` checks the
# total. 60 KiB leaves room for the status line and the headers the ASGI server
# adds. The nginx template tests assert every ``location = /validate`` buffer
# exceeds it.
VALIDATE_RESPONSE_HEADER_BUDGET: int = 60 * 1024

# Audience for the generic reverse-proxy hop (/proxy/{entity_type}/{path}), used
# for non-MCP proxied entities (skills, agents, custom). Distinct from every
# audience above so a generic-proxy token can't be replayed at /mcp-proxy (which
# has no tool-list filtering) or the registry API, or vice-versa.
GENERIC_PROXY_AUDIENCE: str = "generic-proxy"
GENERIC_PROXY_TOKEN_USE: str = "generic-proxy"

# TTL is clamped to this floor so a misconfigured TTL of 0/negative cannot
# combine with the leeway into a confusing always-valid window.
_MIN_TTL_SECONDS: int = 5


def _ttl_seconds() -> int:
    raw = os.environ.get("INTERNAL_TOKEN_TTL_SECONDS", "30")
    try:
        candidate = int(raw)
    except ValueError:
        logger.warning(f"Invalid INTERNAL_TOKEN_TTL_SECONDS={raw!r}; using default 30")
        return 30
    if candidate < _MIN_TTL_SECONDS:
        logger.warning(
            f"INTERNAL_TOKEN_TTL_SECONDS={candidate} below floor; clamping to {_MIN_TTL_SECONDS}"
        )
        return _MIN_TTL_SECONDS
    return candidate


def _generic_ttl_seconds() -> int:
    """TTL for the generic-proxy token (GENERIC_PROXY_TOKEN_TTL_SECONDS).

    Falls back to the shared INTERNAL_TOKEN_TTL_SECONDS when unset, so a single
    knob covers both hops unless an operator tunes the generic hop separately.
    Clamped to the same floor as the mcp-proxy TTL.
    """
    raw = os.environ.get("GENERIC_PROXY_TOKEN_TTL_SECONDS")
    if raw is None:
        return _ttl_seconds()
    try:
        candidate = int(raw)
    except ValueError:
        logger.warning(f"Invalid GENERIC_PROXY_TOKEN_TTL_SECONDS={raw!r}; using default 30")
        return 30
    if candidate < _MIN_TTL_SECONDS:
        logger.warning(
            f"GENERIC_PROXY_TOKEN_TTL_SECONDS={candidate} below floor; "
            f"clamping to {_MIN_TTL_SECONDS}"
        )
        return _MIN_TTL_SECONDS
    return candidate


def _leeway_seconds() -> int:
    raw = os.environ.get("INTERNAL_TOKEN_LEEWAY_SECONDS", "5")
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning(f"Invalid INTERNAL_TOKEN_LEEWAY_SECONDS={raw!r}; using default 5")
        return 5


class InternalTokenTooLargeError(RuntimeError):
    """A minted internal token is too large to carry through nginx's /validate buffer.

    Distinct from the ``ValueError`` an empty subject raises: that one means "no
    token for this caller" and /validate still answers 200, while this one is a
    server-side configuration limit that /validate reports as a 500 so it is not
    mistaken for a credential failure.
    """


def _get_secret_key() -> str:
    secret_key = os.environ.get("SECRET_KEY")
    if not secret_key:
        raise ValueError("SECRET_KEY environment variable not set")
    return secret_key


def _mint_internal_token(
    audience: str,
    subject: str,
    scopes: list[str],
    extra_claims: dict | None = None,
    ttl_seconds: int | None = None,
) -> str:
    """Mint a short-lived HS256 internal JWT signed with SECRET_KEY.

    Args:
        audience: The intended verifier (e.g. "mcp-proxy").
        subject: The validated caller identity (becomes ``sub``).
        scopes: The validated entitlements (becomes ``scopes``, a JSON array).
        extra_claims: Audience-specific claims (e.g. ``server``/``upstream_url``).
        ttl_seconds: Explicit TTL; defaults to ``_ttl_seconds()`` (the shared
            INTERNAL_TOKEN_TTL_SECONDS). The generic hop passes its own knob.

    Returns:
        Encoded JWT string.

    Raises:
        ValueError: If ``SECRET_KEY`` is unset or ``subject`` is empty.
        InternalTokenTooLargeError: If the encoded token exceeds
            ``INTERNAL_TOKEN_MAX_BYTES``. An oversized token would overflow nginx's
            /validate header buffer, so refusing here fails closed with a clear log
            line instead of an opaque nginx 500.
    """
    if not subject:
        # An empty subject would mint an anonymous-but-valid token. Refuse, so
        # /validate returns 200 without a token, nginx forwards none, and the
        # backend route rejects (fail-closed) rather than trusting "".
        raise ValueError("Cannot mint internal token with empty subject")
    secret_key = _get_secret_key()
    now = int(time.time())
    base_claims: dict = {
        "iss": _ISSUER,
        "aud": audience,
        "sub": subject,
        "scopes": list(scopes or []),
        "iat": now,
        "exp": now + (ttl_seconds if ttl_seconds is not None else _ttl_seconds()),
    }
    # Merge extra first, THEN base — so a caller's extra_claims can never override
    # a reserved base claim (aud/exp/iss/sub/...). Callers pass server-derived
    # constants today, but this makes the invariant structural, not a convention.
    claims: dict = {**(extra_claims or {}), **base_claims}
    token = pyjwt.encode(claims, secret_key, algorithm="HS256")
    if len(token) > INTERNAL_TOKEN_MAX_BYTES:
        groups = claims.get("groups")
        raise InternalTokenTooLargeError(
            f"{audience} token is {len(token)} bytes ({len(claims['scopes'])} scopes, "
            f"{len(groups) if isinstance(groups, list) else 0} groups), over the "
            f"{INTERNAL_TOKEN_MAX_BYTES}-byte limit; reduce this identity's groups or "
            "scopes (map fewer IdP groups, or trim the REGISTRY_API_KEYS entry)"
        )
    return token


def _decode_internal_token(
    token: str,
    audience: str,
) -> dict:
    """Decode and validate an internal JWT. Raises ``pyjwt`` errors on failure."""
    secret_key = _get_secret_key()
    return pyjwt.decode(
        token,
        secret_key,
        algorithms=["HS256"],
        issuer=_ISSUER,
        audience=audience,
        leeway=_leeway_seconds(),
        options={
            "verify_signature": True,
            "verify_exp": True,
            "verify_iat": True,
            "verify_iss": True,
            "verify_aud": True,
        },
    )


# --------------------------------------------------------------------------- #
# mcp-proxy wrappers (pin audience + required claims)
# --------------------------------------------------------------------------- #


def mint_mcp_proxy_token(
    subject: str,
    scopes: list[str],
    server_name: str,
    upstream_url: str,
    auth_method: str = "",
    egress_user: str = "",
    audit_identity: dict | None = None,
    version_id: str = "",
    virtual_backend: bool = False,
    obo_subject_sha256: str = "",
    connector_url: str = "",
    trace_context: dict | None = None,
) -> str:
    """Mint the per-request /mcp-proxy token in /validate's 200 path.

    ``upstream_url`` is the selected outbound destination. ``server`` is the
    already-resolved registered server path, including any legitimate trailing
    transport-named component (e.g. ``peer/mcp``).

    ``auth_method`` is the CANONICAL egress principal method (see
    ``registry.egress_auth.service.canonical_auth_method``): the per-user
    egress vault keys on it, so it MUST match what the consent/list paths
    resolve for the same user (cookie users are ``oauth2``, never
    ``session_cookie``). It also lets the registry vend endpoint reject
    non-per-user callers.

    ``egress_user`` is the CANONICAL per-user vault id (the OIDC ``sub``; see
    ``_canonical_egress_user``). The egress vend keys the vault on this, so it
    MUST match what the consent-write path resolved for the same human — both
    derive it identically. Empty for non-per-user callers.

    ``audit_identity`` carries the audit identity /validate resolved from the
    VERIFIED token claims (see ``_audit_identity_token_claim``), so the mcp-proxy
    hop can attribute the OBO token-mint audit record without re-deriving
    identity from the raw ingress header it holds -- that header is not
    necessarily the credential /validate authenticated (a cookie-authenticated
    request's bearer header is never validated), so identity read there is
    caller-controlled. Signed here, it is not.

    Omitted from the token when falsy, and that case is REACHABLE, not dead: the
    static-credential /validate branches (federation-static and network-trusted,
    see ``server._attach_mcp_proxy_token`` call sites) authenticate a machine
    credential with no IdP claims and pass no audit identity at all. They must
    not pad the response header nginx copies with an empty claim, and the reader
    (``server._audit_identity_from_token``) already degrades an absent claim to
    the verified ``sub`` principal. Chosen over deleting the guard, which would
    sign ``"audit_identity": null`` on those paths.

    ``obo_subject_sha256`` is the SHA-256 hex digest of the bearer JWT that
    /validate verified with the configured OBO-capable IdP. The mcp-proxy hop
    serves an OBO token from its cache only when the subject token it holds
    hashes to this value: on a cookie-authenticated request /validate never
    verifies the bearer header, and a cache hit skips the IdP exchange that would
    otherwise reject a forged or expired assertion. Omitted when empty (cookie,
    self-signed, static-credential and non-OBO-IdP callers), which disables the
    cache for that request.

    ``connector_url`` is the exact public URL asserted by a current nginx
    location under its connector-binding marker. It is absent for virtual
    backend hops and older templates, which do not rewrite MCP Apps domains.

    ``trace_context`` is the /validate span's trace id, span id and flags (see
    ``observability.mcp_tracing.current_trace_claim``). It is signed so the
    /mcp-proxy hop can add a span link to its /validate span and a client cannot
    forge a link into another trace. It is a correlation aid only: nothing
    authorizes on it, and it is omitted when tracing is off or the token
    predates it (rolling deploy).

    Raises:
        ValueError: The subject is empty or ``SECRET_KEY`` is unset.
        InternalTokenTooLargeError: The minted token exceeds
            ``INTERNAL_TOKEN_MAX_BYTES`` (see ``_mint_internal_token``).
    """
    registered_server = server_name.strip("/")
    if not registered_server:
        raise ValueError("registered server path is required")
    extra_claims: dict = {
        "server": registered_server,
        "upstream_url": upstream_url,
        "version_id": version_id,
        "virtual_backend": virtual_backend,
        "auth_method": auth_method,
        "egress_user": egress_user or "",
        "token_use": MCP_PROXY_TOKEN_USE,
    }
    if audit_identity:
        extra_claims["audit_identity"] = audit_identity
    if obo_subject_sha256:
        extra_claims["obo_subject_sha256"] = obo_subject_sha256
    if connector_url and not virtual_backend:
        extra_claims["connector_url"] = connector_url
    if trace_context:
        extra_claims["trace"] = trace_context
    return _mint_internal_token(
        audience=MCP_PROXY_AUDIENCE,
        subject=subject,
        scopes=scopes,
        extra_claims=extra_claims,
    )


# --------------------------------------------------------------------------- #
# generic-proxy wrappers (pin audience; bind entity_type + FULL registered path)
# --------------------------------------------------------------------------- #


def mint_generic_proxy_token(
    subject: str,
    scopes: list[str],
    entity_type: str,
    registered_path: str,
    upstream_url: str,
    http_method: str,
    streaming: bool = False,
    has_upstream_auth: bool = False,
) -> str:
    """Mint the per-request /proxy/{entity_type}/{path} token in /validate's 200 path.

    Binds BOTH the entity_type AND the FULL registered path as two distinct
    claims (unlike mcp-proxy, which binds only the first path segment): registered
    paths are multi-segment (e.g. ``skills/proxy-demo``), so binding only the
    first segment would let a token for one skill be replayed against a sibling.
    The verifier checks entity_type exactly and requires the route's entity path
    to equal the bound path or be a sub-path UNDER it (no sibling escape).

    ``upstream_url`` is the resolved backend the generic hop forwards to,
    cryptographically pinned so the handler ignores forgeable headers.

    ``http_method`` binds the exact normalized ingress verb so a token minted for
    a safe method cannot be replayed with a state-changing method.

    ``streaming`` binds the entity's proxy_streaming opt-in into the token so the
    hop streams only on the signed claim, never on a forgeable inbound header;
    runtime concurrency, duration, and byte limits bound the stream.

    ``has_upstream_auth`` binds whether the entity has registered upstream auth
    headers, so the hop vends + injects them (from the registry's internal
    endpoint) only on the signed claim.

    Raises:
        ValueError: The subject is empty or ``SECRET_KEY`` is unset.
        InternalTokenTooLargeError: The minted token exceeds
            ``INTERNAL_TOKEN_MAX_BYTES`` (see ``_mint_internal_token``).
    """
    method = http_method.strip().upper()
    if not method:
        raise ValueError("http_method is required for a generic proxy token")

    return _mint_internal_token(
        audience=GENERIC_PROXY_AUDIENCE,
        subject=subject,
        scopes=scopes,
        extra_claims={
            "entity_type": entity_type,
            "server": registered_path,  # FULL registered path, not first-segment
            "upstream_url": upstream_url,
            "method": method,
            "streaming": bool(streaming),
            "has_upstream_auth": bool(has_upstream_auth),
            "token_use": GENERIC_PROXY_TOKEN_USE,
        },
        ttl_seconds=_generic_ttl_seconds(),
    )


# --------------------------------------------------------------------------- #
# registry-UI wrapper (pin audience; thin identity assertion)
# --------------------------------------------------------------------------- #


def mint_registry_ui_token(
    subject: str,
    session_id: str,
    groups: list[str],
    auth_method: str,
    client_id: str,
    egress_user: str = "",
    provider: str = "",
) -> str:
    """Mint the per-request registry /api/ token in /validate's 200 path.

    A thin identity assertion: it binds *who* the caller is, NOT their resolved
    entitlements. The registry derives groups->scopes->permissions server-side
    (mirroring its cookie path), so no scopes are encoded.

    ``session_id`` is the opaque server-side session identifier for browser/
    session-backed callers (the registry resolves live groups via the session
    store); it is empty for bearer/IdP-JWT and static-token callers, which have
    no session row and instead rely on the ``groups`` claim. ``groups`` is the
    fallback for those non-session callers, so the token grows with their group
    count.

    ``egress_user`` is the CANONICAL per-user egress vault id (OIDC ``sub``). The
    registry's consent-write path keys the vault on this; it must match the value
    the vend path reads from the mcp-proxy token so one human maps to one bucket.

    ``provider`` is the login provider that issued the caller's account id
    (``keycloak``, ``entra``, ...), before ``auth_method`` canonicalizes it to
    ``oauth2``. The registry records it beside a new asset's owner id for
    display. Nothing authorizes on it.

    ``_mint_internal_token`` refuses an empty subject (fail-closed): if minting
    raises, /validate attaches no token and the registry rejects the request
    rather than trusting unsigned headers.

    Raises:
        ValueError: The subject is empty.
        InternalTokenTooLargeError: The minted token exceeds
            ``INTERNAL_TOKEN_MAX_BYTES`` (see ``_mint_internal_token``).
    """
    return _mint_internal_token(
        audience=MCP_REGISTRY_UI_AUDIENCE,
        subject=subject,
        scopes=[],
        extra_claims={
            "session_id": session_id or "",
            "groups": list(groups or []),
            "auth_method": auth_method or "",
            "client_id": client_id or "",
            "egress_user": egress_user or "",
            "provider": provider or "",
            "token_use": MCP_REGISTRY_UI_TOKEN_USE,
        },
    )


async def verify_mcp_proxy_token(request: Request) -> None:
    """FastAPI dependency on mcp_proxy.

    Always fail-closed: a request to /mcp-proxy must carry a valid
    /validate-minted ``X-Internal-Token``. On success the verified claims are
    stashed on ``request.state.mcp_proxy_claims`` (the handler reads
    identity/scopes/upstream from there and ignores the forgeable inbound
    ``X-User`` / ``X-Scopes`` / ``X-Upstream-Url`` headers). Any failure --
    missing, tampered, expired, wrong-audience, wrong token_use, missing upstream
    binding, or server-claim/path mismatch -- raises 401 before any outbound call.
    """
    try:
        # Presence check; _decode_internal_token re-reads SECRET_KEY itself.
        _get_secret_key()
    except ValueError:
        logger.error("SECRET_KEY not set, cannot verify mcp-proxy token")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server configuration error",
        )

    token = request.headers.get("X-Internal-Token")
    if not token:
        logger.warning("mcp_proxy: missing X-Internal-Token (rejecting)")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Missing internal proxy token")

    try:
        claims = _decode_internal_token(token, audience=MCP_PROXY_AUDIENCE)
    except pyjwt.ExpiredSignatureError:
        logger.warning("mcp_proxy: expired internal token")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Internal proxy token expired")
    except pyjwt.InvalidTokenError as exc:
        logger.warning(f"mcp_proxy: invalid internal token: {exc}")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid internal proxy token")

    if claims.get("token_use") != MCP_PROXY_TOKEN_USE:
        logger.warning("mcp_proxy: wrong token_use in internal token")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid internal proxy token")
    if not claims.get("upstream_url"):
        logger.warning("mcp_proxy: internal token missing upstream binding")
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail="Internal proxy token missing upstream"
        )

    path_server = (request.path_params.get("server_name") or "").strip("/")
    route_mode = request.headers.get("X-Registered-Route-Mode")
    registered_header = request.headers.get("X-Registered-Server-Path")
    reason = _mcp_proxy_route_mismatch(claims, path_server, route_mode, registered_header)
    if reason:
        # Name the failed check and the route: version skew during a rolling
        # deploy and a forged route look alike from the status code alone.
        logger.warning(
            "mcp_proxy: rejecting proxy route (%s): claim=%r path=%r route_mode=%r "
            "registered_header=%r",
            reason,
            claims.get("server"),
            path_server,
            route_mode,
            registered_header,
        )
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Server claim/path mismatch")

    request.state.mcp_proxy_claims = claims


def _mcp_proxy_route_mismatch(
    claims: dict,
    path_server: str,
    route_mode: str | None,
    registered_header: str | None,
) -> str | None:
    """Why the signed registration does not match the nginx proxy route, or None.

    The signed route mode disambiguates a registered name ending in /mcp from a
    direct transport suffix; the registered name is never stripped again.

    Two pre-upgrade shapes are accepted, both as direct routes, so auth-server
    and nginx can be rolled independently: a token without route-binding claims
    (minted by an older auth-server replica, see ``mcp_proxy_route_binding``) and
    a hop without the nginx-forced registration headers (an older nginx, which
    only ever generated direct locations). A virtual route always requires both
    the claim and the headers.
    """
    registered_server = claims.get("server")
    if not isinstance(registered_server, str) or not registered_server:
        return "missing server claim"
    binding = mcp_proxy_route_binding(claims)
    if binding is None:
        return "malformed or invalid version binding"
    _, virtual_backend = binding
    if route_mode is None and registered_header is None:
        if virtual_backend:
            return "virtual token without nginx registration headers"
    elif route_mode != ("virtual" if virtual_backend else "direct"):
        return "route mode differs from the signed binding"
    elif registered_header != "/" + registered_server:
        return "registered path header differs from the server claim"
    if path_server == registered_server:
        return None
    if (
        virtual_backend
        or path_server.rsplit("/", 1)[-1] not in MCP_TRANSPORT_SEGMENTS
        or path_server.rsplit("/", 1)[0] != registered_server
    ):
        return "proxy path differs from the server claim"
    return None


def _norm_path(value: str) -> str:
    """Normalize a route/claim path for comparison: strip leading/trailing '/'."""
    return (value or "").strip("/")


async def verify_generic_proxy_token(request: Request) -> None:
    """FastAPI dependency on the generic_proxy handler (/proxy/{entity_type}/{path}).

    Fail-closed, mirroring verify_mcp_proxy_token, EXCEPT the traversal guard
    binds the entity_type AND the FULL registered path (both claims set by
    mint_generic_proxy_token), read from the two route params ``entity_type`` and
    ``entity_path``. Rejects (401) unless:
      - a valid, unexpired, GENERIC_PROXY_AUDIENCE / GENERIC_PROXY_TOKEN_USE token;
      - an upstream binding is present;
      - claims["method"] exactly matches the normalized request method;
      - claims["entity_type"] == route entity_type (blocks cross-type replay,
        e.g. a skill token used on an /a2a_agent/ route); AND
      - the route entity_path equals the bound registered path OR is a sub-path
        strictly UNDER it (``<registered>/...``). A sub-resource of the bound
        entity is allowed, a sibling/escape is not; AND
      - the caller's part of the path (after the registered prefix) passes
        ``decoded_subpath_reject_reason``: no ``%`` left after uvicorn's one
        decode (the client encoded twice, e.g. ``%252e%252e`` arriving as
        ``%2e%2e``), no ``.``/``..`` segment in any encoding, no backslash, no
        control character, and no ``?`` or ``#``. The registered prefix itself
        is not checked.
    On success the claims are stashed on ``request.state.generic_proxy_claims``.

    SECURITY ASSUMPTIONS (enforced by nginx, not this function):
    - nginx MUST strip any client-supplied ``X-Internal-Token*`` header and set
      ``X-Internal-Token-Generic`` from the /validate-minted value only. The
      entire fail-closed model collapses if a client can inject this header.
    - the downstream generic handler MUST normalize the post-bound path remainder
      before appending it to the pinned ``upstream_url``. This guard refuses unsafe
      sub-paths, and the handler re-checks them and the final outbound path.
    """
    try:
        _get_secret_key()
    except ValueError:
        logger.error("SECRET_KEY not set, cannot verify generic-proxy token")
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server configuration error",
        )

    token = request.headers.get("X-Internal-Token-Generic")
    if not token:
        logger.warning("generic_proxy: missing X-Internal-Token-Generic (rejecting)")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Missing internal proxy token")

    try:
        claims = _decode_internal_token(token, audience=GENERIC_PROXY_AUDIENCE)
    except pyjwt.ExpiredSignatureError:
        logger.warning("generic_proxy: expired internal token")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Internal proxy token expired")
    except pyjwt.InvalidTokenError as exc:
        logger.warning(f"generic_proxy: invalid internal token: {exc}")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid internal proxy token")

    if claims.get("token_use") != GENERIC_PROXY_TOKEN_USE:
        logger.warning("generic_proxy: wrong token_use in internal token")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid internal proxy token")
    if not claims.get("upstream_url"):
        logger.warning("generic_proxy: internal token missing upstream binding")
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, detail="Internal proxy token missing upstream"
        )

    bound_method = str(claims.get("method") or "").upper()
    request_method = str(request.method or "").upper()
    if not bound_method or not request_method or bound_method != request_method:
        logger.warning(
            "generic_proxy: method claim/request mismatch (claim=%r request=%r)",
            bound_method,
            request_method,
        )
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Method claim/request mismatch")

    # Cross-type replay guard: the bound entity_type must match the route.
    route_entity_type = request.path_params.get("entity_type") or ""
    if claims.get("entity_type") != route_entity_type:
        logger.warning(
            "generic_proxy: entity_type claim/path mismatch "
            f"(claim={claims.get('entity_type')!r} path={route_entity_type!r})"
        )
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Entity-type claim/path mismatch")

    # Path-traversal guard: route path must be the bound registered path, or a
    # sub-path strictly under it. Compared on normalized, segment boundaries so
    # "skills/proxy-demo" does NOT match "skills/proxy-demo-evil".
    bound = _norm_path(claims.get("server", ""))
    route_path = _norm_path(request.path_params.get("entity_path") or "")
    if not bound or not (route_path == bound or route_path.startswith(bound + "/")):
        logger.warning(
            f"generic_proxy: entity path/claim mismatch (claim={bound!r} path={route_path!r})"
        )
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Entity path claim/path mismatch")

    # The prefix check alone would let "<bound>/../x" pass, and a literal ".."
    # check alone would let "<bound>/%2e%2e/x" pass (the client double-encoded it,
    # and a backend that decodes it resolves it as ".."). Check only the caller's
    # part, so a registered path that contains "%" or "." keeps working.
    subpath = route_path[len(bound) + 1 :]
    reason = decoded_subpath_reject_reason(subpath)
    if reason:
        logger.warning(f"generic_proxy: illegal sub-path ({reason}): {subpath[:200]!r}")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Illegal path segment")

    request.state.generic_proxy_claims = claims
