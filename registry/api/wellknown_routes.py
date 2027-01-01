import asyncio
import logging
from collections.abc import Iterable

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from ..auth.oauth_metadata import (
    build_canonical_resource_url,
    build_cimd_document,
    build_per_server_resource_url,
    build_resource_documentation_url,
    derive_supported_scopes,
    enforce_https,
    entra_forces_per_server_prm,
    provider_uses_gateway_wide_audience,
)
from ..core.config import settings
from ..repositories.factory import get_registry_card_repository
from ..schemas.registry_card import RegistryCard, RegistryContact
from ..services import ard_service
from ..services.server_service import server_service

logger = logging.getLogger(__name__)

router = APIRouter()

# CIMD (Client ID Metadata Document) publisher, issue #992. Mounted at ROOT
# (not /.well-known): a CIMD is a client-published resource at an operator-
# chosen public path, not a well-known authority document. Rides the public
# catch-all nginx `location /` (no auth_request), so the AS fetches it
# unauthenticated with no dedicated nginx block.
cimd_router = APIRouter()

# Lock to prevent TOCTOU race in registry-card auto-initialization.
_registry_card_init_lock = asyncio.Lock()


# OAuth discovery metadata (RFC 8414 authorization-server and RFC 9728
# protected-resource documents) points clients at the authorization server and
# token endpoint. It must never be served from a shared/intermediary/CDN cache:
# a poisoned cached copy would redirect every client to an attacker-controlled
# authorization server for the cache lifetime. Force "no-store" so only the
# origin ever answers these endpoints (no public/CDN caching, no revalidation
# window).
OAUTH_DISCOVERY_CACHE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "Content-Type": "application/json",
}

# Registered-path prefix that identifies a virtual MCP server. Virtual servers
# live in their own collection, so a PRM lookup for one of these paths must go
# to the virtual-server service rather than the MCP-server repository.
VIRTUAL_PATH_PREFIX: str = "/virtual/"


@router.get("/ai-catalog.json")
async def get_ai_catalog(
    request: Request,
) -> JSONResponse:
    """Public ARD Catalog Publisher manifest (Agentic Resource Discovery v1.0).

    Renders public + enabled MCP servers, A2A agents, and skills as ARD catalog
    entries. No authentication: a `.well-known` document is crawled anonymously.
    See issue #1294.
    """
    if not settings.enable_wellknown_discovery or not settings.ard_catalog_enabled:
        raise HTTPException(status_code=404, detail="ARD catalog is disabled")

    manifest = await ard_service.build_catalog(request)
    payload = manifest.model_dump(by_alias=True, exclude_none=True)
    headers = {
        "Cache-Control": f"public, max-age={settings.wellknown_cache_ttl}",
        "Content-Type": "application/json",
    }
    return JSONResponse(content=payload, headers=headers)


@cimd_router.get("/oauth/client-metadata.json")
async def get_oauth_client_metadata() -> JSONResponse:
    """Publish this registry's CIMD (Client ID Metadata Document) -- issue #992.

    Describes the registry as an OAuth CLIENT so it can authenticate to external
    CIMD-aware IdPs; the document's URL is the registry's client_id. Public,
    unauthenticated, and cacheable (unlike the no-store discovery documents).
    Served only when cimd_publisher_enabled.
    """
    if not settings.cimd_publisher_enabled:
        raise HTTPException(status_code=404, detail="CIMD publisher is disabled")
    # Build first, then gate on the document's OWN client_id rather than
    # recomputing it: the URL we enforce HTTPS on is then provably the URL we
    # publish, and there is one construction site instead of two that could
    # drift. Building the dict has no side effects, so nothing is emitted before
    # the check runs.
    document = build_cimd_document()
    # The client_id URL is sent to external IdPs; require HTTPS in production.
    enforce_https(document["client_id"], https_required=settings.mcp_https_required)
    headers = {
        "Cache-Control": f"public, max-age={settings.cimd_cache_ttl}",
        "Content-Type": "application/json",
    }
    return JSONResponse(content=document, headers=headers)


async def _auto_initialize_registry_card():
    """
    Auto-initialize registry card from config defaults if it doesn't exist.

    Returns the existing or newly created card.  Uses double-checked locking
    to prevent the TOCTOU race where concurrent coroutines within
    the same worker both read None and both write.

    Note: the lock is per-worker (asyncio.Lock is not cross-process). With
    multiple uvicorn workers starting simultaneously, each may attempt one
    write. The underlying ``replace_one(..., upsert=True)`` is idempotent,
    so no data corruption occurs; the lock eliminates redundant writes
    within a single worker's event loop (the common case under load).
    """
    repo = get_registry_card_repository()
    card = await repo.get()
    if card is not None:
        return card

    # Slow path: card missing — serialize initialization under the lock.
    async with _registry_card_init_lock:
        # Re-read under lock; another coroutine may have initialized.
        card = await repo.get()
        if card is not None:
            return card
        # Auto-initialize from config defaults
        import random

        from registry.version import __version__

        logger.info("Registry card not found, auto-initializing from config")

        # Generate random Docker-style registry name if using default
        if settings.registry_name != "AI Registry":
            registry_name = settings.registry_name
        else:
            adjectives = ["brave", "clever", "swift", "bright", "noble", "wise", "bold", "keen"]
            nouns = ["falcon", "dolphin", "tiger", "phoenix", "dragon", "wolf", "eagle", "lion"]
            registry_name = f"{random.choice(adjectives)}-{random.choice(nouns)}-registry"  # nosec B311 - cosmetic display name, not security-sensitive
            logger.info(f"Generated random registry name: {registry_name}")

        # Use organization name from config (defaults to "ACME Inc.")
        organization_name = settings.registry_organization_name
        logger.info(f"Using organization name: {organization_name}")

        # Get full API version from version module (e.g., "1.0.17")
        version_str = __version__
        # Remove 'v' prefix if present (e.g., "v1.0.17" -> "1.0.17")
        if version_str.startswith("v"):
            version_str = version_str[1:]
        # Remove git suffix if present (e.g., "1.0.17-6-gf5c000c3-main" -> "1.0.17")
        version_parts = version_str.split("-")[0]
        federation_api_version = version_parts
        logger.info(
            f"Using federation API version: {federation_api_version} (from app version: {__version__})"
        )

        contact = None
        if settings.registry_contact_email or settings.registry_contact_url:
            contact = RegistryContact(
                email=settings.registry_contact_email,
                url=settings.registry_contact_url,
            )

        # Build OAuth params based on auth provider
        import os

        oauth2_issuer = None
        oauth2_token_endpoint = None

        if settings.auth_provider == "okta":
            okta_domain = os.getenv("OKTA_DOMAIN")
            okta_auth_server_id = os.getenv("OKTA_AUTH_SERVER_ID", "default")
            if okta_domain:
                oauth2_issuer = f"https://{okta_domain}/oauth2/{okta_auth_server_id}"
                oauth2_token_endpoint = (
                    f"https://{okta_domain}/oauth2/{okta_auth_server_id}/v1/token"
                )
        elif settings.auth_provider == "keycloak":
            keycloak_external_url = os.getenv("KEYCLOAK_EXTERNAL_URL", "http://localhost:8080")
            keycloak_realm = os.getenv("KEYCLOAK_REALM", "mcp-gateway")
            oauth2_issuer = f"{keycloak_external_url}/realms/{keycloak_realm}"
            oauth2_token_endpoint = (
                f"{keycloak_external_url}/realms/{keycloak_realm}/protocol/openid-connect/token"
            )
        elif settings.auth_provider == "entra":
            entra_tenant_id = os.getenv("ENTRA_TENANT_ID")
            if entra_tenant_id:
                oauth2_issuer = f"https://login.microsoftonline.com/{entra_tenant_id}/v2.0"
                oauth2_token_endpoint = (
                    f"https://login.microsoftonline.com/{entra_tenant_id}/oauth2/v2.0/token"
                )
        elif settings.auth_provider == "cognito":
            cognito_user_pool_id = os.getenv("COGNITO_USER_POOL_ID")
            cognito_domain = os.getenv("COGNITO_DOMAIN")
            aws_region = os.getenv("AWS_REGION", "us-east-1")
            if cognito_user_pool_id:
                oauth2_issuer = (
                    f"https://cognito-idp.{aws_region}.amazonaws.com/{cognito_user_pool_id}"
                )
            if cognito_domain:
                oauth2_token_endpoint = (
                    f"https://{cognito_domain}.auth.{aws_region}.amazoncognito.com/oauth2/token"
                )

        from registry.schemas.registry_card import RegistryAuthConfig

        auth_config = RegistryAuthConfig(
            oauth2_issuer=oauth2_issuer,
            oauth2_token_endpoint=oauth2_token_endpoint,
        )

        # Don't pass id - let RegistryCard auto-generate UUID via default_factory
        # registry_id was for the old implementation, now we use auto-generated UUIDs
        card = RegistryCard(
            name=registry_name,
            description=settings.registry_description,
            registry_url=settings.registry_url,
            organization_name=organization_name,
            federation_api_version=federation_api_version,
            federation_endpoint=f"{settings.registry_url}/api/v1/federation",
            authentication=auth_config,
            contact=contact,
        )

        # Save the auto-initialized card
        card = await repo.save(card)
        logger.info(f"Auto-initialized registry card: {card.id}")

    return card


@router.get("/registry-card", response_model=RegistryCard)
async def get_well_known_registry_card():
    """
    Get the Registry Card via .well-known discovery endpoint.

    This is the standard discovery endpoint for registry federation.
    Public endpoint - no authentication required.
    """
    card = await _auto_initialize_registry_card()
    return card


def _get_active_auth_provider():
    """Lazy import + factory call so route handlers don't pay the cost at import time."""
    from auth_server.providers.factory import get_auth_provider

    return get_auth_provider()


def server_needs_per_server_prm(egress_auth_mode: str | None) -> bool:
    """Whether a server should advertise a per-server RFC 9728 PRM (vs the global one).

    The per-server PRM exists to satisfy Entra's strict resource/scope alignment
    (the ingress login must target a path-qualified App ID URI, not the bare
    origin). It applies to:

    - ``obo_exchange`` on any provider except the generic ``oidc`` one (the
      same-IdP exchange logs the user in at the gateway against a per-server
      resource; ``oidc`` accepts only the gateway-wide audience, see
      ``provider_uses_gateway_wide_audience``),
    - ``oauth_user`` ONLY on Entra. The 3LO vault's ingress leg is a gateway login
      too, but lenient IdPs (Keycloak/Cognito) accept the gateway-wide root PRM's
      bare origin + OIDC scopes, which is how Keycloak 3LO works today. We must NOT
      route those through the per-server PRM, or we'd change that working path (and
      force an exact connection-URL match they don't need). Only Entra requires it.
    - **every other server (including plain ``none``) ONLY on Entra** (issue #990).
      A plain server has no egress mode, but a spec-compliant coding assistant
      (Claude Code) still does RFC 8707 ingress OAuth against it, and Entra rejects
      the bare-origin resource the gateway-wide PRM advertises (see below). So on
      Entra, plain servers also need the per-server, connection-URL resource.

    On non-Entra IdPs, everything except the two egress modes above uses the
    gateway-wide PRM (unchanged behavior) -- lenient IdPs match the bare origin
    fine. Entra is the only provider that forces a per-server resource for plain
    servers, and the only one that incurs the per-connection-URL App ID URI
    registration cost.

    Opt-in: with ``settings.per_server_prm_all_providers`` True, every
    server is covered regardless of provider and egress mode (checked FIRST,
    before the rules above), so spec-strict clients that require the
    path-suffixed URL find a document on any provider. The 401
    ``resource_metadata`` of EVERY server then points at its per-server
    document, so clients that used to follow the gateway-wide document now
    use the per-server one and send ``resource=<server URL>`` to the IdP. The
    auth server reads the same setting in ``_server_advertises_per_server_prm``
    and then also accepts that server's path-bound per-server audience, so the
    two rules stay in sync whether the IdP honors ``resource`` or ignores it.
    The gateway-wide document is unchanged and stays available. The enabled
    requirement in :func:`server_serves_per_server_prm` applies to every
    registered server while the setting is on, ``obo_exchange`` and Entra
    servers included. With the setting off, the rules above apply unchanged.

    The per-server PRM document's ``scopes_supported`` is likewise provider-
    dependent: Entra advertises ``<resource>/user_impersonation``, every other
    provider advertises ``derive_supported_scopes()`` (see
    ``get_oauth_protected_resource_for_server``).
    """
    # Opt-in first: serve a per-server PRM for every server on every provider.
    # Below this point the historical gating stays exactly as before.
    if settings.per_server_prm_all_providers:
        return True
    if egress_auth_mode == "obo_exchange":
        # The generic oidc provider accepts only the gateway-wide audience, so
        # its obo_exchange servers keep the gateway-wide PRM.
        return not provider_uses_gateway_wide_audience(settings.auth_provider)
    if egress_auth_mode == "oauth_user":
        return entra_forces_per_server_prm(settings.auth_provider)
    # issue #990: on Entra, EVERY server -- including plain
    # (egress_auth_mode none) servers like airegistry-tools -- needs a per-server
    # PRM, because the bare-origin global PRM's resource is unmatchable to an
    # Entra App ID URI (trailing slash) at token exchange (AADSTS9010010). Only
    # the exact per-server connection URL satisfies both Claude (RFC 9728 §3.3)
    # and Entra. Requires each connection URL registered as an identifierUri.
    # Non-Entra IdPs keep the lenient origin-based global PRM (unchanged).
    # `entra_forces_per_server_prm` is the shared source of truth mirrored by the
    # auth-server's `_server_advertises_per_server_prm` (keep the two in sync).
    if entra_forces_per_server_prm(settings.auth_provider):
        return True
    return False


def server_serves_per_server_prm(info: dict | None) -> bool:
    """Whether a registered server's per-server PRM route returns a document.

    Combines :func:`server_needs_per_server_prm` with the enabled requirement
    that applies under the ``PER_SERVER_PRM_ALL_PROVIDERS`` opt-in: a disabled
    server has no nginx location and no 401 to discover the document from, so
    the route 404s for it. With the opt-in off the historical gating applies
    unchanged, disabled servers included.

    The PRM route and ``GET /api/egress/obo-identifier-uris`` both call this, so
    the endpoint lists exactly the servers whose PRM route answers.

    Args:
        info: The stored server document, or None when the path is unknown.

    Returns:
        True when the per-server PRM route serves a document for this server.
    """
    if info is None:
        return False
    if not server_needs_per_server_prm(info.get("egress_auth_mode")):
        return False
    if settings.per_server_prm_all_providers:
        return bool(info.get("is_enabled", False))
    return True


async def virtual_server_needs_per_server_prm(
    backend_paths: Iterable[str],
) -> bool:
    """Whether a virtual server should advertise a per-server RFC 9728 PRM.

    A virtual server has no ``egress_auth_mode`` of its own -- it aggregates
    tools from backing servers -- but its ingress login is a gateway login
    exactly like a registered server's, so it hits the same Entra resource and
    scope alignment constraint. On Entra every server needs the per-server
    resource (issue #990), virtual ones included: otherwise the 401 advertises
    the bare-origin root PRM, whose resource Entra cannot match to an App ID URI
    (AADSTS9010010), and whose OIDC-basics scopes it rejects (AADSTS70011). An
    MCP client can then never complete the login for a ``/virtual/<id>`` path.

    On a lenient IdP the bare origin works, so by default a per-server PRM is
    forced only when a backing server's own egress mode already requires one --
    today ``obo_exchange``, whose ingress token must be audienced per-resource
    on any provider. That keeps Keycloak/Cognito virtual servers on the
    gateway-wide PRM, which is the path that works there (same reasoning as the
    ``oauth_user`` carve-out in :func:`server_needs_per_server_prm`). With
    ``settings.per_server_prm_all_providers`` on, :func:`server_needs_per_server_prm`
    is True for every backing server, so a virtual server gets a per-server PRM
    on every provider as soon as one of its backing servers is registered
    (whether or not that backing server is enabled).

    Args:
        backend_paths: Registered paths of the virtual server's backing servers
            (``tool_mappings[*].backend_server_path``, or the equivalent
            ``backend_paths`` summary field).

    Returns:
        True when the per-server PRM should be served and advertised.

    Raises:
        Exception: A backing-server lookup failure propagates so the caller can
            fail closed rather than silently advertising the wrong resource.
    """
    if entra_forces_per_server_prm(settings.auth_provider):
        return True
    for backend_path in sorted(set(backend_paths)):
        info = await server_service.get_server_info(backend_path)
        if info and server_needs_per_server_prm(info.get("egress_auth_mode")):
            return True
    return False


@router.get("/oauth-protected-resource")
async def get_oauth_protected_resource() -> JSONResponse:
    """
    Return the gateway's RFC 9728 Protected Resource Metadata document.

    This is the entry point for spec-compliant MCP clients (Claude Code,
    Claude.ai connectors, Cursor, etc.) to discover which authorization
    server protects this gateway and which scopes it recognizes.

    Per the MCP 2025-06-18 authorization spec, MCP servers MUST publish
    this document. The `resource` field is the canonical gateway URL, which
    is also the `resource_metadata` URL embedded in WWW-Authenticate 401
    headers (byte-for-byte match required by RFC 9728 §5.1).

    Public endpoint - no authentication required.
    """
    resource = build_canonical_resource_url(settings.registry_url)
    enforce_https(resource, https_required=settings.mcp_https_required)

    try:
        provider = _get_active_auth_provider()
    except Exception as exc:
        logger.exception("Failed to initialize auth provider for PRM document")
        raise HTTPException(
            status_code=500,
            # Public endpoint: do not reflect internal exception detail; logged above.
            detail="Auth provider not configured",
        ) from exc

    try:
        scopes_supported = await derive_supported_scopes()
        document = provider.protected_resource_metadata(
            resource=resource,
            scopes_supported=scopes_supported,
            resource_documentation=build_resource_documentation_url(),
        )
    except NotImplementedError as exc:
        logger.error(
            f"Active auth provider has not implemented authorization_server_metadata(): {exc}"
        )
        raise HTTPException(
            status_code=501,
            detail="OAuth discovery not implemented for the configured auth provider",
        ) from exc
    except Exception as exc:
        logger.exception("Failed to build PRM document")
        raise HTTPException(
            status_code=502,
            detail="Could not build Protected Resource Metadata",
        ) from exc

    return JSONResponse(content=document, headers=OAUTH_DISCOVERY_CACHE_HEADERS)


def _normalize_prm_server_path(server_path: str) -> str:
    """Reduce a path-aware PRM suffix to the registered server path.

    MCP clients doing RFC 9728 path-aware discovery request
    ``/.well-known/oauth-protected-resource/<server>/mcp`` (the connection URL's
    path). Strip a trailing ``/mcp`` transport segment and normalize to the
    leading-slash registered path (e.g. ``obo-echo/mcp`` -> ``/obo-echo``).
    """
    p = "/" + server_path.strip("/")
    if p.endswith("/mcp"):
        p = p[: -len("/mcp")]
    return p or "/"


@router.get("/oauth-protected-resource/{server_path:path}")
async def get_oauth_protected_resource_for_server(
    server_path: str,
) -> JSONResponse:
    """Per-server RFC 9728 PRM (path-aware discovery).

    Spec-compliant MCP clients (Claude Code, etc.) try the path-suffixed
    well-known URL first, derived from the per-server connection URL. We serve a
    document only for servers that need it (see ``server_needs_per_server_prm``):
    ``obo_exchange`` on any provider, ``oauth_user`` on Entra, and -- on Entra --
    **every server including plain ones** (issue #990). Everything else --
    including Keycloak/Cognito/Okta/Auth0 plain and 3LO servers, which work with
    the gateway-wide root PRM -- 404s here so the client falls back to the global
    PRM (unchanged behavior), unless ``PER_SERVER_PRM_ALL_PROVIDERS`` is on.

    A ``/virtual/<id>`` path resolves against the virtual-server collection
    instead, gated by :func:`virtual_server_needs_per_server_prm`. A virtual
    server is an MCP connection endpoint like any other, so without this an
    Entra client could not log in to one at all: it would fall back to the
    bare-origin root PRM that Entra refuses.

    With the ``PER_SERVER_PRM_ALL_PROVIDERS`` setting on, every registered
    server must be ENABLED to get a document, ``obo_exchange`` and Entra
    servers included: a disabled server has no nginx location and no 401 to
    discover from, so it 404s here like a disabled virtual server. With the
    setting off, the historical gating applies and does not look at the
    enabled flag.

    The advertised ``resource`` is the **per-server connection URL** (e.g.
    ``https://gw/github/mcp``). This is the ONLY value that satisfies all three
    constraints simultaneously:
      - RFC 9728 §3.3: the client only accepts a PRM ``resource`` equal to the
        connection URL it is accessing (or the origin); a made-up shared path is
        rejected.
      - RFC 8707 canonicalization: a bare origin gets a trailing ``/`` on the
        wire, which Entra App ID URIs cannot match -- a path-qualified per-server
        URL is sent verbatim.
      - Entra: the sent ``resource`` must equal a registered App ID URI exactly.
    The trade-off (Entra only): each such server's per-server URL must be an App
    ID URI on the gateway app (operator maintains the ``identifierUris`` list;
    see GET /api/egress/obo-identifier-uris for the exact list to register).
    On Entra this applies to EVERY server (issue #990), not just the egress
    modes. The registry side is fully dynamic -- derived from the server entry,
    no per-server env config. Lenient IdPs (Keycloak/Cognito/Okta/Auth0) do not
    hit these constraints; by default their plain servers keep using the
    gateway-wide PRM and this per-server PRM is what makes Entra ingress login
    work. With ``PER_SERVER_PRM_ALL_PROVIDERS`` on, every enabled server gets
    one on every provider.

    ``scopes_supported`` is provider-dependent. On Entra it is the per-resource
    ``<resource>/user_impersonation`` scope (exposed on the gateway app). On every
    other provider it is :func:`derive_supported_scopes`, the same IdP-universal
    list the global PRM advertises (honouring ``MCP_ADVERTISED_SCOPES``), because
    scope-validating IdPs such as Keycloak reject an unknown
    ``<resource>/user_impersonation`` scope at the authorize endpoint with
    ``invalid_scope`` (observed on Keycloak 26.2.0), which would block IDE login to
    ``obo_exchange`` servers before the token exchange is ever reached. The
    ``resource`` stays the per-server connection URL on all providers.
    """
    normalized = _normalize_prm_server_path(server_path)
    # Lookups are inside a guard: a repository/backend error on this
    # UNAUTHENTICATED endpoint must not surface as an unhandled 500 with a
    # traceback. Fail closed to a generic 502 (logged for operators).
    try:
        if normalized.startswith(VIRTUAL_PATH_PREFIX):
            from ..services.virtual_server_service import get_virtual_server_service

            vs_config = await get_virtual_server_service().get_virtual_server(normalized)
            # A disabled virtual server has no nginx location, so there is no 401
            # for a client to discover from; keep it out of discovery entirely.
            needs_prm = (
                vs_config is not None
                and vs_config.is_enabled
                and await virtual_server_needs_per_server_prm(
                    tm.backend_server_path for tm in vs_config.tool_mappings
                )
            )
            # A virtual server's connection URL always carries the /mcp transport
            # segment: virtual_router.lua owns the whole subtree and there is no
            # per-entry append_mcp_path override to honour.
            append_mcp = True
        else:
            info = await server_service.get_server_info(normalized)
            # server_serves_per_server_prm adds the enabled requirement under
            # the all-providers opt-in (a disabled server has no nginx location
            # and so no 401 to discover the document from), matching the
            # virtual branch above. With the opt-in off the historical
            # obo_exchange/Entra gating is unchanged, disabled servers included.
            needs_prm = server_serves_per_server_prm(info)
            append_mcp = info is not None and info.get("append_mcp_path") is not False
    except Exception:
        logger.exception("Per-server PRM: lookup failed for %s", normalized)
        raise HTTPException(
            status_code=502, detail="Could not build Protected Resource Metadata"
        ) from None
    if not needs_prm:
        # No per-server PRM for this path -> client falls back to the global PRM.
        raise HTTPException(status_code=404, detail="no per-server resource metadata")

    # Per-server connection-URL resource: the only value that satisfies the
    # client's RFC 9728 §3.3 match, RFC 8707 canonicalization, and Entra's exact
    # App ID URI match simultaneously (see the docstring).
    resource = build_per_server_resource_url(
        settings.registry_url, normalized, append_mcp=append_mcp
    )
    # Scope shape is IdP-specific. Entra needs the per-resource
    # `<resource>/user_impersonation` scope. Every other IdP (e.g. Keycloak)
    # validates requested scopes against its own registered set and refuses
    # unknown ones with `invalid_scope` (issue #1971), so advertise the same
    # IdP-universal list the global PRM does (honours MCP_ADVERTISED_SCOPES).
    if entra_forces_per_server_prm(settings.auth_provider):
        scopes_supported = [f"{resource}/user_impersonation"]
    else:
        scopes_supported = await derive_supported_scopes()
    enforce_https(resource, https_required=settings.mcp_https_required)

    try:
        provider = _get_active_auth_provider()
        document = provider.protected_resource_metadata(
            resource=resource,
            scopes_supported=scopes_supported,
            resource_documentation=build_resource_documentation_url(),
        )
    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail="OAuth discovery not implemented for the configured auth provider",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to build per-server PRM document")
        raise HTTPException(
            status_code=502,
            # Do not reflect internal exception detail on unauthenticated
            # endpoint; logged above for operators.
            detail="Could not build Protected Resource Metadata",
        ) from exc

    return JSONResponse(content=document, headers=OAUTH_DISCOVERY_CACHE_HEADERS)


@router.get("/oauth-authorization-server")
async def get_oauth_authorization_server() -> JSONResponse:
    """
    Return the configured IdP's RFC 8414 Authorization Server Metadata.

    This is a thin passthrough/normalization of the upstream IdP's metadata
    document, with provider-specific quirks flattened (e.g. Cognito's split
    endpoints rehomed onto the cognito-domain host).

    Public endpoint - no authentication required.
    """
    try:
        provider = _get_active_auth_provider()
    except Exception as exc:
        logger.exception("Failed to initialize auth provider for AS metadata")
        raise HTTPException(
            status_code=500,
            detail="Auth provider not configured",
        ) from exc

    try:
        document = provider.authorization_server_metadata()
    except NotImplementedError as exc:
        logger.error(
            f"Active auth provider has not implemented authorization_server_metadata(): {exc}"
        )
        raise HTTPException(
            status_code=501,
            detail="OAuth discovery not implemented for the configured auth provider",
        ) from exc
    except Exception as exc:
        logger.exception("Failed to fetch authorization server metadata")
        raise HTTPException(
            status_code=502,
            detail="Could not fetch authorization server metadata",
        ) from exc

    return JSONResponse(content=document, headers=OAUTH_DISCOVERY_CACHE_HEADERS)
