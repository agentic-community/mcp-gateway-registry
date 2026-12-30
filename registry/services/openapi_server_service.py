"""Create, update and delete OpenAPI MCP servers and their REST targets (issue #2022).

The registry database is the only stored state. Every change bumps the
server's generation, pushes the server's full state to the openapi-mcp
container, and refreshes the tool list before the call returns, within
REQUEST_WAIT_BUDGET_SECONDS. When the budget runs out the call reports
``pending`` and the reconciler finishes the work.
"""

import asyncio
import logging
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any

from ..auth.ownership import owner_fields_for_create
from ..core.config import settings
from ..core.nginx_service import PROXY_ROUTE_PREFIXES
from ..repositories.factory import (
    get_openapi_server_repository,
    get_openapi_spec_repository,
)
from ..schemas.openapi_server_models import (
    OpenApiServer,
    OpenApiServerCreateRequest,
    OpenApiServerUpdateRequest,
    OpenApiTarget,
    OpenApiTargetAuthInput,
    OpenApiTargetCreateRequest,
    OpenApiTargetUpdateRequest,
    StoredSpec,
    StoredTargetAuth,
)
from ..utils.credential_encryption import encrypt_credential
from ..utils.url_guard import openapi_mcp_target_url
from . import (
    openapi_mcp_client,
    openapi_spec_checks,
    server_lifecycle,
)
from .openapi_errors import (
    OpenApiServerError,
    conflict,
    container_unavailable,
    not_found,
)
from .openapi_ownership import managed_openapi_slug
from .openapi_server_views import (
    build_hub_state,
    server_incarnation,
)
from .server_service import server_service

logger = logging.getLogger(__name__)

# slug -> generation whose tool refresh has not finished yet (see _sync).
_tool_refresh_owed: dict[str, int] = {}


# Must stay below nginx's 60 s default proxy_read_timeout on /api/.
REQUEST_WAIT_BUDGET_SECONDS: float = 45.0
SAVE_RETRIES: int = 3
SOURCE_API: str = "/api/openapi-servers"
# egress_oauth.provider on the ServerInfo of a server with per-user targets.
OPENAPI_EGRESS_PROVIDER: str = "openapi-mcp"
MAX_SLUG_CHARS: int = 64
# First path segments an OpenAPI MCP server may not take: nginx's proxy
# namespaces, the registry's own routes, and the container's /s/ prefix.
RESERVED_SLUGS: frozenset[str] = frozenset(
    PROXY_ROUTE_PREFIXES
    | {
        "api",
        "static",
        "assets",
        "oauth2",
        "auth",
        "login",
        "logout",
        "health",
        "healthcheck",
        "metrics",
        "well-known",
        "internal",
        "s",
        "mcp",
        "validate",
        "all",
        "docs",
        "openapi",
        "ws",
    }
)


def _slug_from_name(
    name: str,
) -> str:
    """Lowercase, non-alphanumerics to single hyphens, the same rule virtual servers use."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not slug or len(slug) > MAX_SLUG_CHARS:
        raise OpenApiServerError(
            400,
            "invalid_name",
            "the name must contain letters or digits and make a path of at most 64 characters",
        )
    if slug in RESERVED_SLUGS:
        raise OpenApiServerError(
            400, "reserved_name", f"the name makes the path /{slug}, which is reserved"
        )
    return slug


def _actor(
    user_context: dict,
) -> str:
    return str(user_context.get("username") or "unknown")


def _server_info_entry(
    server: OpenApiServer,
) -> dict[str, Any]:
    """The ServerInfo record that routes, scopes and searches this server like any other."""
    return {
        "server_name": server.name,
        "description": server.description,
        "path": server.path,
        "proxy_pass_url": openapi_mcp_target_url(server.slug),
        "transport": "streamable-http",
        "supported_transports": ["streamable-http"],
        "tags": ["openapi", *[t for t in server.tags if t != "openapi"]],
        "visibility": server.visibility,
        "allowed_groups": server.allowed_groups,
        "metadata": {"openapi_server": {"slug": server.slug}},
        "registered_by": server.created_by,
        "owner_id": server.owner_id,
        "owner_provider": server.owner_provider,
        **_egress_fields(server),
    }


def _egress_fields(
    server: OpenApiServer,
) -> dict[str, Any]:
    """Route a server with per-user targets through the auth server's mcp-proxy hop.

    The existing ``pat`` mode routes it there and asks the registry vend for a
    credential; the vend sees ``metadata.openapi_server`` and returns the signed
    per-user envelope instead of a single PAT.
    """
    if any(t.auth.credential_mode == "per_user" for t in server.targets):
        return {"egress_auth_mode": "pat", "egress_oauth": {"provider": OPENAPI_EGRESS_PROVIDER}}
    return {"egress_auth_mode": "none", "egress_oauth": None}


def _require_egress_for(
    auth: OpenApiTargetAuthInput | None,
) -> None:
    """Per-user targets keep each user's key in the egress vault, so they need egress auth on."""
    if auth is not None and auth.credential_mode == "per_user" and not settings.egress_auth_enabled:
        raise OpenApiServerError(
            409,
            "egress_auth_disabled",
            "credential_mode 'per_user' stores each user's key in the egress vault; set "
            "EGRESS_AUTH_ENABLED=true and configure SECRET_STORE_BACKEND first",
        )


async def _write_server_info_fields(
    path: str,
    fields: dict[str, Any],
) -> None:
    """Write only the named ServerInfo fields.

    A full-record write would put back the is_enabled and tool_overrides values
    read a moment earlier, undoing an admin's disable or tool block that landed
    in between. Only the fields this service owns are written.
    """
    saved = await server_service.update_server(path, fields, updated_fields=list(fields))
    if not saved:
        raise OpenApiServerError(
            503,
            "server_sync_failed",
            "the server record could not be updated; retry the request",
        )


async def _sync_server_info(
    server: OpenApiServer,
) -> None:
    """Keep the ServerInfo's egress routing in step with the targets' credential modes."""
    existing = await server_service.get_server_info(server.path) or {}
    wanted = _egress_fields(server)
    if existing.get("egress_auth_mode", "none") == wanted["egress_auth_mode"]:
        return
    await _write_server_info_fields(server.path, wanted)
    await server_lifecycle.flush_nginx()
    logger.info(f"'{server.slug}' egress routing set to {wanted['egress_auth_mode']}")


async def _load_specs(
    servers: list[OpenApiServer],
) -> dict[str, StoredSpec]:
    shas = {t.spec_sha256 for s in servers for t in s.targets}
    return await get_openapi_spec_repository().get_many(shas)


def _count_push(
    result: str,
    trigger: str,
) -> None:
    try:
        from ..observability.meters import openapi_mcp_sync_push_total

        openapi_mcp_sync_push_total.add(1, {"result": result, "trigger": trigger})
    except Exception:  # noqa: BLE001 - metrics are optional
        logger.debug("openapi_mcp push counter unavailable", exc_info=True)


async def push_server(
    server: OpenApiServer,
    trigger: str = "mutation",
) -> dict[str, Any]:
    """Push one server's full state to the container. Returns the container's reply."""
    specs = await _load_specs([server])
    try:
        # Parsing every target's spec (up to OPENAPI_MCP_SPEC_MAX_BYTES each) is
        # CPU-bound, so keep it off the event loop.
        state = await asyncio.to_thread(build_hub_state, server, specs)
        reply = await openapi_mcp_client.put_server(state)
    except OpenApiServerError as e:
        _count_push(e.code, trigger)
        raise
    if reply.get("incarnation") != server_incarnation(server):
        # The container kept a hub from another server with this slug. Report
        # the push as failed so the change shows as pending and is retried.
        _count_push("incarnation_mismatch", trigger)
        logger.error(f"openapi-mcp kept another server's hub for '{server.slug}' after a push")
        raise container_unavailable(f"openapi-mcp did not replace the hub for '{server.slug}'")
    _count_push("ok", trigger)
    return reply


def owed_tool_refreshes() -> dict[str, int]:
    """Servers whose registry tool list may lag their hub: slug to the generation owed."""
    return dict(_tool_refresh_owed)


def settle_tool_refresh(
    slug: str,
    generation: int,
) -> None:
    """Forget an owed refresh once the tools of that generation (or a later one) are in."""
    if _tool_refresh_owed.get(slug, generation + 1) <= generation:
        _tool_refresh_owed.pop(slug, None)


def _target_errors(
    reply: dict[str, Any] | None,
) -> dict[str, str]:
    """Targets the container could not load, from its reply to a push."""
    errors: dict[str, str] = {}
    for name, entry in ((reply or {}).get("targets") or {}).items():
        if isinstance(entry, dict) and entry.get("status") == "error":
            errors[name] = str(entry.get("error") or "unknown error")[:300]
    return errors


async def _sync(
    server: OpenApiServer,
    rescan: bool,
) -> tuple[str, dict[str, str]]:
    """Push, then refresh tools, within the request budget.

    Returns ("applied" or "pending", targets the container could not load).
    The refresh stays owed until it completes, so a push that lands after the
    budget, or a refresh that fails, still gets its tool list refreshed by the
    reconciler; without that, a hub already at the stored generation never
    looks stale again and the registry's tool list stays old.
    """
    _tool_refresh_owed[server.slug] = server.generation
    reply: dict[str, Any] | None = None

    async def _work() -> None:
        nonlocal reply
        reply = await push_server(server)
        await server_lifecycle.refresh_managed_server(server.path, rescan=rescan)

    try:
        await asyncio.wait_for(_work(), timeout=REQUEST_WAIT_BUDGET_SECONDS)
    except TimeoutError:
        logger.warning(
            f"Sync of '{server.slug}' generation {server.generation} passed the budget; reconciler will finish"
        )
        return "pending", _target_errors(reply)
    except OpenApiServerError as e:
        logger.warning(f"Sync of '{server.slug}' failed ({e.code}); reconciler will retry")
        return "pending", _target_errors(reply)
    settle_tool_refresh(server.slug, server.generation)
    errors = _target_errors(reply)
    for name, error in errors.items():
        logger.error(f"openapi-mcp could not load target '{name}' of '{server.slug}': {error}")
    return "applied", errors


async def _push_and_refresh(
    server: OpenApiServer,
    rescan: bool,
) -> str:
    """Push, then refresh tools, within the request budget. Returns applied or pending."""
    status, _errors = await _sync(server, rescan)
    return status


def _with_target_errors(
    warnings: list[str],
    errors: dict[str, str],
) -> list[str]:
    """Add each target the container could not load to the response warnings."""
    extra = [
        f"target '{name}' did not load in openapi-mcp: {error}" for name, error in errors.items()
    ]
    return [*warnings, *extra]


async def _save_with_retry(
    slug: str,
    change: Callable[[OpenApiServer], None],
) -> OpenApiServer:
    """Read, change, bump generation and write, retrying when another writer won."""
    repo = get_openapi_server_repository()
    for _attempt in range(SAVE_RETRIES):
        server = await repo.get(slug)
        if server is None:
            raise not_found(f"OpenAPI MCP server '{slug}'")
        expected = server.generation
        change(server)
        server.generation = expected + 1
        server.updated_at = openapi_spec_checks.now_utc()
        if await repo.replace(server, expected):
            return server
    raise conflict("concurrent_update", f"'{slug}' changed while saving; try again")


async def get_server_or_404(
    slug: str,
) -> OpenApiServer:
    server = await get_openapi_server_repository().get(slug)
    if server is None:
        raise not_found(f"OpenAPI MCP server '{slug}'")
    return server


async def _rollback_create(
    server: OpenApiServer,
    actor: str,
) -> None:
    """Undo a failed create in reverse order. Every step tolerates a missing target."""
    try:
        info = await server_service.get_server_info(server.path)
        # Remove only this server's own record. Another registration can claim
        # the path while the push is in flight, and that one is not ours to remove.
        if info and managed_openapi_slug(info) == server.slug:
            await server_lifecycle.remove_server_everywhere(server.path, info, actor)
        elif info:
            logger.warning(
                f"Rollback of '{server.slug}': {server.path} now belongs to another "
                "registration; leaving it in place"
            )
    except Exception:
        logger.exception(f"Rollback of '{server.slug}': removing the ServerInfo failed")
    try:
        await openapi_mcp_client.delete_server(server.slug)
    except Exception:
        logger.warning(
            f"Rollback of '{server.slug}': deleting the hub failed; the reconciler will remove it"
        )
    try:
        await get_openapi_server_repository().delete(server.slug)
    except Exception:
        logger.exception(f"Rollback of '{server.slug}': deleting the stored record failed")


async def create_server(
    request: OpenApiServerCreateRequest,
    user_context: dict,
    raw_headers: list[tuple[bytes, bytes]],
) -> tuple[OpenApiServer, str]:
    """Create an empty server and its gateway route. Returns the server and its sync status."""
    slug = _slug_from_name(request.name)
    repo = get_openapi_server_repository()
    if await repo.count() >= settings.openapi_mcp_max_servers:
        raise conflict(
            "limit_reached",
            f"OPENAPI_MCP_MAX_SERVERS ({settings.openapi_mcp_max_servers}) reached",
            {"limit": settings.openapi_mcp_max_servers},
        )
    if await server_service.get_server_info(f"/{slug}"):
        raise conflict("duplicate_name", f"a server already uses the path /{slug}")
    now = openapi_spec_checks.now_utc()
    server = OpenApiServer(
        slug=slug,
        name=request.name,
        description=request.description,
        path=f"/{slug}",
        tags=request.tags,
        visibility=request.visibility,
        allowed_groups=request.allowed_groups,
        generation=1,
        created_by=_actor(user_context),
        **owner_fields_for_create(user_context, entity_type="openapi_server", path=f"/{slug}"),
        created_at=now,
        updated_at=now,
    )
    if not await repo.create(server):
        raise conflict("duplicate_name", f"an OpenAPI MCP server already uses the path /{slug}")
    try:
        await push_server(server)
        await server_lifecycle.register_and_enable_managed_server(
            _server_info_entry(server), _actor(user_context), SOURCE_API, raw_headers
        )
    except Exception:
        logger.exception(f"Creating OpenAPI MCP server '{slug}' failed; rolling back")
        await _rollback_create(server, _actor(user_context))
        raise
    logger.info(f"OpenAPI MCP server '{slug}' created by {_actor(user_context)}")
    return server, "applied"


async def update_server(
    slug: str,
    request: OpenApiServerUpdateRequest,
) -> tuple[OpenApiServer, str]:
    """Update description, tags, visibility or groups, on the record and its ServerInfo."""
    updates = request.model_dump(exclude_none=True)

    def _change(server: OpenApiServer) -> None:
        for key, value in updates.items():
            setattr(server, key, value)

    server = await _save_with_retry(slug, _change)
    entry = _server_info_entry(server)
    changed = {name: entry[name] for name in updates}
    if changed:
        await _write_server_info_fields(server.path, changed)
    return server, await _push_and_refresh(server, rescan=False)


async def set_owner_fields(
    slug: str,
    owner_id: str,
    owner_provider: str | None,
    owner_name: str | None = None,
) -> None:
    """Copy an owner set by an admin onto the OpenAPI MCP server record.

    The ServerInfo record is rebuilt from this record, so the owner the admin
    set on the ServerInfo must be stored here too or a later rebuild would
    put the old owner back. Only the owner fields change.

    Args:
        slug: The OpenAPI MCP server's slug.
        owner_id: The new owner account id.
        owner_provider: The login provider of ``owner_id``, display only.
        owner_name: The new owner name, or None to keep ``created_by``.

    Raises:
        OpenApiServerError: 404 when the record is gone, 409 when another
            writer kept winning.
    """

    def _change(server: OpenApiServer) -> None:
        server.owner_id = owner_id
        server.owner_provider = owner_provider
        if owner_name is not None:
            server.created_by = owner_name

    await _save_with_retry(slug, _change)
    logger.info(f"Owner fields of OpenAPI MCP server '{slug}' set by an admin")


async def _delete_unused_specs(
    shas: set[str],
) -> None:
    for sha in shas:
        if await get_openapi_server_repository().count_spec_references(sha) == 0:
            await get_openapi_spec_repository().delete(sha)


async def delete_server(
    slug: str,
    user_context: dict,
) -> None:
    """Delete the hub, the ServerInfo and everything derived from it, the record, and unused specs."""
    server = await get_server_or_404(slug)
    try:
        await openapi_mcp_client.delete_server(slug)
    except OpenApiServerError:
        logger.warning(f"Could not delete hub '{slug}' now; the reconciler will remove it")
    info = await server_service.get_server_info(server.path)
    if info:
        await server_lifecycle.remove_server_everywhere(server.path, info, _actor(user_context))
    await get_openapi_server_repository().delete(slug)
    await _delete_unused_specs({t.spec_sha256 for t in server.targets})
    logger.info(f"OpenAPI MCP server '{slug}' deleted by {_actor(user_context)}")


def _stored_auth(
    auth: OpenApiTargetAuthInput,
) -> StoredTargetAuth:
    """Encrypt the credential for storage. The plaintext goes no further."""
    encrypted = encrypt_credential(auth.credential.get_secret_value()) if auth.credential else None
    return StoredTargetAuth(
        scheme=auth.scheme,
        credential_mode=auth.credential_mode,
        header_name=auth.header_name,
        query_param=auth.query_param,
        username=auth.username,
        credential_encrypted=encrypted,
        credential_updated_at=openapi_spec_checks.now_utc() if encrypted else None,
    )


async def _spec_bytes(
    spec_url: str | None,
    spec_content: str | None,
) -> tuple[bytes, str]:
    """The spec's bytes and content type, fetched from spec_url or taken from an upload."""
    max_bytes = settings.openapi_mcp_spec_max_bytes
    if spec_content is not None:
        return openapi_spec_checks.uploaded_spec_bytes(spec_content, max_bytes), ""
    if spec_url is None:
        raise OpenApiServerError(422, "spec_invalid", "send spec_url or spec_content")
    openapi_spec_checks.validate_target_url(spec_url, "spec_url")
    return await openapi_spec_checks.fetch_spec_bytes(spec_url, max_bytes)


async def _preview_checked(
    spec: dict[str, Any],
    target_name: str,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Dry-run the conversion and enforce the tool count and tool name checks."""
    preview = await openapi_mcp_client.preview(
        {"spec": spec, "target_name": target_name, **options}
    )
    openapi_spec_checks.check_tool_count(
        preview["tools"], preview.get("tags", {}), settings.openapi_mcp_max_tools_per_target
    )
    openapi_spec_checks.check_tool_names(preview["tools"])
    return preview


async def _admit_spec(
    spec_url: str | None,
    spec_content: str | None,
    target_name: str,
    options: dict[str, Any],
) -> tuple[openapi_spec_checks.FetchedSpec, dict[str, Any]]:
    """Fetch or take, parse and preview a spec. Raises on any failure; stores nothing."""
    raw, content_type = await _spec_bytes(spec_url, spec_content)
    fetched = openapi_spec_checks.parse_spec(raw, content_type)
    preview = await _preview_checked(fetched.spec, target_name, options)
    return fetched, preview


async def _store_spec(
    fetched: openapi_spec_checks.FetchedSpec,
) -> None:
    await get_openapi_spec_repository().upsert(
        StoredSpec(
            sha256=fetched.sha256,
            content=fetched.raw.decode("utf-8"),
            size_bytes=len(fetched.raw),
            content_type=fetched.content_type[:100],
            fetched_at=openapi_spec_checks.now_utc(),
        )
    )


def _tool_options(
    source: OpenApiTargetCreateRequest | OpenApiTarget,
) -> dict[str, Any]:
    return {
        "tool_name_overrides": source.tool_name_overrides,
        "description_overrides": source.description_overrides,
        "include_tags": source.include_tags,
        "include_operations": source.include_operations,
        "keep_output_schemas": source.keep_output_schemas,
    }


def _check_target_slot(
    server: OpenApiServer,
    name: str,
) -> None:
    if any(t.name == name for t in server.targets):
        raise conflict("duplicate_name", f"'{server.slug}' already has a target named '{name}'")
    if len(server.targets) >= settings.openapi_mcp_max_targets_per_server:
        raise conflict(
            "limit_reached",
            f"OPENAPI_MCP_MAX_TARGETS_PER_SERVER ({settings.openapi_mcp_max_targets_per_server}) reached",
            {"limit": settings.openapi_mcp_max_targets_per_server},
        )


async def add_target(
    slug: str,
    request: OpenApiTargetCreateRequest,
    user_context: dict,
) -> tuple[OpenApiServer, OpenApiTarget, list[str], str]:
    """Add a REST target. Fails closed: if any check fails, nothing is stored."""
    server = await get_server_or_404(slug)
    _check_target_slot(server, request.name)
    _require_egress_for(request.auth)
    openapi_spec_checks.validate_target_url(str(request.base_url), "base_url")
    openapi_spec_checks.check_credential_transport(
        str(request.base_url), request.auth.scheme if request.auth else "none"
    )
    spec_url = str(request.spec_url) if request.spec_url is not None else None
    fetched, preview = await _admit_spec(
        spec_url, request.spec_content, request.name, _tool_options(request)
    )
    await _store_spec(fetched)
    now = openapi_spec_checks.now_utc()
    target = OpenApiTarget(
        name=request.name,
        description=request.description,
        spec_url=spec_url,
        spec_source="url" if spec_url is not None else "upload",
        spec_sha256=fetched.sha256,
        spec_title=fetched.title,
        spec_version=fetched.version,
        openapi_version=fetched.openapi_version,
        base_url=str(request.base_url).rstrip("/"),
        auth=_stored_auth(request.auth),
        tool_names=preview["tools"],
        created_by=_actor(user_context),
        created_at=now,
        updated_at=now,
        **_tool_options(request),
    )

    def _change(stored: OpenApiServer) -> None:
        _check_target_slot(stored, request.name)
        stored.targets.append(target)

    updated = await _save_with_retry(slug, _change)
    await _sync_server_info(updated)
    logger.info(
        f"Target '{request.name}' ({len(target.tool_names)} tools, spec {fetched.sha256[:12]}) added to '{slug}' by {_actor(user_context)}"
    )
    status, errors = await _sync(updated, rescan=True)
    return updated, target, _with_target_errors(preview.get("warnings", []), errors), status


def get_target_or_404(
    server: OpenApiServer,
    name: str,
) -> OpenApiTarget:
    for target in server.targets:
        if target.name == name:
            return target
    raise not_found(f"target '{name}' on '{server.slug}'")


def _apply_target_update(
    target: OpenApiTarget,
    request: OpenApiTargetUpdateRequest,
) -> None:
    fields = request.model_dump(
        exclude_none=True,
        exclude={"auth", "refresh_spec", "base_url", "spec_url", "spec_content"},
    )
    for key, value in fields.items():
        setattr(target, key, value)
    if request.base_url is not None:
        target.base_url = str(request.base_url).rstrip("/")
    if request.auth is not None:
        target.auth = _stored_auth(request.auth)
    target.updated_at = openapi_spec_checks.now_utc()


def _changes_spec(
    request: OpenApiTargetUpdateRequest,
) -> bool:
    return request.refresh_spec or request.spec_url is not None or request.spec_content is not None


def _apply_spec_source(
    candidate: OpenApiTarget,
    request: OpenApiTargetUpdateRequest,
) -> None:
    """Record where the new spec comes from. Refresh needs a stored URL to fetch from."""
    if request.spec_content is not None:
        candidate.spec_url, candidate.spec_source = None, "upload"
    elif request.spec_url is not None:
        candidate.spec_url, candidate.spec_source = str(request.spec_url), "url"
    elif candidate.spec_url is None:
        raise conflict(
            "spec_url_missing",
            f"target '{candidate.name}' has an uploaded spec, so there is no URL to refresh "
            "from; send the new spec in spec_content, or a spec_url",
        )


async def _preview_stored_spec(
    sha256: str,
    target_name: str,
    options: dict[str, Any],
) -> dict[str, Any]:
    """Re-run the tool checks on the spec already stored, for changes that keep it."""
    spec = (await get_openapi_spec_repository().get_many({sha256})).get(sha256)
    if spec is None:
        raise OpenApiServerError(
            409,
            "spec_missing",
            "the stored spec is missing; send refresh_spec: true or a new spec_content",
        )
    parsed = openapi_spec_checks.parse_spec(spec.content.encode("utf-8"))
    return await _preview_checked(parsed.spec, target_name, options)


def _check_target_unchanged(
    server: OpenApiServer,
    name: str,
    read_at: datetime,
) -> None:
    current = get_target_or_404(server, name)
    if current.updated_at != read_at:
        raise conflict(
            "target_changed",
            f"target '{name}' on '{server.slug}' changed while this update ran; "
            "reload it and try again",
        )


async def update_target(
    slug: str,
    name: str,
    request: OpenApiTargetUpdateRequest,
    user_context: dict,
) -> tuple[OpenApiServer, OpenApiTarget, list[str], str]:
    """Update a target. Re-runs every admission check before anything is stored."""
    server = await get_server_or_404(slug)
    _require_egress_for(request.auth)
    candidate = get_target_or_404(server, name).model_copy(deep=True)
    read_at = candidate.updated_at
    old_sha = candidate.spec_sha256
    _apply_target_update(candidate, request)
    openapi_spec_checks.validate_target_url(candidate.base_url, "base_url")
    openapi_spec_checks.check_credential_transport(candidate.base_url, candidate.auth.scheme)
    if _changes_spec(request):
        _apply_spec_source(candidate, request)
        fetched, preview = await _admit_spec(
            candidate.spec_url, request.spec_content, name, _tool_options(candidate)
        )
        await _store_spec(fetched)
        candidate.spec_sha256, candidate.spec_title = fetched.sha256, fetched.title
        candidate.spec_version, candidate.openapi_version = fetched.version, fetched.openapi_version
    else:
        preview = await _preview_stored_spec(old_sha, name, _tool_options(candidate))
    candidate.tool_names = preview["tools"]

    def _change(stored: OpenApiServer) -> None:
        # candidate was built from the first read. If another request changed
        # or removed the target since, writing it back would silently undo
        # that change (a credential rotation, say), so refuse instead.
        _check_target_unchanged(stored, name, read_at)
        stored.targets = [candidate if t.name == name else t for t in stored.targets]

    updated = await _save_with_retry(slug, _change)
    await _sync_server_info(updated)
    if candidate.spec_sha256 != old_sha:
        await _delete_unused_specs({old_sha})
    logger.info(f"Target '{name}' on '{slug}' updated by {_actor(user_context)}")
    status, errors = await _sync(updated, rescan=True)
    return updated, candidate, _with_target_errors(preview.get("warnings", []), errors), status


async def delete_target(
    slug: str,
    name: str,
    user_context: dict,
) -> str:
    """Remove a target and its tools. Returns the sync status."""
    server = await get_server_or_404(slug)
    target = get_target_or_404(server, name)

    def _change(stored: OpenApiServer) -> None:
        stored.targets = [t for t in stored.targets if t.name != name]

    updated = await _save_with_retry(slug, _change)
    await _sync_server_info(updated)
    await _delete_unused_specs({target.spec_sha256})
    logger.info(f"Target '{name}' removed from '{slug}' by {_actor(user_context)}")
    return await _push_and_refresh(updated, rescan=False)
