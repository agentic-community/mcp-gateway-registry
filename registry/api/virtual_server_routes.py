"""
API routes for virtual MCP server management.

Provides CRUD endpoints for virtual servers that aggregate tools
from multiple backend MCP servers, plus a global tool catalog endpoint.
"""

import logging
import re
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    status,
)
from pydantic import BaseModel

from ..audit.context import set_audit_action
from ..auth.asset_permissions import can_view_all
from ..auth.csrf import verify_csrf_token_flexible
from ..auth.dependencies import nginx_proxied_auth
from ..auth.ownership import owner_fields_for_create
from ..exceptions import (
    VirtualServerAlreadyExistsError,
    VirtualServerNotFoundError,
    VirtualServerServiceError,
    VirtualServerValidationError,
)
from ..schemas.virtual_server_models import (
    CreateVirtualServerRequest,
    ToggleVirtualServerRequest,
    UpdateVirtualServerRequest,
    VirtualServerConfig,
)
from ..services.tool_catalog_service import get_tool_catalog_service
from ..services.virtual_server_service import get_virtual_server_service
from ..services.visibility import user_can_list_virtual_server
from ._rating_rater import rater_for_request

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


router = APIRouter()


def _is_virtual_server_admin(
    user_context: dict,
) -> bool:
    """Return True when the caller may create and edit virtual servers.

    The admin signals ``_require_admin`` accepts: ``is_admin``, or the
    ``mcp-registry-admin`` group or scope. ``can_modify_servers`` is not one.

    Args:
        user_context: Authenticated user context.

    Returns:
        True for a registry administrator.
    """
    groups = user_context.get("groups", [])
    scopes = user_context.get("scopes", [])
    return bool(
        user_context.get("is_admin", False)
        or "mcp-registry-admin" in groups
        or "mcp-registry-admin" in scopes
    )


def _require_admin(
    user_context: dict,
) -> None:
    """Check that the user is an actual registry administrator.

    Virtual server CRUD lets a caller aggregate tools from arbitrary backend
    servers into a single virtual server, which sidesteps per-server
    scope-based access control. That capability must therefore be restricted
    to genuine administrators only.

    A per-server ``*/execute`` scope (surfaced as ``can_modify_servers``) is
    deliberately NOT treated as admin-equivalent here: holding execute on one
    backend must not grant the ability to mint virtual servers that pull in
    other backends. Authorization fails closed -- anything short of an explicit
    admin signal is denied.

    Args:
        user_context: Authenticated user context.

    Raises:
        HTTPException: 403 if the user is not an administrator.
    """
    # Explicit admin group/scope membership is also accepted as an admin
    # signal. can_modify_servers is intentionally excluded.
    if not _is_virtual_server_admin(user_context):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required",
        )


def _user_can_access_virtual_server(
    user_context: dict,
    normalized_path: str,
) -> bool:
    """Check whether the user may view a specific virtual server.

    Mirrors the filter in ``list_virtual_servers`` so the detail / tools /
    rating reads (and the rate write) respect the same scope as the list:
    admins and ``list_virtual_server: ["all"]`` holders see everything;
    otherwise the path must be in the user's ``list_virtual_server`` perms.
    Without this, a user filtered out of the list could still read or rate a
    virtual server by guessing its path.

    Args:
        user_context: Authenticated user context.
        normalized_path: Virtual server path (``/virtual/<slug>``).

    Returns:
        True if the user may access the virtual server.
    """
    return user_can_list_virtual_server(user_context, normalized_path)


def _require_virtual_server_access(
    user_context: dict,
    normalized_path: str,
    *,
    honor_view_all: bool = False,
) -> None:
    """Raise 404 if the user may not access the virtual server.

    ``honor_view_all`` is True only on READ routes (detail, tools, rating): a
    holder of the read-only ``view_all`` permission (issue #2099) passes there.
    It defaults to False so the rate write can never pick up the bypass.

    Uses 404 (not 403) to avoid disclosing the existence of virtual servers
    the caller is not permitted to see, matching the list-filter contract.

    Args:
        user_context: Authenticated user context.
        normalized_path: Virtual server path (``/virtual/<slug>``).

    Raises:
        HTTPException: 404 if access is denied.
    """
    if honor_view_all and can_view_all(user_context):
        return
    if not _user_can_access_virtual_server(user_context, normalized_path):
        logger.warning(
            f"User {user_context.get('username', 'unknown')} denied access to "
            f"virtual server {normalized_path}"
        )
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized_path}",
        )


_VALID_VIRTUAL_PATH_RE = re.compile(r"^/virtual/[a-z0-9]+(-[a-z0-9]+)*$")


def _normalize_virtual_path(
    raw_path: str,
) -> str:
    """Normalize and validate a virtual server path from URL path parameter.

    Rejects paths containing '..', special characters, or anything that
    doesn't match the expected /virtual/<slug> format.

    Args:
        raw_path: Raw path from URL (may not have /virtual/ prefix)

    Returns:
        Normalized path with /virtual/ prefix

    Raises:
        HTTPException: 400 if path contains invalid characters or format
    """
    if ".." in raw_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid virtual server path: path traversal not allowed",
        )

    if raw_path.startswith("/virtual/"):
        normalized = raw_path
    elif raw_path.startswith("virtual/"):
        normalized = f"/{raw_path}"
    else:
        normalized = f"/virtual/{raw_path}"

    if not _VALID_VIRTUAL_PATH_RE.match(normalized):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Invalid virtual server path: must match /virtual/<slug> "
                "where slug is lowercase alphanumeric with hyphens"
            ),
        )

    return normalized


# --- Virtual Server CRUD Endpoints ---
# NOTE: Route order matters! Sub-resource routes (tools, toggle) must be
# declared before the catch-all {vs_path:path} GET route to avoid the
# :path parameter consuming "tools" or "toggle" as part of the path.


@router.get(
    "/virtual-servers",
    response_model=dict,
    summary="List all virtual servers",
)
async def list_virtual_servers(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
) -> dict:
    """List all virtual servers with summary information."""
    service = get_virtual_server_service()
    all_configs = await service.list_virtual_server_configs()

    # Filter based on list_virtual_server permission
    ui_permissions = user_context.get("ui_permissions", {})
    list_virtual_perms = ui_permissions.get("list_virtual_server", [])

    # Admins, view_all holders (issue #2099) and "all" grants see every one.
    if user_context.get("is_admin") or can_view_all(user_context) or "all" in list_virtual_perms:
        filtered_configs = all_configs
    else:
        # Permission values are virtual server paths like "/virtual/my-server"
        normalized_perms = [p.strip("/") for p in list_virtual_perms]
        filtered_configs = [c for c in all_configs if c.path.strip("/") in normalized_perms]

    logger.info(
        f"Returning {len(filtered_configs)} virtual servers for user "
        f"{user_context.get('username', 'unknown')} (filtered from {len(all_configs)} total)"
    )
    # Each summary counts and lists only the mappings the tools route resolves
    # for this caller. Admins manage virtual servers and see every mapping.
    full_access = _is_virtual_server_admin(user_context)
    summaries = [
        await service.summary_for_caller(c, user_context, full_access=full_access)
        for c in filtered_configs
    ]
    return {
        "virtual_servers": [s.model_dump(mode="json") for s in summaries],
        "total_count": len(summaries),
    }


@router.get(
    "/virtual-servers/{vs_path:path}/tools",
    response_model=dict,
    summary="List resolved tools for a virtual server",
)
async def get_virtual_server_tools(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
) -> dict:
    """Get the resolved tool list for a virtual server.

    Returns all tools with their final names, sources, and metadata.
    """
    normalized = _normalize_virtual_path(vs_path)
    _require_virtual_server_access(user_context, normalized, honor_view_all=True)
    service = get_virtual_server_service()

    try:
        tools = await service.resolve_tools(normalized, user_context=user_context)
        return {
            "path": normalized,
            "tools": [t.model_dump(mode="json") for t in tools],
            "total_count": len(tools),
        }
    except VirtualServerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )


# --- Rating Endpoints (must be before catch-all GET) ---


class RatingRequest(BaseModel):
    """Request model for rating a virtual server."""

    rating: int


@router.post(
    "/virtual-servers/{vs_path:path}/rate",
    response_model=dict,
    summary="Rate a virtual server",
)
async def rate_virtual_server(
    http_request: Request,
    rating_request: RatingRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Submit or update a rating for a virtual server.

    Requires authentication. Each user can have one rating per server.
    """
    normalized = _normalize_virtual_path(vs_path)
    _require_virtual_server_access(user_context, normalized)
    rater = rater_for_request(user_context, normalized)

    set_audit_action(
        http_request,
        "rate",
        "virtual_server",
        resource_id=normalized,
        description=f"Rate virtual server with {rating_request.rating} stars",
    )

    service = get_virtual_server_service()

    try:
        result = await service.rate_virtual_server(
            path=normalized,
            rater=rater,
            rating=rating_request.rating,
        )
        return result
    except VirtualServerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@router.get(
    "/virtual-servers/{vs_path:path}/rating",
    response_model=dict,
    summary="Get virtual server rating",
)
async def get_virtual_server_rating(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
) -> dict:
    """Get rating information for a virtual server."""
    normalized = _normalize_virtual_path(vs_path)
    _require_virtual_server_access(user_context, normalized, honor_view_all=True)
    service = get_virtual_server_service()

    try:
        return await service.get_virtual_server_rating(normalized)
    except VirtualServerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )


@router.get(
    "/virtual-servers/{vs_path:path}",
    response_model=VirtualServerConfig,
    summary="Get a virtual server by path",
)
async def get_virtual_server(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
) -> VirtualServerConfig:
    """Get detailed configuration for a virtual server."""
    normalized = _normalize_virtual_path(vs_path)
    _require_virtual_server_access(user_context, normalized, honor_view_all=True)
    service = get_virtual_server_service()
    config = await service.get_virtual_server(normalized)

    if not config:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )

    # Admins manage virtual servers and the edit form saves the mappings back,
    # so they get every mapping. Anyone else sees exactly the mappings the
    # tools route resolves for them.
    if _is_virtual_server_admin(user_context):
        return config
    return await service.config_for_caller(config, user_context)


@router.post(
    "/virtual-servers",
    response_model=VirtualServerConfig,
    status_code=status.HTTP_201_CREATED,
    summary="Create a virtual server",
)
async def create_virtual_server(
    http_request: Request,
    request: CreateVirtualServerRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> VirtualServerConfig:
    """Create a new virtual MCP server.

    Requires administrator privileges.
    """
    _require_admin(user_context)

    set_audit_action(
        http_request,
        "create",
        "virtual_server",
        resource_id=request.server_name,
        description=f"Create virtual server '{request.server_name}'",
    )

    service = get_virtual_server_service()
    created_by = user_context.get("username")

    try:
        config = await service.create_virtual_server(
            request=request,
            created_by=created_by,
            **owner_fields_for_create(
                user_context, entity_type="virtual_server", path=request.server_name
            ),
        )
        logger.info(
            f"Created virtual server '{config.server_name}' at {config.path} by {created_by}"
        )
        return config

    except VirtualServerAlreadyExistsError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        )
    except VirtualServerValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except VirtualServerServiceError as e:
        logger.error(f"Failed to create virtual server: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to create virtual server",
        )


@router.put(
    "/virtual-servers/{vs_path:path}",
    response_model=VirtualServerConfig,
    summary="Update a virtual server",
)
async def update_virtual_server(
    http_request: Request,
    request: UpdateVirtualServerRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> VirtualServerConfig:
    """Update an existing virtual MCP server.

    Requires administrator privileges.
    """
    _require_admin(user_context)
    normalized = _normalize_virtual_path(vs_path)

    set_audit_action(
        http_request,
        "update",
        "virtual_server",
        resource_id=normalized,
        description=f"Update virtual server at {normalized}",
    )

    service = get_virtual_server_service()

    try:
        config = await service.update_virtual_server(
            path=normalized,
            request=request,
        )

        if not config:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Virtual server not found: {normalized}",
            )

        return config

    except VirtualServerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )
    except VirtualServerValidationError as e:
        logger.error(f"Virtual server validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except VirtualServerServiceError as e:
        logger.error(f"Failed to update virtual server: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to update virtual server",
        )


@router.delete(
    "/virtual-servers/{vs_path:path}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a virtual server",
)
async def delete_virtual_server(
    http_request: Request,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> None:
    """Delete a virtual MCP server.

    Requires administrator privileges.
    """
    _require_admin(user_context)
    normalized = _normalize_virtual_path(vs_path)

    set_audit_action(
        http_request,
        "delete",
        "virtual_server",
        resource_id=normalized,
        description=f"Delete virtual server at {normalized}",
    )

    service = get_virtual_server_service()

    try:
        success = await service.delete_virtual_server(normalized)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Virtual server not found: {normalized}",
            )
    except VirtualServerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )


@router.post(
    "/virtual-servers/{vs_path:path}/toggle",
    response_model=dict,
    summary="Toggle virtual server enabled state",
)
async def toggle_virtual_server(
    http_request: Request,
    request: ToggleVirtualServerRequest,
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    vs_path: str = Path(..., description="Virtual server path"),
    _csrf: Annotated[None, Depends(verify_csrf_token_flexible)] = None,
) -> dict:
    """Enable or disable a virtual MCP server.

    Requires administrator privileges.
    Enabling triggers nginx configuration regeneration.
    """
    _require_admin(user_context)
    normalized = _normalize_virtual_path(vs_path)

    set_audit_action(
        http_request,
        "toggle",
        "virtual_server",
        resource_id=normalized,
        description=f"Toggle virtual server to {request.enabled}",
    )

    service = get_virtual_server_service()

    try:
        success = await service.toggle_virtual_server(
            path=normalized,
            enabled=request.enabled,
        )

        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Virtual server not found: {normalized}",
            )

        return {"path": normalized, "is_enabled": request.enabled}

    except VirtualServerNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Virtual server not found: {normalized}",
        )
    except VirtualServerValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


# --- Tool Catalog Endpoint ---


@router.get(
    "/tool-catalog",
    response_model=dict,
    summary="Browse all available tools across servers",
)
async def get_tool_catalog(
    user_context: Annotated[dict, Depends(nginx_proxied_auth)],
    server_path: str | None = Query(
        None,
        description="Filter by server path",
    ),
) -> dict:
    """Get the global tool catalog from all enabled MCP servers.

    Returns tools the authenticated user has access to, filtered by
    their scopes. Includes source server, description, input schema,
    and available versions.
    """
    service = get_tool_catalog_service()
    # The service enforces the canonical scope-based server-access check
    # (user_can_access_server_from_doc) so the catalog only exposes tools
    # from servers this caller may access. Admin / wildcard grants are
    # handled inside that helper, matching /api/servers.
    catalog = await service.get_tool_catalog(
        server_path_filter=server_path,
        user_context=user_context,
    )

    # Group by server for convenience
    servers: dict[str, list[dict]] = {}
    for entry in catalog:
        server_key = entry.server_path
        if server_key not in servers:
            servers[server_key] = []
        servers[server_key].append(entry.model_dump(mode="json"))

    return {
        "tools": [e.model_dump(mode="json") for e in catalog],
        "total_count": len(catalog),
        "server_count": len(servers),
        "by_server": servers,
    }
