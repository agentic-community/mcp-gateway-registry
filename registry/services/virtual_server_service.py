"""
Service layer for virtual MCP server management.

Handles validation, CRUD operations, tool resolution, and nginx config
regeneration for virtual servers that aggregate tools from multiple backends.
"""

import logging
import re
from dataclasses import (
    dataclass,
    field,
)
from datetime import UTC, datetime
from typing import (
    Any,
    Optional,
)

from ..auth.asset_permissions import can_view_all
from ..auth.ownership import strip_owner_fields
from ..auth.tool_filter import (
    filter_tools_for_user,
    tool_visible_without_audit,
)
from ..core.mcp_apps import is_model_visible
from ..exceptions import (
    VirtualServerNotFoundError,
    VirtualServerValidationError,
)
from ..repositories.factory import (
    get_search_repository,
    get_server_repository,
    get_virtual_server_repository,
)
from ..repositories.interfaces import (
    ServerRepositoryBase,
    VirtualServerRepositoryBase,
)
from ..schemas.virtual_server_models import (
    CreateVirtualServerRequest,
    ResolvedTool,
    ToolMapping,
    UpdateVirtualServerRequest,
    VirtualServerConfig,
    VirtualServerInfo,
)
from ..services.rating_service import (
    Rater,
    calculate_average_rating,
    update_rating_details,
    validate_rating,
)
from ..services.visibility import user_can_access_server_from_doc
from ..utils.path_utils import make_version_id
from ..utils.tool_annotations import stored_tool_annotations
from ..utils.tool_schema import stored_input_schema

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


# Singleton instance
_virtual_server_service: Optional["VirtualServerService"] = None

# Note: the nginx reload lock now lives on the shared NginxConfigService
# singleton (see registry/core/nginx_service.py), so every call site - not
# just virtual servers - can serialize regen+reload through it. See #1044.


def _generate_path_from_name(
    name: str,
) -> str:
    """Generate a virtual server path from a name.

    Converts to lowercase, replaces spaces/special chars with hyphens,
    and prepends /virtual/.

    Args:
        name: Human-readable server name

    Returns:
        Path like /virtual/dev-essentials
    """
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    if not slug:
        slug = "virtual-server"
    return f"/virtual/{slug}"


def _get_unique_backends(
    tool_mappings: list[ToolMapping],
) -> list[str]:
    """Extract unique backend server paths from tool mappings."""
    return list({tm.backend_server_path for tm in tool_mappings})


def _get_effective_tool_name(
    mapping: ToolMapping,
) -> str:
    """Get the effective tool name (alias if set, otherwise original)."""
    return mapping.alias if mapping.alias else mapping.tool_name


def _caller_has_required_scopes(
    user_context: dict,
    required_scopes: list[str],
    honor_view_all: bool = False,
) -> bool:
    """Return True when the caller may see a tool guarded by ``required_scopes``.

    Mirrors the Lua data plane's ``_has_scopes`` drop (``virtual_router.lua``):
    a tool with no required scopes is always visible; otherwise the caller must
    hold every required scope. Admins bypass, matching the admin pass-through in
    the sibling read filters (``filter_tools_for_user`` /
    ``user_can_access_server_from_doc``). Fails closed: a caller with no scopes
    cannot see a scope-guarded tool.

    Args:
        user_context: Authenticated caller's context (``is_admin``, ``scopes``).
        required_scopes: Scopes the tool requires (empty = unguarded).
        honor_view_all: True only on a read projection (list, detail,
            search), where a ``view_all`` holder sees every tool. Never set it
            on a write or on the tools route.

    Returns:
        True if the caller may see the tool.
    """
    if not required_scopes:
        return True
    if user_context.get("is_admin"):
        return True
    if honor_view_all and can_view_all(user_context):
        return True
    user_scopes = set(user_context.get("scopes") or [])
    return all(scope in user_scopes for scope in required_scopes)


def _allowed_tool_names(
    server_name: str,
    server_path: str,
    tool_list: list[dict[str, Any]] | None,
    user_context: dict,
    emit_audit: bool,
) -> set[str]:
    """Return the names of the backend tools the caller's tool scopes allow.

    The tools route records each pruned tool as a tool-filter audit event. A
    read projection (list, detail, search) applies the same rules through
    ``tool_visible_without_audit``, so reading a summary writes no audit event.

    Args:
        server_name: The backend's server name.
        server_path: The backend's registered path.
        tool_list: The backend document's ``tool_list`` (None counts as empty).
        user_context: The authenticated caller.
        emit_audit: True on the tools route, False on a read projection.

    Returns:
        The allowed tool names.
    """
    if emit_audit:
        tool_list = filter_tools_for_user(
            server_name,
            tool_list,
            user_context,
            endpoint="virtual_server_tools",
            server_path=server_path,
        )
    names: set[str] = set()
    for tool in tool_list or []:
        name = tool.get("name") if isinstance(tool, dict) else None
        if not isinstance(name, str) or not name:
            continue
        if emit_audit or tool_visible_without_audit(
            server_name, name, user_context, server_path=server_path
        ):
            names.add(name)
    return names


def _linked_inactive_version_mismatch(
    active: dict,
    inactive: dict,
    server_path: str,
    version: str,
) -> str | None:
    """Name the first linkage property the inactive version fails, or None.

    All nine properties must hold for an inactive version document to belong to
    this active registration. Returning the failed one rather than a bare
    boolean is what makes a rejection diagnosable: the user-visible symptom is a
    virtual tool that silently disappears from the catalogue, and without this
    an operator cannot tell a stale ``other_version_ids`` entry from a version
    document that was never linked.

    Args:
        active: The active server document.
        inactive: The candidate inactive version document.
        server_path: The active server's registered path.
        version: The version label being pinned.

    Returns:
        A short description of the first failed property, or None when the
        version is correctly linked.
    """
    version_id = make_version_id(server_path, version)
    checks: list[tuple[bool, str]] = [
        (active.get("path") == server_path, "active path differs from the requested server path"),
        (inactive.get("path") == version_id, f"version path is not {version_id!r}"),
        (inactive.get("version") == version, f"version label is not {version!r}"),
        (
            inactive.get("active_version_id") == server_path,
            "version does not point back at this active server",
        ),
        (inactive.get("is_active") is False, "version is not marked inactive"),
        (bool(active.get("version_group")), "active server has no version group"),
        (
            inactive.get("version_group") == active.get("version_group"),
            "version group differs from the active server's",
        ),
        (
            isinstance(active.get("other_version_ids"), list),
            "active server's other_version_ids is not a list",
        ),
        (
            version_id in (active.get("other_version_ids") or []),
            f"{version_id!r} is not listed in the active server's other_version_ids",
        ),
    ]
    for ok, reason in checks:
        if not ok:
            return reason
    return None


def _is_linked_inactive_version(
    active: dict,
    inactive: dict,
    server_path: str,
    version: str,
) -> bool:
    """Whether an inactive version belongs to this active registration.

    Logs the failed linkage property at debug level, so a silently dropped
    virtual tool is traceable without changing any caller.
    """
    reason = _linked_inactive_version_mismatch(active, inactive, server_path, version)
    if reason is None:
        return True
    logger.debug(
        "Version %r of %s is not a linked inactive version: %s",
        version,
        server_path,
        reason,
    )
    return False


@dataclass
class _ToolResolutionCache:
    """Repository reads shared by every virtual server one request resolves.

    ``GET /api/virtual-servers`` resolves each listed virtual server, and many
    of them map tools from the same backends. Keeping each backend document
    and blocked-tool set here means each is read once per request rather than
    once per mapping. Create one per request and never keep it longer, so a
    later request sees fresh documents.
    """

    server_docs: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    blocked_tools: dict[str, set[str]] = field(default_factory=dict)


class VirtualServerService:
    """Service for managing virtual MCP server configurations."""

    def __init__(self):
        self._repo: VirtualServerRepositoryBase = get_virtual_server_repository()
        self._server_repo: ServerRepositoryBase = get_server_repository()

    async def list_virtual_servers(self) -> list[VirtualServerInfo]:
        """List all virtual servers with summary information.

        Returns:
            List of VirtualServerInfo summaries
        """
        configs = await self._repo.list_all()
        return [self._config_to_info(c) for c in configs]

    async def list_virtual_server_configs(self) -> list[VirtualServerConfig]:
        """List every virtual server's full configuration, tool mappings included.

        Returns:
            List of VirtualServerConfig
        """
        return await self._repo.list_all()

    async def get_virtual_server(
        self,
        path: str,
    ) -> VirtualServerConfig | None:
        """Get a virtual server by path.

        Args:
            path: Virtual server path

        Returns:
            VirtualServerConfig if found, None otherwise
        """
        return await self._repo.get(path)

    async def create_virtual_server(
        self,
        request: CreateVirtualServerRequest,
        created_by: str | None = None,
        owner_id: str | None = None,
        owner_provider: str | None = None,
    ) -> VirtualServerConfig:
        """Create a new virtual server.

        Validates all backend references and tool mappings before creation.

        Args:
            request: Creation request with server config
            created_by: Username of creator
            owner_id: Creator's identity-provider account id, or None
            owner_provider: Login provider that issued owner_id, display only

        Returns:
            Created VirtualServerConfig

        Raises:
            VirtualServerValidationError: If validation fails
            VirtualServerAlreadyExistsError: If path already exists
        """
        # Generate path from name if not provided
        path = request.path
        if not path:
            path = _generate_path_from_name(request.server_name)

        # Ensure path starts with /virtual/
        if not path.startswith("/virtual/"):
            path = f"/virtual/{path.strip('/')}"

        # Validate tool mappings
        if request.tool_mappings:
            await self._validate_tool_mappings(request.tool_mappings)

        # Validate unique tool names/aliases
        self._validate_unique_tool_names(request.tool_mappings)

        now = datetime.now(UTC)
        config = VirtualServerConfig(
            path=path,
            server_name=request.server_name,
            description=request.description,
            tool_mappings=request.tool_mappings,
            required_scopes=request.required_scopes,
            tool_scope_overrides=request.tool_scope_overrides,
            tags=request.tags,
            supported_transports=request.supported_transports,
            is_enabled=False,
            created_by=created_by,
            owner_id=owner_id,
            owner_provider=owner_provider,
            created_at=now,
            updated_at=now,
        )

        result = await self._repo.create(config)
        logger.info(
            f"Created virtual server '{config.server_name}' at {config.path} "
            f"with {len(config.tool_mappings)} tools"
        )

        await self._trigger_nginx_reload()
        await self._index_for_search(result)
        return result

    async def update_virtual_server(
        self,
        path: str,
        request: UpdateVirtualServerRequest,
    ) -> VirtualServerConfig | None:
        """Update an existing virtual server.

        Args:
            path: Virtual server path
            request: Update request with changed fields

        Returns:
            Updated VirtualServerConfig if found

        Raises:
            VirtualServerNotFoundError: If not found
            VirtualServerValidationError: If validation fails
        """
        existing = await self._repo.get(path)
        if not existing:
            raise VirtualServerNotFoundError(path)

        updates = request.model_dump(exclude_unset=True)

        # Coerce None string fields to empty string to prevent MongoDB
        # from storing null which breaks Pydantic validation on read
        if "description" in updates and updates["description"] is None:
            updates["description"] = ""

        # Validate tool mappings if being updated
        if "tool_mappings" in updates and updates["tool_mappings"]:
            tool_mappings = [ToolMapping(**tm) for tm in updates["tool_mappings"]]
            await self._validate_tool_mappings(tool_mappings)
            self._validate_unique_tool_names(tool_mappings)

        # No update changes who owns the virtual server.
        strip_owner_fields(updates)
        result = await self._repo.update(path, updates)

        if result:
            await self._trigger_nginx_reload()
            await self._index_for_search(result)
            logger.info(f"Updated virtual server: {path}")

        return result

    async def delete_virtual_server(
        self,
        path: str,
    ) -> bool:
        """Delete a virtual server.

        Args:
            path: Virtual server path

        Returns:
            True if deleted

        Raises:
            VirtualServerNotFoundError: If not found
        """
        existing = await self._repo.get(path)
        if not existing:
            raise VirtualServerNotFoundError(path)

        from .search_index_cleanup import remove_from_search_index_with_retry

        if not await remove_from_search_index_with_retry(
            get_search_repository(),
            path,
            entity_type="virtual_server",
        ):
            logger.error(
                "Aborting virtual server delete for %s: search index removal failed",
                path,
            )
            return False

        success = await self._repo.delete(path)

        if success:
            await self._trigger_nginx_reload()
            logger.info(f"Deleted virtual server: {path}")
        return success

    async def toggle_virtual_server(
        self,
        path: str,
        enabled: bool,
    ) -> bool:
        """Toggle virtual server enabled/disabled state.

        Args:
            path: Virtual server path
            enabled: New enabled state

        Returns:
            True if toggled successfully

        Raises:
            VirtualServerNotFoundError: If not found
            VirtualServerValidationError: If enabling with no tool mappings
        """
        existing = await self._repo.get(path)
        if not existing:
            raise VirtualServerNotFoundError(path)

        # Validate before enabling
        if enabled and not existing.tool_mappings:
            raise VirtualServerValidationError("Cannot enable virtual server with no tool mappings")

        if enabled:
            # Re-validate tool mappings before enabling
            await self._validate_tool_mappings(existing.tool_mappings)

        success = await self._repo.set_state(path, enabled)

        if success:
            await self._trigger_nginx_reload()
            # Re-index with new enabled state
            updated = await self._repo.get(path)
            if updated:
                await self._index_for_search(updated)
            logger.info(f"Virtual server {path} {'enabled' if enabled else 'disabled'}")

        return success

    async def visible_mappings(
        self,
        config: VirtualServerConfig,
        user_context: dict | None,
        cache: _ToolResolutionCache | None = None,
    ) -> list[ToolMapping]:
        """Return the tool mappings this caller may see, as the tools route resolves them.

        A mapping is kept only when ``_resolve_tool_list`` resolves it for this
        caller, so every read of a virtual server agrees with its tools route:
        backend server access, tool scopes, required scope overrides, version
        pins, security blocks and app-only tools all apply. This is a read
        projection: it writes no tool-filter audit event, and a ``view_all``
        holder also sees tools guarded by scope overrides.

        Args:
            config: The stored configuration.
            user_context: The authenticated caller, or None (sees nothing).
            cache: Reads shared across one request, or None for a fresh one.

        Returns:
            The visible mappings, in their stored order.
        """
        resolved = await self._resolve_tool_list(
            config, user_context, read_projection=True, cache=cache
        )
        names = {tool.name for tool in resolved}
        return [m for m in config.tool_mappings if _get_effective_tool_name(m) in names]

    async def config_for_caller(
        self,
        config: VirtualServerConfig,
        user_context: dict | None,
    ) -> VirtualServerConfig:
        """Return a virtual server's configuration limited to the caller's mappings.

        A caller who may read the virtual server but not all of its backends or
        tools gets the mappings the tools route resolves for them, and the scope
        overrides of those mappings.

        Args:
            config: The stored configuration.
            user_context: The authenticated caller, or None (sees nothing).

        Returns:
            A copy holding only the mappings, and their scope overrides, the
            tools route resolves for this caller. The input is not modified.
        """
        kept = await self.visible_mappings(config, user_context)
        kept_names = {_get_effective_tool_name(m) for m in kept}
        overrides = [o for o in config.tool_scope_overrides if o.tool_alias in kept_names]
        return config.model_copy(update={"tool_mappings": kept, "tool_scope_overrides": overrides})

    async def summary_for_caller(
        self,
        config: VirtualServerConfig,
        user_context: dict | None,
        *,
        full_access: bool = False,
        cache: _ToolResolutionCache | None = None,
    ) -> VirtualServerInfo:
        """Return a virtual server's summary counting only what the caller may see.

        ``tool_count``, ``backend_count`` and ``backend_paths`` cover only the
        mappings the tools route resolves for this caller, so the summary agrees
        with that route.

        Args:
            config: The stored configuration.
            user_context: The authenticated caller, or None (sees nothing).
            full_access: True for a caller who manages virtual servers; the
                summary then covers every mapping.
            cache: Reads shared across one request, or None for a fresh one.

        Returns:
            The caller's summary.
        """
        if full_access:
            return self._config_to_info(config)
        kept = await self.visible_mappings(config, user_context, cache=cache)
        return self._config_to_info(config.model_copy(update={"tool_mappings": kept}))

    async def summaries_for_caller(
        self,
        configs: list[VirtualServerConfig],
        user_context: dict | None,
        *,
        full_access: bool = False,
    ) -> list[VirtualServerInfo]:
        """Return each virtual server's summary for this caller, as the list route needs.

        Same result as calling :meth:`summary_for_caller` once per config, but
        every call shares one per-request cache, so each backend document and
        blocked-tool set is read once however many mappings name it.

        Args:
            configs: The stored configurations the caller may list.
            user_context: The authenticated caller, or None (sees nothing).
            full_access: True for a caller who manages virtual servers.

        Returns:
            One summary per config, in the same order.
        """
        cache = _ToolResolutionCache()
        summaries: list[VirtualServerInfo] = []
        for config in configs:
            summary = await self.summary_for_caller(
                config, user_context, full_access=full_access, cache=cache
            )
            summaries.append(summary)
        return summaries

    async def resolve_tools(
        self,
        path: str,
        user_context: dict | None = None,
        *,
        read_projection: bool = False,
    ) -> list[ResolvedTool]:
        """Resolve all tools for a virtual server, filtered to the caller.

        Fetches tool metadata from backend servers and applies aliases, version
        pins, and scope overrides, then prunes the result to what ``user_context``
        may see (see :meth:`_resolve_tool_list`).

        Args:
            path: Virtual server path.
            user_context: Authenticated caller's context. When ``None`` the
                caller is treated as unauthenticated and NO tools are returned
                (fail closed).
            read_projection: True for a summary read such as search: no
                tool-filter audit event, and a ``view_all`` holder also sees
                tools guarded by scope overrides. The tools route leaves it
                False.

        Returns:
            List of resolved tools the caller is authorized to see.
        """
        config = await self._repo.get(path)
        if not config:
            raise VirtualServerNotFoundError(path)

        return await self._resolve_tool_list(config, user_context, read_projection=read_projection)

    async def rate_virtual_server(
        self,
        path: str,
        rater: Rater,
        rating: int,
    ) -> dict:
        """Rate a virtual server.

        Args:
            path: Virtual server path
            rater: Who is rating (username, account id and provider)
            rating: Rating value (1-5)

        Returns:
            Dict with average_rating and is_new_rating

        Raises:
            VirtualServerNotFoundError: If virtual server not found
            ValueError: If rating is invalid
        """
        validate_rating(rating)

        config = await self._repo.get(path)
        if not config:
            raise VirtualServerNotFoundError(path)

        rating_details = config.rating_details or []
        updated_details, is_new = update_rating_details(
            rating_details,
            rater,
            rating,
            entity_type="virtual_server",
            path=path,
        )
        average = calculate_average_rating(updated_details)

        success = await self._repo.update_rating(path, average, updated_details)
        if not success:
            raise VirtualServerNotFoundError(path)

        logger.info(
            f"User '{rater.username}' rated virtual server '{path}': {rating} stars "
            f"(new avg: {average:.2f}, new={is_new})"
        )

        return {
            "average_rating": average,
            "is_new_rating": is_new,
            "total_ratings": len(updated_details),
        }

    async def get_virtual_server_rating(
        self,
        path: str,
    ) -> dict:
        """Get rating information for a virtual server.

        Args:
            path: Virtual server path

        Returns:
            Dict with num_stars and rating_details

        Raises:
            VirtualServerNotFoundError: If virtual server not found
        """
        rating_info = await self._repo.get_rating(path)
        if rating_info is None:
            raise VirtualServerNotFoundError(path)

        return rating_info

    async def _validate_tool_mappings(
        self,
        tool_mappings: list[ToolMapping],
    ) -> None:
        """Validate that all tool mappings reference existing backends and tools.

        Args:
            tool_mappings: List of tool mappings to validate

        Raises:
            VirtualServerValidationError: If any validation fails
        """
        errors = []

        for mapping in tool_mappings:
            server_path = mapping.backend_server_path
            server_info = await self._server_repo.get(server_path)
            if not isinstance(server_info, dict) or not server_info:
                errors.append(f"Backend server '{server_path}' does not exist")
                continue

            selected = server_info
            if mapping.backend_version and mapping.backend_version != server_info.get("version"):
                version_id = make_version_id(server_path, mapping.backend_version)
                selected = await self._server_repo.get(version_id)
                if not isinstance(selected, dict) or not _is_linked_inactive_version(
                    server_info, selected, server_path, mapping.backend_version
                ):
                    errors.append(
                        f"Version '{mapping.backend_version}' not found "
                        f"for backend server '{server_path}'"
                    )
                    continue
                # Newly added inactive versions lack discovered tools. A present
                # version list is authoritative, including an empty one.
                if "tool_list" not in selected:
                    selected = server_info

            tool_list = selected.get("tool_list")
            if not isinstance(tool_list, list) or any(
                not isinstance(tool, dict) for tool in tool_list
            ):
                errors.append(f"Invalid tool list for backend server '{server_path}'")
                continue
            tool_names = [tool["name"] for tool in tool_list if isinstance(tool.get("name"), str)]
            if mapping.tool_name not in tool_names:
                errors.append(
                    f"Tool '{mapping.tool_name}' not found in backend "
                    f"server '{server_path}'. Available tools: "
                    f"{', '.join(tool_names[:10])}"
                )
                continue
            # MCP Apps: a tool only its page may call must not reach the model,
            # and a virtual server's tools/list is what the model reads.
            mapped_tool = next(t for t in tool_list if t.get("name") == mapping.tool_name)
            if not is_model_visible(mapped_tool):
                errors.append(
                    f"Tool '{mapping.tool_name}' in backend server '{server_path}' can "
                    f"only be called by its MCP App page (its visibility does not "
                    f"include 'model'), so a virtual server cannot expose it"
                )
        if errors:
            raise VirtualServerValidationError(
                "Tool mapping validation failed:\n" + "\n".join(f"- {e}" for e in errors)
            )

    def _validate_unique_tool_names(
        self,
        tool_mappings: list[ToolMapping],
    ) -> None:
        """Validate that effective tool names are unique within a virtual server.

        Args:
            tool_mappings: List of tool mappings

        Raises:
            VirtualServerValidationError: If duplicate names found
        """
        seen_names: dict[str, str] = {}
        duplicates = []

        for mapping in tool_mappings:
            effective_name = _get_effective_tool_name(mapping)
            if effective_name in seen_names:
                duplicates.append(
                    f"'{effective_name}' (from {mapping.backend_server_path} "
                    f"and {seen_names[effective_name]})"
                )
            else:
                seen_names[effective_name] = mapping.backend_server_path

        if duplicates:
            raise VirtualServerValidationError(
                "Duplicate tool names in virtual server: "
                + ", ".join(duplicates)
                + ". Use aliases to resolve conflicts."
            )

    async def _cached_server_doc(
        self,
        path: str,
        cache: _ToolResolutionCache,
    ) -> dict[str, Any] | None:
        """Read a server document once per request (see ``_ToolResolutionCache``)."""
        if path not in cache.server_docs:
            cache.server_docs[path] = await self._server_repo.get(path)
        return cache.server_docs[path]

    async def _cached_blocked_tools(
        self,
        server_path: str,
        cache: _ToolResolutionCache,
    ) -> set[str]:
        """Read a backend's blocked tool names once per request."""
        if server_path not in cache.blocked_tools:
            cache.blocked_tools[server_path] = await self._server_repo.get_blocked_tools(
                server_path
            )
        return cache.blocked_tools[server_path]

    async def _resolve_tool_list(
        self,
        config: VirtualServerConfig,
        user_context: dict | None = None,
        *,
        read_projection: bool = False,
        cache: _ToolResolutionCache | None = None,
    ) -> list[ResolvedTool]:
        """Resolve tool mappings to full tool metadata, filtered to the caller.

        Applies the same two authorization layers as every sibling read surface
        (``/api/tool-catalog`` and semantic search), plus the per-tool scope drop
        the Lua data plane enforces at request time:

        1. Server access — a mapping's backend is only consulted when the caller
           can access it (:func:`user_can_access_server_from_doc`).
        2. Tool access — surviving backend tools pass through the shared
           allowlist filter (:func:`filter_tools_for_user`); a mapped tool the
           caller is not allowed to see is dropped.
        3. Per-tool required scopes — a resolved tool guarded by scope overrides
           is dropped unless the caller holds every required scope
           (:func:`_caller_has_required_scopes`), matching ``virtual_router.lua``.

        All three layers fail closed, so the resolved list cannot disclose tool
        names, descriptions, input schemas, backend paths, or required scopes for
        backends / tools the caller has no scope to reach.

        Args:
            config: Virtual server configuration.
            user_context: Authenticated caller's context. When ``None`` the
                caller is treated as unauthenticated and NO tools are returned
                (fail closed).
            read_projection: True for list, detail and search. Layer 2 then
                writes no tool-filter audit event, and layer 3 lets a
                ``view_all`` holder see scope-guarded tools. False (the
                default) for the tools route, which keeps both as they were.
            cache: Reads shared across one request, or None for a fresh one.

        Returns:
            List of ResolvedTool the caller is authorized to see.
        """
        resolved: list[ResolvedTool] = []
        if cache is None:
            cache = _ToolResolutionCache()

        # Fail closed: without a caller context the access dimension is unknown,
        # so we must not disclose any backend's tool metadata. Every real request
        # arrives through nginx_proxied_auth, which always supplies a context.
        if user_context is None:
            logger.warning(
                "Virtual server tool resolution requested without a user context; "
                "returning empty tool list (fail closed)"
            )
            return resolved

        # Build scope override lookup
        scope_overrides: dict[str, list[str]] = {}
        for override in config.tool_scope_overrides:
            scope_overrides[override.tool_alias] = override.required_scopes

        # Cache the per-backend visible-tool-name set so the tool filter runs
        # once per fetched backend doc rather than once per mapping.
        allowed_names_cache: dict[str, set[str]] = {}

        for mapping in config.tool_mappings:
            effective_name = _get_effective_tool_name(mapping)

            # Resolve metadata from the selected version, but authorize and
            # check blocks under the active server's canonical path.
            requested_path = mapping.backend_server_path
            requested = await self._cached_server_doc(requested_path, cache)
            if not isinstance(requested, dict) or not requested:
                continue
            server_path = requested.get("active_version_id") or requested_path
            active = (
                await self._cached_server_doc(server_path, cache)
                if server_path != requested_path
                else requested
            )
            if not isinstance(active, dict) or not active:
                continue
            if server_path != requested_path:
                version = requested.get("version")
                if (
                    not isinstance(version, str)
                    or not _is_linked_inactive_version(active, requested, server_path, version)
                    or mapping.backend_version
                    and mapping.backend_version != version
                ):
                    continue

            server_info = requested
            doc_key = requested_path
            if mapping.backend_version and server_path == requested_path:
                if mapping.backend_version != active.get("version"):
                    doc_key = make_version_id(server_path, mapping.backend_version)
                    selected = await self._cached_server_doc(doc_key, cache)
                    if not isinstance(selected, dict) or not _is_linked_inactive_version(
                        active, selected, server_path, mapping.backend_version
                    ):
                        continue
                    server_info = selected
            if "tool_list" not in server_info and server_info is not active:
                # Only linked inactive versions may borrow the active metadata.
                server_info = active

            server_name = server_info.get("server_name", server_path)

            # Layer 1: backend server access. Skip the whole backend when the
            # caller lacks scope for it, so its tool metadata (names, schemas,
            # backend path) never leaks. Fails closed; admin / wildcard pass.
            if not user_can_access_server_from_doc(
                server_path, server_name, user_context, honor_view_all=True
            ):
                logger.debug(
                    "Skipping backend %s for virtual tool '%s': caller lacks server access",
                    server_path,
                    mapping.tool_name,
                )
                continue

            # Layer 2: per-tool allowlist, computed once per backend doc. A
            # caller with server access but a restricted tool set only sees the
            # tools in that set. filter_tools_for_user fails closed (empty
            # allowlist -> no tools) and passes through admin / wildcard.
            if doc_key not in allowed_names_cache:
                allowed_names_cache[doc_key] = _allowed_tool_names(
                    server_name,
                    server_path,
                    server_info.get("tool_list", []),
                    user_context,
                    emit_audit=not read_projection,
                )
            if mapping.tool_name not in allowed_names_cache[doc_key]:
                logger.debug(
                    "Dropping virtual tool '%s' from backend %s: not in caller's tool allowlist",
                    mapping.tool_name,
                    server_path,
                )
                continue

            # The alias is only a display name; overrides belong to the
            # original tool on its own backend. Fail closed on read errors.
            if mapping.tool_name in await self._cached_blocked_tools(server_path, cache):
                continue

            # Find tool in backend's tool list
            tool_list = server_info.get("tool_list", [])
            tool_meta = None
            for tool in tool_list:
                if tool.get("name") == mapping.tool_name:
                    tool_meta = tool
                    break

            if not tool_meta:
                logger.warning(
                    f"Tool '{mapping.tool_name}' not found in backend '{server_path}', skipping"
                )
                continue

            # MCP Apps: skip a tool only its page may call. New mappings to one are
            # rejected; this covers a mapping made before the tool became app-only.
            if not is_model_visible(tool_meta):
                logger.debug(f"Dropping virtual tool '{mapping.tool_name}': app-only MCP Apps tool")
                continue

            tool_scopes = scope_overrides.get(effective_name, [])

            # Layer 3: per-tool required scopes, matching the Lua data plane's
            # request-time drop. A scope-guarded tool the caller cannot reach at
            # runtime is not disclosed at discovery time either. Fails closed.
            # The one exception: a read projection shows it to a view_all
            # holder, who still cannot call it through the gateway.
            if not _caller_has_required_scopes(
                user_context, tool_scopes, honor_view_all=read_projection
            ):
                logger.debug(
                    "Dropping virtual tool '%s': caller lacks required scopes %s",
                    effective_name,
                    tool_scopes,
                )
                continue

            # Build resolved tool
            description = mapping.description_override or tool_meta.get("description", "")
            input_schema = stored_input_schema(tool_meta)

            resolved.append(
                ResolvedTool(
                    name=effective_name,
                    original_name=mapping.tool_name,
                    backend_server_path=server_path,
                    backend_version=mapping.backend_version,
                    description=description,
                    input_schema=input_schema,
                    required_scopes=tool_scopes,
                    annotations=stored_tool_annotations(tool_meta),
                )
            )

        return resolved

    def _config_to_info(
        self,
        config: VirtualServerConfig,
    ) -> VirtualServerInfo:
        """Convert a VirtualServerConfig to a lightweight VirtualServerInfo.

        Args:
            config: Full virtual server configuration

        Returns:
            VirtualServerInfo summary
        """
        backend_paths = _get_unique_backends(config.tool_mappings)
        return VirtualServerInfo(
            path=config.path,
            server_name=config.server_name,
            description=config.description,
            tool_count=len(config.tool_mappings),
            backend_count=len(backend_paths),
            backend_paths=backend_paths,
            is_enabled=config.is_enabled,
            tags=config.tags,
            num_stars=config.num_stars,
            rating_details=config.rating_details,
            created_by=config.created_by,
            owner_id=config.owner_id,
            owner_provider=config.owner_provider,
            created_at=config.created_at,
            updated_at=config.updated_at,
        )

    async def _index_for_search(
        self,
        config: VirtualServerConfig,
    ) -> None:
        """Index or update a virtual server in the search index.

        Args:
            config: Virtual server configuration to index
        """
        try:
            search_repo = get_search_repository()
            await search_repo.index_virtual_server(
                path=config.path,
                virtual_server=config,
                is_enabled=config.is_enabled,
            )
        except Exception as e:
            logger.warning(f"Failed to index virtual server '{config.path}' for search: {e}")

    async def _remove_from_search(
        self,
        path: str,
    ) -> None:
        """Remove a virtual server from the search index.

        Args:
            path: Virtual server path to remove
        """
        try:
            search_repo = get_search_repository()
            await search_repo.remove_entity(path)
        except Exception as e:
            logger.warning(f"Failed to remove virtual server '{path}' from search: {e}")

    async def _trigger_nginx_reload(self) -> bool:
        """Trigger nginx configuration regeneration.

        Serializes concurrent nginx reloads using an asyncio.Lock to
        prevent race conditions when multiple mutations happen at once.

        This regenerates the full nginx config including virtual server
        location blocks and mapping files, then reloads nginx.

        Returns:
            True if nginx was successfully reloaded, False otherwise.
            The CRUD operation itself has already succeeded at this point,
            so callers should treat False as a non-fatal warning.
        """
        from ..core.nginx_service import nginx_reload_scheduler

        try:
            nginx_reload_scheduler.mark_dirty()
            await nginx_reload_scheduler.flush_now()
            logger.info("Nginx configuration regenerated for virtual server change")
            return True
        except Exception as e:
            logger.error(
                f"Failed to regenerate nginx config after virtual server change: {e}",
                exc_info=True,
            )
            return False


def get_virtual_server_service() -> VirtualServerService:
    """Get virtual server service singleton."""
    global _virtual_server_service

    if _virtual_server_service is not None:
        return _virtual_server_service

    _virtual_server_service = VirtualServerService()
    return _virtual_server_service
