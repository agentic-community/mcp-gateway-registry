"""
Service for validating tool availability for skills.

Links allowed_tools to MCP servers in the registry.
"""

import logging
import time
from typing import Any

from ..auth.tool_filter import tool_visible_without_audit
from ..core.mcp_apps import model_visible_tools
from ..repositories.factory import get_server_repository
from ..repositories.interfaces import ServerRepositoryBase
from ..schemas.skill_models import (
    SkillCard,
    ToolReference,
    ToolValidationResult,
)
from .visibility import user_can_access_server_from_doc

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def _caller_sees_server(
    server_path: str,
    server_info: dict[str, Any],
    user_context: dict,
) -> bool:
    """Return True when the caller's server scope reaches this server.

    Same check as the tool catalog (``ToolCatalogService.get_tool_catalog``).

    Args:
        server_path: The server's registry path.
        server_info: The server document.
        user_context: The authenticated caller.

    Returns:
        True if the caller may see the server.
    """
    server_name = server_info.get("server_name", server_path)
    return user_can_access_server_from_doc(
        server_path, server_name, user_context, honor_view_all=True
    )


def _caller_sees_tool(
    server_path: str,
    server_info: dict[str, Any],
    tool_name: str,
    user_context: dict,
) -> bool:
    """Return True when the caller's tool scopes cover this tool on this server.

    Args:
        server_path: The server's registry path.
        server_info: The server document.
        tool_name: The tool's name.
        user_context: The authenticated caller.

    Returns:
        True if the caller may see the tool.
    """
    server_name = server_info.get("server_name", server_path)
    return tool_visible_without_audit(server_name, tool_name, user_context, server_path=server_path)


def _context_or_empty(
    user_context: dict | None,
) -> dict:
    """Return the caller's context, or an empty one that sees nothing.

    Every real request carries a context from nginx_proxied_auth. Without one
    the check reports no tools as available, as the tool catalog does.

    Args:
        user_context: The authenticated caller, or None.

    Returns:
        The context, or an empty dict when none was given.
    """
    if isinstance(user_context, dict):
        return user_context
    logger.warning("Tool availability requested without a user context; reporting none")
    return {}


def _visible_tool_index(
    servers_dict: dict[str, dict[str, Any]],
    server_states: dict[str, bool],
    user_context: dict,
    enabled_only: bool,
) -> tuple[set[str], dict[str, list[str]]]:
    """Index the tools this caller may see, by name and providing server.

    A server counts only when the caller's server scope reaches it, and a tool
    only when the caller's tool scopes cover it: the same two checks as the tool
    catalog (``ToolCatalogService.get_tool_catalog``) that feeds the tool picker,
    so the check and the picker agree. Other tools are reported as missing.

    Args:
        servers_dict: Every server document, keyed by path.
        server_states: Enabled state by path, used when enabled_only is True.
        user_context: The authenticated caller.
        enabled_only: Skip disabled servers.

    Returns:
        The visible tool names, and a map from tool name to the paths of the
        visible servers that provide it.
    """
    available_tools: set[str] = set()
    server_tool_map: dict[str, list[str]] = {}

    for server_path, server_info in servers_dict.items():
        # Inactive version documents ("/server:v1") are not servers in their own
        # right; the tool catalog skips them too.
        if ":" in server_path:
            continue
        if enabled_only and not server_states.get(server_path, False):
            logger.debug(f"Skipping disabled server: {server_path}")
            continue
        if not _caller_sees_server(server_path, server_info, user_context):
            continue

        # A tool only an MCP App page may call is not offered by the catalog.
        for tool in model_visible_tools(server_info.get("tool_list", [])):
            tool_name = tool.get("name", "")
            if not tool_name or not _caller_sees_tool(
                server_path, server_info, tool_name, user_context
            ):
                continue
            available_tools.add(tool_name)
            server_tool_map.setdefault(tool_name, []).append(server_path)

    return available_tools, server_tool_map


class ToolValidationService:
    """Validate tool availability for skill execution."""

    def __init__(self):
        self._server_repo: ServerRepositoryBase | None = None

    def _get_server_repo(self) -> ServerRepositoryBase:
        """Lazy initialization of server repository."""
        if self._server_repo is None:
            self._server_repo = get_server_repository()
        return self._server_repo

    async def validate_tools_available(
        self,
        skill: SkillCard,
        *,
        user_context: dict | None,
        enabled_only: bool = True,
    ) -> ToolValidationResult:
        """Check if required tools are available to this caller.

        Only servers within the caller's server scope, and tools within the
        caller's tool scopes, count as available. Anything else is reported as
        missing, the same as a tool no server provides.

        Args:
            skill: SkillCard with allowed_tools
            user_context: The authenticated caller, whose access bounds the check
            enabled_only: Only check enabled servers

        Returns:
            ToolValidationResult with availability status
        """
        start_time = time.perf_counter()
        skill_path = skill.path if skill.path else "unknown"
        required_tool_count = len(skill.allowed_tools) if skill.allowed_tools else 0

        logger.info(
            f"Starting tool validation for skill '{skill_path}' "
            f"with {required_tool_count} required tools"
        )

        if not skill.allowed_tools:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.info(
                f"Tool validation completed for skill '{skill_path}': "
                f"all_available=True, found=0, missing=0, duration={elapsed_ms:.2f}ms"
            )
            return ToolValidationResult(
                all_available=True, missing_tools=[], available_tools=[], mcp_servers_required=[]
            )

        # Get all servers
        server_repo = self._get_server_repo()
        servers_dict = await server_repo.list_all()
        server_states = await server_repo.get_all_states() if enabled_only else {}

        logger.debug(f"Retrieved {len(servers_dict)} servers from repository")

        available_tools, server_tool_map = _visible_tool_index(
            servers_dict,
            server_states,
            _context_or_empty(user_context),
            enabled_only,
        )

        # Check each required tool
        missing: list[str] = []
        found: list[str] = []
        required_servers: set[str] = set()

        for tool_ref in skill.allowed_tools:
            tool_name = tool_ref.tool_name

            if tool_name in available_tools:
                found.append(tool_name)
                required_servers.update(server_tool_map.get(tool_name, []))
                logger.debug(f"Tool '{tool_name}' is available")
            else:
                missing.append(tool_name)
                logger.debug(f"Tool '{tool_name}' is NOT available")

        # Log warnings for missing tools
        if missing:
            logger.warning(f"Skill '{skill_path}' has {len(missing)} missing tools: {missing}")

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        all_available = len(missing) == 0

        logger.info(
            f"Tool validation completed for skill '{skill_path}': "
            f"all_available={all_available}, found={len(found)}, "
            f"missing={len(missing)}, duration={elapsed_ms:.2f}ms"
        )

        return ToolValidationResult(
            all_available=all_available,
            missing_tools=missing,
            available_tools=found,
            mcp_servers_required=list(required_servers),
        )

    async def get_tools_with_servers(
        self,
        tool_refs: list[ToolReference],
        *,
        user_context: dict | None,
    ) -> list[dict]:
        """Get tool references with the servers this caller may see that provide them.

        A server outside the caller's server scope, or a tool outside the
        caller's tool scopes, is left out, as in ``validate_tools_available``.

        Args:
            tool_refs: List of ToolReference objects
            user_context: The authenticated caller, whose access bounds the lookup

        Returns:
            List of dicts with tool info and server paths
        """
        start_time = time.perf_counter()
        tool_count = len(tool_refs)

        logger.info(f"Looking up servers for {tool_count} tool references")

        server_repo = self._get_server_repo()
        servers_dict = await server_repo.list_all()
        server_states = await server_repo.get_all_states()

        logger.debug(f"Retrieved {len(servers_dict)} servers from repository")

        user_context = _context_or_empty(user_context)
        result = []
        for tool_ref in tool_refs:
            tool_info: dict[str, Any] = {
                "tool_name": tool_ref.tool_name,
                "capabilities": tool_ref.capabilities,
                "servers": [],
            }

            for server_path, server_info in servers_dict.items():
                if ":" in server_path:
                    continue
                if not _caller_sees_server(server_path, server_info, user_context):
                    continue
                if not _caller_sees_tool(
                    server_path, server_info, tool_ref.tool_name, user_context
                ):
                    continue
                is_enabled = server_states.get(server_path, False)
                tool_list = model_visible_tools(server_info.get("tool_list", []))

                for tool in tool_list:
                    if tool.get("name") == tool_ref.tool_name:
                        tool_info["servers"].append(
                            {
                                "path": server_path,
                                "name": server_info.get("server_name", ""),
                                "is_enabled": is_enabled,
                            }
                        )
                        logger.debug(
                            f"Tool '{tool_ref.tool_name}' found on server "
                            f"'{server_path}' (enabled={is_enabled})"
                        )
                        break

            if not tool_info["servers"]:
                logger.warning(f"Tool '{tool_ref.tool_name}' not found on any server")

            result.append(tool_info)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        tools_with_servers = sum(1 for t in result if t["servers"])

        logger.info(
            f"Server lookup completed: {tools_with_servers}/{tool_count} tools "
            f"have servers, duration={elapsed_ms:.2f}ms"
        )

        return result


# Singleton
_tool_validation_service: ToolValidationService | None = None


def get_tool_validation_service() -> ToolValidationService:
    """Get or create tool validation service singleton."""
    global _tool_validation_service
    if _tool_validation_service is None:
        _tool_validation_service = ToolValidationService()
    return _tool_validation_service
