import asyncio
import json
import logging
import os
import random
from collections.abc import Mapping
from datetime import UTC, datetime
from time import monotonic, time
from typing import Any

import httpx
from fastapi import WebSocket

from registry.constants import DeploymentType, HealthStatus

from ..common.log_redaction import redact_url
from ..common.mcp_protocol import (
    META_CLIENT_CAPABILITIES_KEY,
    META_CLIENT_INFO_KEY,
    META_PROTOCOL_VERSION_KEY,
    MODERN_ERROR_CODES,
    MODERN_PROTOCOL_VERSION,
)
from ..core.backend_oauth import RESOLVED_BEARER_KEY as _BACKEND_OAUTH_TOKEN_KEY
from ..core.backend_oauth import with_bearer as _with_backend_oauth
from ..core.config import settings
from ..core.endpoint_utils import get_endpoint_url_from_server_info
from ..core.mcp_apps import (
    count_mcp_app_tools,
)
from ..exceptions import UrlValidationError
from ..services.visibility import ServerListAccess
from ..utils.tool_list_hash import (
    ToolListChanges,
    compare_tool_lists,
    tool_list_hash,
)
from ..utils.url_guard import (
    BUILTIN_AIREGISTRY_TOOLS_PROFILE,
    BUILTIN_OPENAPI_MCP_PROFILE,
    PROXY_PROFILE,
    guarded_async_client,
    proxy_profile_for_entity_target,
    shared_guarded_async_client,
    validate_url,
)

logger = logging.getLogger(__name__)


# One name, one predicate, used by BOTH health paths. The periodic loop
# (_check_single_service) and the on-demand refresh (perform_immediate_health_check)
# each resolve credentials and set status independently, so a check written into only
# one of them is a check the UI can miss: the loop said unhealthy while a refresh
# still reported "Healthy, 45 tools".
DISCOVERY_IDENTITY_UNCONNECTED = "unhealthy: discovery identity designated but not connected"


# MCP 2026-07-28 health probe. A modern server has no initialize handshake, so
# the probe first sends server/discover (an RPC every 2026-07-28 server MUST
# implement). A DiscoverResult, or one of the error codes the 2026-07-28 spec
# defines, proves a live modern server. Any other answer means a handshake-era
# server (or no answer at all), and the probe falls back to initialize + ping.
# Spec: https://modelcontextprotocol.io/specification/2026-07-28/server/discover
MODERN_MCP_PROTOCOL_VERSION: str = MODERN_PROTOCOL_VERSION
# HeaderMismatch, MissingRequiredClientCapability, UnsupportedProtocolVersion.
MODERN_MCP_ERROR_CODES: frozenset[int] = MODERN_ERROR_CODES
# A DiscoverResult is a few hundred bytes. Stop reading well before a server
# that streams forever could make the probe hold memory.
MAX_DISCOVER_RESPONSE_BYTES: int = 65536
# How long to remember that a server answered server/discover as a
# handshake-era server. Until the entry expires, its health checks skip
# server/discover and go straight to initialize + ping. After it expires the
# probe asks again, so a server that upgrades to 2026-07-28 is picked up.
LEGACY_MCP_ERA_CACHE_SECONDS: int = 3600
# registry/utils/url_guard.py starts the reason of every resolver failure with this.
DNS_FAILURE_REASON_PREFIX: str = "DNS resolution"
HEALTH_PROBE_CLIENT_NAME: str = "mcp-gateway-registry"
# Outer limit on fetching one server's tools, so a stuck fetch cannot hold a
# slot of the fetch semaphore forever. Discovery itself stops at 25 s
# (MCP_DISCOVERY_TIMEOUT_SECONDS in registry/core/mcp_client.py). The database
# writes that follow run outside this limit, so a slow write is never cut off
# between saving the tool list and updating scopes.
TOOL_FETCH_TIMEOUT_SECONDS: float = 45.0
# How many tool names of each kind (added, removed, changed) the change log
# line prints before summarizing the rest as a count.
MAX_LOGGED_TOOL_NAMES: int = 20
HEALTH_PROBE_CLIENT_VERSION: str = "2.0.0"


def _is_dns_failure(
    error: UrlValidationError,
) -> bool:
    """Whether the URL guard refused a URL only because its host did not resolve."""
    return str(getattr(error, "reason", "")).startswith(DNS_FAILURE_REASON_PREFIX)


def _status_for_exception(exc: Exception) -> str:
    """Map a health-check exception to a bounded HealthStatus constant."""
    if isinstance(exc, httpx.TimeoutException):
        return HealthStatus.UNHEALTHY_TIMEOUT
    if isinstance(exc, httpx.ConnectError):
        return HealthStatus.UNHEALTHY_CONNECTION_ERROR
    return HealthStatus.UNHEALTHY_ENDPOINT_CHECK_FAILED


def _health_server_path(
    server_info: dict,
) -> str | None:
    """The server's registry path, used as the handshake-era cache key."""
    return server_info.get("path") or server_info.get("service_path")


def _parse_jsonrpc_response(
    body: bytes,
) -> dict | None:
    """Parse a JSON-RPC response from a plain JSON or SSE-framed body.

    Args:
        body: Raw response bytes (possibly truncated).

    Returns:
        The first JSON object that carries "result" or "error", else None.
    """
    text = body.decode("utf-8", errors="replace").strip()
    if text.startswith("{"):
        candidates = [text]
    else:
        candidates = [line[5:].strip() for line in text.splitlines() if line.startswith("data:")]
    for candidate in candidates:
        try:
            message = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(message, dict) and ("result" in message or "error" in message):
            return message
    return None


def _is_modern_mcp_answer(
    message: dict | None,
) -> bool:
    """Whether a server/discover answer came from a 2026-07-28 MCP server.

    Per the spec, a modern server either returns a DiscoverResult (with a
    supportedVersions list) or a recognized modern JSON-RPC error. A
    handshake-era server returns something else, typically -32601 or a
    -32600 "no session" error.

    Args:
        message: The parsed JSON-RPC response, or None.

    Returns:
        True when the answer identifies a live modern server.
    """
    if not message:
        return False
    result = message.get("result")
    if isinstance(result, dict):
        versions = result.get("supportedVersions")
        return isinstance(versions, list) and any(isinstance(v, str) for v in versions)
    error = message.get("error")
    if isinstance(error, dict):
        return error.get("code") in MODERN_MCP_ERROR_CODES
    return False


def _server_discover_request() -> tuple[dict[str, str], str]:
    """Build the extra headers and the body for a server/discover probe.

    Returns:
        (headers to add, JSON body). The headers mirror the body as the
        2026-07-28 Streamable HTTP transport requires.
    """
    body = {
        "jsonrpc": "2.0",
        "id": "health-discover",
        "method": "server/discover",
        "params": {
            "_meta": {
                META_PROTOCOL_VERSION_KEY: MODERN_MCP_PROTOCOL_VERSION,
                META_CLIENT_INFO_KEY: {
                    "name": HEALTH_PROBE_CLIENT_NAME,
                    "version": HEALTH_PROBE_CLIENT_VERSION,
                },
                META_CLIENT_CAPABILITIES_KEY: {},
            }
        },
    }
    headers = {
        "MCP-Protocol-Version": MODERN_MCP_PROTOCOL_VERSION,
        "Mcp-Method": "server/discover",
    }
    return headers, json.dumps(body)


def _discovery_identity_unconnected(server_info: dict) -> bool:
    """Whether a designated discovery identity resolved no credential.

    Call AFTER the resolver has run: "designated but not connected" is only knowable
    once with_bearer has tried and stashed nothing.

    Naming this state beats probing it. The server needs a credential to answer at
    all, so the probe fails, the tool fetch returns nothing, and ``num_tools`` KEEPS
    ITS PREVIOUS VALUE -- one deployment read "active, 45 tools" for five hours after
    the vault lost the token, with the only evidence in a log line.

    Mirrors ``resolve_discovery_bearer``'s own precondition, ``auth_scheme == "none"``
    included. That resolver deliberately bows out when an explicit static scheme
    exists, because the operator-chosen credential wins, so a server holding BOTH a
    designation and a stored bearer resolves no discovery token and is perfectly
    healthy. Gating on the designation alone would mark every one of those unhealthy.
    """
    return bool(
        (server_info.get("oauth_discovery") or {}).get("enabled")
        and (server_info.get("auth_scheme") or "none") == "none"
        and not server_info.get(_BACKEND_OAUTH_TOKEN_KEY)
    )


def _log_tool_refresh_settings() -> None:
    """Log whether tool refresh is on, and its period in cycles and seconds."""
    if not settings.tool_refresh_enabled:
        logger.info(
            "Tool refresh off: tools are fetched on the first check, on recovery "
            f"and on UI refresh, at most {settings.tool_fetch_max_concurrency} at once"
        )
        return
    period_seconds = settings.tool_refresh_every_cycles * settings.health_check_interval_seconds
    logger.info(
        f"Tool refresh on: every {settings.tool_refresh_every_cycles} health cycles "
        f"(at least {period_seconds}s), at most {settings.tool_fetch_max_concurrency} "
        "concurrent fetches per registry process"
    )


def _record_tool_fetch(
    trigger: str,
    result: str,
    duration_ms: float | None = None,
) -> None:
    """Count one background tool fetch, and record its duration when it ran."""
    try:
        from ..observability.meters import (
            tool_fetch_duration_ms,
            tool_fetch_total,
        )

        tool_fetch_total.add(1, {"trigger": trigger, "result": result})
        if duration_ms is not None:
            tool_fetch_duration_ms.record(duration_ms, {"trigger": trigger})
    except Exception as e:
        logger.debug(f"Could not record tool fetch metric type={type(e).__name__}")


def _names_for_log(
    names: list[str],
) -> str:
    """Format tool names for a log line, capped at MAX_LOGGED_TOOL_NAMES.

    The names come from the upstream server, so they are printed as a Python
    list repr, which escapes newlines and cannot forge a second log line.
    """
    if len(names) <= MAX_LOGGED_TOOL_NAMES:
        return repr(names)
    shown = names[:MAX_LOGGED_TOOL_NAMES]
    return f"{shown!r} and {len(names) - MAX_LOGGED_TOOL_NAMES} more"


def _log_tool_list_changes(
    service_path: str,
    tool_count: int,
    changes: ToolListChanges,
) -> None:
    """Log which tools were added, removed and changed on a server."""
    logger.info(
        f"Tool list changed for {service_path} ({tool_count} tools): "
        f"added={_names_for_log(changes.added)} "
        f"removed={_names_for_log(changes.removed)} "
        f"changed={_names_for_log(changes.changed)}"
    )


class HighPerformanceWebSocketManager:
    """High-performance WebSocket manager for 400-1000+ concurrent connections."""

    def __init__(self):
        self.connections: set[WebSocket] = set()
        self.connection_metadata: dict[WebSocket, dict] = {}

        # Rate limiting and batching
        self.pending_updates: dict[str, dict] = {}  # service_path -> latest_data
        self.last_broadcast_time = 0
        self.min_broadcast_interval = settings.websocket_broadcast_interval_ms / 1000.0
        self.max_batch_size = settings.websocket_max_batch_size

        # Connection health tracking
        self.failed_connections: set[WebSocket] = set()
        self.cleanup_task: asyncio.Task | None = None

        # Performance metrics
        self.broadcast_count = 0
        self.failed_send_count = 0

    async def add_connection(
        self,
        websocket: WebSocket,
        list_access: ServerListAccess,
    ) -> bool:
        """Accept a connection, record what it may list, and send the first snapshot."""
        try:
            # Connection limit for memory management
            if len(self.connections) >= settings.max_websocket_connections:
                logger.warning(f"Connection limit reached: {len(self.connections)}")
                await websocket.close(code=1008, reason="Server at capacity")
                return False

            await websocket.accept()
            self.connections.add(websocket)
            self.connection_metadata[websocket] = {
                "connected_at": time(),
                "last_ping": time(),
                "client_ip": getattr(websocket.client, "host", "unknown")
                if websocket.client
                else "unknown",
                "list_access": list_access,
            }

            logger.debug(f"WebSocket connected: {len(self.connections)} total connections")

            # Send initial status efficiently
            await self._send_initial_status_optimized(websocket)
            return True

        except Exception as e:
            logger.error(f"Error adding WebSocket connection type={type(e).__name__}")
            return False

    async def remove_connection(self, websocket: WebSocket):
        """Remove a WebSocket connection."""
        self.connections.discard(websocket)
        self.connection_metadata.pop(websocket, None)
        self.failed_connections.discard(websocket)

        logger.debug(f"WebSocket disconnected: {len(self.connections)} total connections")

    def update_access(
        self,
        websocket: WebSocket,
        list_access: ServerListAccess,
    ) -> None:
        """Replace a connection's stored access after its session is re-checked."""
        metadata = self.connection_metadata.get(websocket)
        if metadata is not None:
            metadata["list_access"] = list_access

    def _access_for(
        self,
        websocket: WebSocket,
    ) -> ServerListAccess | None:
        """Return the access recorded for a connection, or None if it has none."""
        metadata = self.connection_metadata.get(websocket) or {}
        return metadata.get("list_access")

    async def _send_initial_status_optimized(self, websocket: WebSocket):
        """Send the cached health map, filtered to what this connection may list."""
        try:
            # Use cached health data to avoid blocking on service calls
            cached_data = await health_service._get_cached_health_data()
            if not cached_data:
                return
            list_access = self._access_for(websocket)
            if list_access is None:
                logger.warning("Health WebSocket has no recorded access; sending nothing")
                return
            visible = list_access.filter_paths(cached_data)
            await websocket.send_text(json.dumps(visible))
        except Exception as e:
            logger.warning(f"Failed to send initial status type={type(e).__name__}")
            await self.remove_connection(websocket)

    async def broadcast_update(
        self, service_path: str | None = None, health_data: dict | None = None
    ):
        """High-performance broadcasting with batching and rate limiting."""
        if not self.connections:
            return

        current_time = time()

        # Rate limiting: prevent too frequent broadcasts
        if current_time - self.last_broadcast_time < self.min_broadcast_interval:
            # Queue the update for later batch processing
            if service_path and health_data:
                self.pending_updates[service_path] = health_data
            return

        # Prepare broadcast data
        if service_path and health_data:
            # Single service update
            broadcast_data = {service_path: health_data}
        else:
            # Batch updates or full status
            if self.pending_updates:
                # Send pending updates in batches
                batch_data = dict(list(self.pending_updates.items())[: self.max_batch_size])
                broadcast_data = batch_data
                # Remove sent items from pending
                for key in batch_data.keys():
                    self.pending_updates.pop(key, None)
            else:
                # Full status update (avoid this when possible)
                broadcast_data = await health_service._get_cached_health_data()

        if broadcast_data:
            await self._send_to_connections_optimized(broadcast_data)
            self.last_broadcast_time = current_time

    def _messages_for_connections(
        self,
        connections: list[WebSocket],
        data: dict,
    ) -> list[tuple[WebSocket, str]]:
        """Pair each connection with the message it may receive.

        Filters and serializes once per distinct ServerListAccess. A connection
        whose filtered map is empty, or that has no recorded access, gets nothing.
        Has no await, so a session re-check cannot change a connection's access
        halfway through building one broadcast.

        Args:
            connections: A snapshot of the open connections.
            data: The health map to broadcast, keyed by server path.

        Returns:
            (connection, message) pairs for the connections that get a message.
        """
        message_by_access: dict[ServerListAccess, str | None] = {}
        outgoing: list[tuple[WebSocket, str]] = []
        for connection in connections:
            list_access = self._access_for(connection)
            if list_access is None:
                continue
            if list_access not in message_by_access:
                visible = list_access.filter_paths(data)
                message_by_access[list_access] = json.dumps(visible) if visible else None
            message = message_by_access[list_access]
            if message is not None:
                outgoing.append((connection, message))
        logger.debug(
            f"Health broadcast: {len(outgoing)} of {len(connections)} connections, "
            f"{len(message_by_access)} access groups"
        )
        return outgoing

    async def _send_to_connections_optimized(self, data: dict):
        """Send each connection its filtered copy of data, 100 connections at a time."""
        if not self.connections:
            return

        # Snapshot for safe iteration, then one filtered message per connection.
        outgoing = self._messages_for_connections(list(self.connections), data)

        # Split into chunks for better memory management with many connections
        chunk_size = 100  # Process 100 connections at a time

        for i in range(0, len(outgoing), chunk_size):
            chunk = outgoing[i : i + chunk_size]

            # Send to chunk concurrently
            tasks = [self._safe_send_message(conn, message) for conn, message in chunk]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Track failed connections
            for (conn, _message), result in zip(chunk, results, strict=False):
                if isinstance(result, Exception):
                    self.failed_connections.add(conn)
                    self.failed_send_count += 1

        # Cleanup failed connections in batch (non-blocking)
        if self.failed_connections:
            asyncio.create_task(self._cleanup_failed_connections())

        self.broadcast_count += 1

    async def _safe_send_message(self, connection: WebSocket, message: str):
        """Send message with timeout and error handling."""
        try:
            # Use timeout to prevent hanging on slow connections
            await asyncio.wait_for(
                connection.send_text(message), timeout=settings.websocket_send_timeout_seconds
            )
            return True
        except TimeoutError:
            return TimeoutError("Send timeout")
        except Exception as e:
            return e

    async def _cleanup_failed_connections(self):
        """Cleanup failed connections without blocking main operations."""
        failed_count = len(self.failed_connections)
        if failed_count == 0:
            return

        for conn in list(self.failed_connections):
            await self.remove_connection(conn)

        logger.info(f"Cleaned up {failed_count} failed WebSocket connections")

    def get_stats(self) -> dict:
        """Get performance statistics."""
        return {
            "active_connections": len(self.connections),
            "pending_updates": len(self.pending_updates),
            "total_broadcasts": self.broadcast_count,
            "failed_sends": self.failed_send_count,
            "failed_connections": len(self.failed_connections),
        }


_UNKNOWN_SESSION_MARKER: str = "session not found"
# An MCP error body is small. A larger 404 body is a web page, not a session error.
_UNKNOWN_SESSION_MAX_BODY_CHARS: int = 4096


def _json_error_message(
    body: object,
) -> str:
    """Return the error text of a JSON error body, or "" when there is none.

    Accepts a plain {"error": "..."} body and a JSON-RPC {"error": {"message": "..."}}.
    """
    if not isinstance(body, dict):
        return ""
    error = body.get("error")
    if isinstance(error, str):
        return error
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        return error["message"]
    return ""


def _is_unknown_session_response(
    response: httpx.Response,
) -> bool:
    """Return True for a 404 that only rejects the request's Mcp-Session-Id.

    The unauthenticated ping sends a random session id. A Streamable HTTP server that
    validates the session before the credentials answers it with a JSON 404 "Session
    not found" (per the MCP spec), which proves the server is up. Only a JSON error
    body with that message counts: any other 404 (wrong path, missing server, an HTML
    error page that happens to contain the words) is still a failure.
    """
    if response.status_code != 404:
        return False
    text = response.text if isinstance(getattr(response, "text", None), str) else ""
    if not text or len(text) > _UNKNOWN_SESSION_MAX_BODY_CHARS:
        return False
    try:
        body = json.loads(text)
    except ValueError:
        return False
    return _UNKNOWN_SESSION_MARKER in _json_error_message(body).lower()


class HealthMonitoringService:
    """Optimized health monitoring service for high-scale WebSocket operations."""

    def __init__(self):
        self.server_health_status: dict[str, str] = {}
        self.server_last_check_time: dict[str, datetime] = {}

        # High-performance WebSocket manager
        self.websocket_manager = HighPerformanceWebSocketManager()

        # Background task management
        self.health_check_task: asyncio.Task | None = None

        # Performance optimizations
        self._cached_health_data: dict = {}
        self._cache_timestamp = 0
        self._cache_ttl = settings.websocket_cache_ttl_seconds

        # Servers known to answer server/discover as handshake-era servers:
        # server path -> (endpoint probed, expiry as a time() timestamp).
        self._legacy_mcp_endpoints: dict[str, tuple[str, float]] = {}

        # Tool refresh (issue #2050): one cycle counter per process, and one
        # starting offset per server, drawn the first time it is seen.
        self._health_cycle: int = 0
        self._tool_refresh_offsets: dict[str, int] = {}

        # Every background tool fetch goes through this semaphore. The task set
        # holds a strong reference to each fetch (asyncio keeps only a weak one),
        # and the in-flight set stops two fetches for one server.
        self._tool_fetch_semaphore = asyncio.Semaphore(settings.tool_fetch_max_concurrency)
        self._tool_fetch_tasks: set[asyncio.Task] = set()
        self._tool_fetch_in_flight: set[str] = set()

    async def _check_secret_key_persistence(self):
        """Warn if servers have encrypted credentials but SECRET_KEY is auto-generated."""
        if os.environ.get("SECRET_KEY"):
            return

        try:
            from ..services.server_service import server_service

            all_servers = await server_service.get_all_servers(include_credentials=True)
            servers_with_creds = [
                path for path, info in all_servers.items() if info.get("auth_credential_encrypted")
            ]
            if servers_with_creds:
                logger.warning(
                    f"SECRET_KEY not explicitly set but {len(servers_with_creds)} "
                    f"server(s) have encrypted credentials. Set SECRET_KEY in .env "
                    f"to persist credentials across restarts."
                )
        except Exception as e:
            logger.debug(
                f"Could not check encrypted credentials at startup type={type(e).__name__}"
            )

    async def initialize(self):
        """Initialize the health monitoring service."""
        logger.info("Initializing health monitoring service...")

        # Check SECRET_KEY persistence for servers with encrypted credentials
        await self._check_secret_key_persistence()

        _log_tool_refresh_settings()

        # Start background health checks
        self.health_check_task = asyncio.create_task(self._run_health_checks())

        logger.info("Health monitoring service initialized!")

    async def shutdown(self):
        """Shutdown the health monitoring service."""
        # Cancel background tasks
        if self.health_check_task:
            self.health_check_task.cancel()
            try:
                await self.health_check_task
            except asyncio.CancelledError:
                pass

        # Cancel tool fetches still running or waiting on the semaphore.
        pending_fetches = list(self._tool_fetch_tasks)
        for task in pending_fetches:
            task.cancel()
        if pending_fetches:
            await asyncio.gather(*pending_fetches, return_exceptions=True)

        # Close all WebSocket connections
        connections = list(self.websocket_manager.connections)
        close_tasks = []
        for conn in connections:
            try:
                close_tasks.append(conn.close())
            except Exception as e:
                logger.debug(
                    f"Error closing WebSocket connection during shutdown type={type(e).__name__}"
                )

        if close_tasks:
            await asyncio.gather(*close_tasks, return_exceptions=True)

        logger.info("Health monitoring service shutdown complete")

    async def add_websocket_connection(
        self,
        websocket: WebSocket,
        list_access: ServerListAccess,
    ) -> bool:
        """Add a WebSocket connection that may list the servers list_access allows."""
        success = await self.websocket_manager.add_connection(websocket, list_access)
        if success:
            logger.info(f"WebSocket client connected: {websocket.client}")
        return success

    def update_websocket_access(
        self,
        websocket: WebSocket,
        list_access: ServerListAccess,
    ) -> None:
        """Replace a connection's access after its session is re-checked."""
        self.websocket_manager.update_access(websocket, list_access)

    async def remove_websocket_connection(self, websocket: WebSocket):
        """Remove a WebSocket connection."""
        await self.websocket_manager.remove_connection(websocket)
        logger.info(f"WebSocket connection removed: {websocket.client}")

    async def _send_initial_status(self, websocket: WebSocket):
        """Send initial health status to a newly connected WebSocket client."""
        # This method is kept for compatibility but delegates to the optimized manager
        await self.websocket_manager._send_initial_status_optimized(websocket)

    async def broadcast_health_update(self, service_path: str | None = None):
        """Broadcast health status updates to all connected WebSocket clients."""
        if not self.websocket_manager.connections:
            return

        from ..services.server_service import server_service

        if service_path:
            # Single service update - get data efficiently
            server_info = await server_service.get_server_info(service_path)
            if server_info:
                health_data = self._get_service_health_data_fast(service_path, server_info)
                await self.websocket_manager.broadcast_update(service_path, health_data)
        else:
            # Full update - use cached data
            await self.websocket_manager.broadcast_update()

    async def _get_cached_health_data(self) -> dict:
        """Get cached health data to avoid expensive operations during WebSocket sends."""
        current_time = time()

        # Return cached data if still valid
        if (current_time - self._cache_timestamp) < self._cache_ttl and self._cached_health_data:
            return self._cached_health_data

        # Rebuild cache
        from ..services.server_service import server_service

        all_servers = await server_service.get_all_servers()

        data = {}
        for path, server_info in all_servers.items():
            data[path] = self._get_service_health_data_fast(path, server_info)

        self._cached_health_data = data
        self._cache_timestamp = current_time
        return data

    def get_websocket_stats(self) -> dict:
        """Get WebSocket performance statistics."""
        return self.websocket_manager.get_stats()

    async def _run_health_checks(self):
        """Background task to run periodic health checks."""
        logger.info("Starting periodic health checks...")

        while True:
            try:
                await self._perform_health_checks()
                await asyncio.sleep(settings.health_check_interval_seconds)
            except asyncio.CancelledError:
                logger.info("Health check task cancelled")
                break
            except Exception as e:
                logger.error(f"Error in health check loop type={type(e).__name__}")
                await asyncio.sleep(60)  # Wait a minute before retrying

    async def _perform_health_checks(self):
        """Perform health checks on all enabled services."""

        from ..services.server_service import server_service

        # One cycle per pass of the loop. Tool refresh counts these, not clock time.
        self._health_cycle += 1

        enabled_services = await server_service.get_enabled_services()
        self._prune_tool_refresh_offsets(set(enabled_services or []))
        if not enabled_services:
            return

        # Only log if there are many services to avoid spam
        if len(enabled_services) > 1:
            logger.debug(f"Performing health checks on {len(enabled_services)} enabled services")

        # Track if any status changed to minimize broadcasts
        status_changed = False

        # Perform health checks in staggered batches to avoid CPU/network spikes.
        # With 100+ servers, firing all checks at once causes connection storms
        # and timeout cascades. Batches of 10 with a short pause between them
        # spreads the load across the interval window.
        HEALTH_CHECK_BATCH_SIZE = 10
        HEALTH_CHECK_BATCH_DELAY_SECONDS = 0.5

        # Process-lifetime pooled clients (owned by the app lifespan; closed on
        # shutdown via aclose_shared_clients). Reused across cycles so a server is
        # not re-handshaked every cycle, and within a cycle the initialize+probe to
        # one server reuse a connection. Per-request timeouts are passed on each
        # stream/post below; the SSRF guard still validates+pins every request.
        client = shared_guarded_async_client(profile=PROXY_PROFILE)
        builtin_client = shared_guarded_async_client(profile=BUILTIN_AIREGISTRY_TOOLS_PROFILE)
        openapi_mcp_client = shared_guarded_async_client(profile=BUILTIN_OPENAPI_MCP_PROFILE)
        clients_by_profile = {
            BUILTIN_AIREGISTRY_TOOLS_PROFILE.name: builtin_client,
            BUILTIN_OPENAPI_MCP_PROFILE.name: openapi_mcp_client,
        }

        check_tasks = []
        for service_path in enabled_services:
            server_info = await server_service.get_server_info(
                service_path, include_credentials=True
            )
            if server_info and server_info.get("proxy_pass_url"):
                check_tasks.append((service_path, server_info))

        # Execute health checks in staggered batches
        for batch_start in range(0, len(check_tasks), HEALTH_CHECK_BATCH_SIZE):
            batch = check_tasks[batch_start : batch_start + HEALTH_CHECK_BATCH_SIZE]
            batch_coros = []
            for path, info in batch:
                profile = proxy_profile_for_entity_target(
                    "mcp_server", path, info["proxy_pass_url"]
                )
                selected_client = clients_by_profile.get(profile.name, client)
                batch_coros.append(self._check_single_service(selected_client, path, info))
            results = await asyncio.gather(*batch_coros, return_exceptions=True)

            for result in results:
                if isinstance(result, bool) and result:
                    status_changed = True

            # Pause between batches to avoid CPU/connection spikes
            if batch_start + HEALTH_CHECK_BATCH_SIZE < len(check_tasks):
                await asyncio.sleep(HEALTH_CHECK_BATCH_DELAY_SECONDS)

        # Only broadcast if something actually changed
        if status_changed:
            await self.broadcast_health_update()

            # Regenerate nginx configuration when health status changes
            try:
                from registry.core.nginx_service import nginx_reload_scheduler

                nginx_reload_scheduler.mark_dirty()
                logger.info("Nginx config marked dirty due to health status changes")
            except Exception as e:
                logger.error(
                    f"Failed to mark nginx config dirty after health status change type={type(e).__name__}"
                )

    def _tool_fetch_trigger(
        self,
        service_path: str,
        previous_status: str,
        server_info: dict,
    ) -> str | None:
        """Return why a healthy server's tools should be fetched now, or None.

        Fetches happen on the first check after a restart, when a server turns
        healthy again, when it has no stored tools, and (when tool refresh is
        on) once every tool_refresh_every_cycles cycles.
        """
        if previous_status == HealthStatus.UNKNOWN:
            logger.info(f"First health check for {service_path} - will fetch tools")
            return "first_check"
        if previous_status != HealthStatus.HEALTHY:
            logger.info(f"Service {service_path} transitioned to healthy - will fetch tools")
            return "recovered"
        if not server_info.get("tool_list"):
            logger.info(f"Service {service_path} is healthy but has no tools - will fetch tools")
            return "empty"
        if self._is_tool_refresh_due(service_path):
            logger.debug(f"Tool refresh due for {service_path} on cycle {self._health_cycle}")
            return "refresh"
        return None

    def _is_tool_refresh_due(
        self,
        service_path: str,
    ) -> bool:
        """Return True when this healthy server should be refreshed this cycle.

        Each server draws one offset between 1 and the period the first time it
        is seen, and is due on every cycle whose number matches that offset
        modulo the period. So every server is fetched once per period, and the
        servers spread evenly across the cycles of a period.
        """
        if not settings.tool_refresh_enabled:
            return False
        period = settings.tool_refresh_every_cycles
        offset = self._tool_refresh_offsets.get(service_path)
        if offset is None:
            # Spreads load across cycles; not used for anything security-related.
            offset = random.randint(1, period)  # nosec B311
            self._tool_refresh_offsets[service_path] = offset
            logger.debug(f"Tool refresh offset for {service_path}: {offset} of {period}")
        return self._health_cycle % period == offset % period

    def _prune_tool_refresh_offsets(
        self,
        enabled_paths: set[str],
    ) -> None:
        """Forget refresh offsets for servers that are no longer enabled."""
        for path in list(self._tool_refresh_offsets):
            if path not in enabled_paths:
                del self._tool_refresh_offsets[path]

    def _schedule_tool_fetch(
        self,
        service_path: str,
        proxy_pass_url: str,
        trigger: str,
    ) -> bool:
        """Start a background tool fetch unless one is already running for this server.

        Args:
            service_path: The server's registry path.
            proxy_pass_url: The server's backend URL.
            trigger: Why the fetch starts, for the log and the metric.

        Returns:
            True if a fetch was started, False if one was already in flight.
        """
        if service_path in self._tool_fetch_in_flight:
            logger.debug(f"Tool fetch already running for {service_path}; skipping {trigger}")
            _record_tool_fetch(trigger, "skipped_in_flight")
            return False
        self._tool_fetch_in_flight.add(service_path)
        task = asyncio.create_task(self._run_tool_fetch(service_path, proxy_pass_url, trigger))
        self._tool_fetch_tasks.add(task)
        task.add_done_callback(self._tool_fetch_tasks.discard)
        return True

    async def _run_tool_fetch(
        self,
        service_path: str,
        proxy_pass_url: str,
        trigger: str,
    ) -> None:
        """Run one tool fetch under the shared semaphore, then clear the in-flight mark."""
        try:
            async with self._tool_fetch_semaphore:
                started = monotonic()
                result = await self._update_tools_background(service_path, proxy_pass_url)
                duration_ms = (monotonic() - started) * 1000
                _record_tool_fetch(trigger, result or "failed", duration_ms)
        finally:
            self._tool_fetch_in_flight.discard(service_path)

    async def _check_single_service(
        self, client: httpx.AsyncClient, service_path: str, server_info: dict
    ) -> bool:
        """Check a single service and return True if status changed."""

        previous_status = self.server_health_status.get(service_path, HealthStatus.UNKNOWN)

        # Local (stdio) servers run on the user's machine — registry has nothing
        # to probe. Don't update last_check_time: there's no real check, and
        # showing "checked just now" misleads operators. Defensively clear any
        # stale timestamp from a previous remote→local conversion (the edit
        # endpoint blocks type changes today, but direct DB manipulation could
        # leave one behind).
        if server_info.get("deployment") == DeploymentType.LOCAL:
            new_status: str = HealthStatus.LOCAL
            self.server_health_status[service_path] = new_status
            self.server_last_check_time.pop(service_path, None)
            return previous_status != new_status

        proxy_pass_url = server_info.get("proxy_pass_url")
        new_status = previous_status

        # Resolve+cache an OAuth2 client_credentials bearer (no-op unless
        # auth_scheme == 'oauth') so the synchronous header builder attaches it
        # to both the liveness probe and any triggered tool fetch.
        #
        # An 'oauth' scheme with no usable backend_oauth is reported by NAME rather than
        # probed. Registration is two-step -- POST the server, then PUT /oauth-config --
        # so a failed or abandoned second step leaves exactly this state legitimately.
        # Probing anyway produces a generic transport failure, and the only record of the
        # real cause is a log line the operator never sees, so the server looks broken for
        # an unrelated reason. This is the one misconfiguration the registry can name with
        # certainty before making a request.
        if (server_info.get("auth_scheme") or "none") == "oauth":
            bo = server_info.get("backend_oauth") or {}
            if not bo.get("token_url") or not bo.get("client_id"):
                new_status = "unhealthy: backend OAuth not configured"
                self.server_health_status[service_path] = new_status
                self.server_last_check_time[service_path] = datetime.now(UTC)
                return previous_status != new_status
        server_info = await _with_backend_oauth(server_info)

        if _discovery_identity_unconnected(server_info):
            new_status = DISCOVERY_IDENTITY_UNCONNECTED
            self.server_health_status[service_path] = new_status
            self.server_last_check_time[service_path] = datetime.now(UTC)
            return previous_status != new_status

        try:
            # Try to reach the service endpoint using transport-aware checking
            is_healthy, status_detail = await self._check_server_endpoint_transport_aware(
                client, proxy_pass_url, server_info
            )

            if is_healthy:
                new_status = status_detail  # Could be "healthy" or "healthy-auth-expired"

                # Only a fully healthy server gets a tool fetch, never auth-expired.
                if status_detail == HealthStatus.HEALTHY:
                    fetch_trigger = self._tool_fetch_trigger(
                        service_path, previous_status, server_info
                    )
                    if fetch_trigger:
                        self._schedule_tool_fetch(service_path, proxy_pass_url, fetch_trigger)
            else:
                new_status = status_detail  # Detailed error message from transport check

        except httpx.TimeoutException:
            new_status = HealthStatus.UNHEALTHY_TIMEOUT
        except httpx.ConnectError:
            new_status = HealthStatus.UNHEALTHY_CONNECTION_ERROR
        except Exception as e:
            new_status = _status_for_exception(e)

        # Update status and timestamp
        self.server_health_status[service_path] = new_status
        self.server_last_check_time[service_path] = datetime.now(UTC)

        # Return True if status changed
        return previous_status != new_status

    def _build_headers_for_server(
        self,
        server_info: dict,
        destination_url: str | None = None,
        include_session_id: bool = False,
    ) -> dict[str, str]:
        """Build health headers only after validating the exact destination.

        Missing, malformed, blocked, or built-in-identity-mismatched destinations
        return protocol/session headers only. Validation happens before adding
        plaintext server headers or decrypting any stored custom/auth credential.
        """
        import uuid

        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if include_session_id:
            headers["Mcp-Session-Id"] = str(uuid.uuid4())
            logger.debug("Generated MCP health session identifier")

        if not destination_url:
            logger.warning(
                f"Health server headers withheld service={server_info.get('path') or server_info.get('service_path') or 'unknown'} destination=[missing] reason=missing URL",
            )
            return headers

        entity_path = server_info.get("path") or server_info.get("service_path")
        registered_target = server_info.get("proxy_pass_url")
        try:
            profile = proxy_profile_for_entity_target(
                "mcp_server",
                entity_path,
                registered_target,
                destination_url,
            )
            validate_url(destination_url, profile=profile)
        except UrlValidationError:
            logger.warning(
                f"Health server headers withheld service={entity_path or 'unknown'} destination={redact_url(destination_url)} reason=security policy",
            )
            return headers
        except Exception as exc:  # pragma: no cover - defensive fail-closed
            logger.warning(
                f"Health server headers withheld service={entity_path or 'unknown'} destination={redact_url(destination_url)} validation_type={type(exc).__name__}",
            )
            return headers

        from ..services.openapi_ownership import admission_headers

        headers.update(admission_headers(entity_path, registered_target, destination_url))

        server_headers = server_info.get("headers", [])
        if isinstance(server_headers, list):
            for header_dict in server_headers:
                if isinstance(header_dict, dict):
                    headers.update(header_dict)
                    logger.debug(
                        f"Added health header names={sorted(str(name) for name in header_dict)}",
                    )

        encrypted_custom = server_info.get("custom_headers_encrypted")
        if encrypted_custom:
            from ..utils.credential_encryption import decrypt_custom_headers

            decrypted = decrypt_custom_headers(encrypted_custom)
            for entry in decrypted:
                headers[entry["name"]] = entry["value"]
            logger.debug(
                f"Merged encrypted health headers count={len(decrypted):d} names={sorted(entry['name'] for entry in decrypted)}",
            )

        # A pre-resolved OAuth bearer (client_credentials OR a borrowed per-user
        # discovery-identity token) is the only credential when present; set by the
        # async caller (backend_oauth.with_bearer), whose tiers bow out when an
        # explicit static auth_scheme exists. Gated by the destination check above.
        #
        # ALWAYS 'Authorization' -- never auth_header_name. See the matching note
        # in core/mcp_client.py: inheriting an api_key server's 'X-API-Key' would
        # emit `X-API-Key: Bearer <oauth-token>`, which no upstream reads correctly.
        resolved_bearer = server_info.get(_BACKEND_OAUTH_TOKEN_KEY)
        if resolved_bearer:
            headers["Authorization"] = f"Bearer {resolved_bearer}"
            logger.debug("Added resolved OAuth bearer header to health request")
            return headers
        auth_scheme = server_info.get("auth_scheme", "none")
        encrypted_credential = server_info.get("auth_credential_encrypted")
        if auth_scheme != "none" and encrypted_credential:
            from ..utils.credential_encryption import decrypt_credential

            credential = decrypt_credential(encrypted_credential)
            if credential:
                if auth_scheme == "bearer":
                    header_name = server_info.get("auth_header_name", "Authorization")
                    headers[header_name] = f"Bearer {credential}"
                    logger.debug("Added bearer auth header to health request")
                elif auth_scheme == "api_key":
                    header_name = server_info.get("auth_header_name", "X-API-Key")
                    headers[header_name] = credential
                    logger.debug(f"Added API-key health header name={header_name}")
            else:
                logger.warning(f"Health credential decryption failed service={entity_path}")
        return headers

    async def _read_discover_response(
        self,
        response: httpx.Response,
    ) -> dict | None:
        """Read a server/discover response until it holds a JSON-RPC answer.

        Stops at the first complete answer or MAX_DISCOVER_RESPONSE_BYTES, so
        an SSE response that stays open cannot hold the probe.

        Args:
            response: The streamed response.

        Returns:
            The parsed JSON-RPC response, or None.
        """
        body = b""
        async for chunk in response.aiter_bytes():
            body += chunk
            message = _parse_jsonrpc_response(body)
            if message is not None:
                return message
            if len(body) >= MAX_DISCOVER_RESPONSE_BYTES:
                break
        return _parse_jsonrpc_response(body)

    def _is_known_legacy_endpoint(
        self,
        server_path: str,
        endpoint: str,
    ) -> bool:
        """Whether this server recently answered server/discover as handshake-era.

        An entry for a different endpoint (the server's URL changed) or an
        expired entry is dropped and does not count.
        """
        entry = self._legacy_mcp_endpoints.get(server_path)
        if entry is None:
            return False
        cached_endpoint, expires_at = entry
        if cached_endpoint != endpoint or time() >= expires_at:
            self._legacy_mcp_endpoints.pop(server_path, None)
            return False
        return True

    def _remember_legacy_endpoint(
        self,
        server_path: str,
        endpoint: str,
    ) -> None:
        """Record that this server answered server/discover as handshake-era."""
        self._legacy_mcp_endpoints[server_path] = (
            endpoint,
            time() + LEGACY_MCP_ERA_CACHE_SECONDS,
        )
        # Log the redacted endpoint only: server_path comes from a record loaded
        # with credentials, and CodeQL treats every value from it as sensitive.
        logger.debug(
            f"Remembering handshake-era answer for {LEGACY_MCP_ERA_CACHE_SECONDS}s "
            f"endpoint={redact_url(endpoint)}"
        )

    def _forget_legacy_endpoint(
        self,
        server_path: str | None,
    ) -> None:
        """Drop the handshake-era entry, so the next check sends server/discover."""
        if server_path and self._legacy_mcp_endpoints.pop(server_path, None) is not None:
            logger.debug("Forgot a handshake-era entry after an unhealthy result")

    async def _send_server_discover(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
    ) -> bool | None:
        """Send server/discover and classify the answer.

        Returns:
            True for a modern server, False for any other answer or failure,
            None for a 401 or 403 (the server's era is still unknown).
        """
        extra_headers, payload = _server_discover_request()
        probe_headers = {**headers, **extra_headers}
        try:
            async with client.stream(
                "POST",
                endpoint,
                headers=probe_headers,
                content=payload,
                follow_redirects=True,
                timeout=httpx.Timeout(settings.health_check_timeout_seconds),
            ) as response:
                status = response.status_code
                if status in (401, 403):
                    logger.debug(
                        f"server/discover probe got status={status} endpoint={redact_url(endpoint)}; "
                        "using the legacy probe for its auth handling"
                    )
                    return None
                message = await self._read_discover_response(response)
        except Exception as e:
            logger.debug(
                f"server/discover probe failed endpoint={redact_url(endpoint)} type={type(e).__name__}"
            )
            return False

        is_modern = _is_modern_mcp_answer(message)
        logger.debug(
            f"server/discover probe endpoint={redact_url(endpoint)} status={status} modern={is_modern}"
        )
        return is_modern

    async def _probe_server_discover(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
        server_path: str | None = None,
    ) -> bool:
        """Check whether the endpoint is a live MCP 2026-07-28 server.

        Sends server/discover on the same guarded client and headers the
        legacy probe uses. Never decides "unhealthy" by itself: any failure,
        auth error or non-modern answer returns False, and the caller falls
        back to the initialize + ping probe unchanged.

        With a server_path, a handshake-era answer (or no answer) is
        remembered for LEGACY_MCP_ERA_CACHE_SECONDS, and later checks skip
        server/discover until the entry expires or the legacy probe fails.
        A 401 or 403 is not remembered, since it says nothing about the era.

        Args:
            client: The guarded httpx client.
            endpoint: The exact MCP endpoint, already validated.
            headers: Headers built for this exact destination.
            server_path: The server's registry path, the cache key.

        Returns:
            True when the server answered as a modern MCP server.
        """
        if server_path and self._is_known_legacy_endpoint(server_path, endpoint):
            logger.debug(
                f"Skipping server/discover for {redact_url(endpoint)}: "
                "answered as handshake-era recently"
            )
            return False

        is_modern = await self._send_server_discover(client, endpoint, headers)
        if is_modern is False and server_path:
            self._remember_legacy_endpoint(server_path, endpoint)
        return is_modern is True

    async def _initialize_mcp_session(
        self, client: httpx.AsyncClient, endpoint: str, headers: dict[str, str]
    ) -> str | None:
        """
        Initialize an MCP session and retrieve the session ID from the server.

        Args:
            client: httpx AsyncClient instance
            endpoint: The MCP endpoint URL
            headers: Headers to send with the request

        Returns:
            Session ID string if successful, None otherwise
        """
        session_id, _ = await self._initialize_mcp_session_with_status(client, endpoint, headers)
        return session_id

    async def _initialize_mcp_session_with_status(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
    ) -> tuple[str | None, int | None]:
        """Initialize an MCP session and report the HTTP status of a failed attempt.

        Args:
            client: httpx AsyncClient instance
            endpoint: The MCP endpoint URL
            headers: Headers to send with the request

        Returns:
            (session_id, None) on success, (None, status_code) when the server
            answered with a non-2xx status, and (None, None) when the request
            itself failed.
        """
        import uuid

        try:
            # Send initialize request without session ID
            # The server will generate and return a session ID in the response header
            init_headers = headers.copy()

            initialize_payload = {
                "jsonrpc": "2.0",
                "id": "0",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "mcp-gateway-registry", "version": "1.0.0"},
                },
            }

            # Streamed: a streamable-http server can hold the connection open (SSE/
            # chunked) past the initialize response, and .post() would block reading
            # the full body even though the headers we need already arrived.
            async with client.stream(
                "POST",
                endpoint,
                headers=init_headers,
                json=initialize_payload,
                timeout=httpx.Timeout(5.0),
                follow_redirects=True,
            ) as response:
                # Check if initialize succeeded
                if response.status_code not in [200, 201]:
                    logger.warning(
                        f"MCP initialize failed endpoint={redact_url(endpoint)} status={response.status_code}",
                    )
                    return None, response.status_code

                # Get session ID from response headers (server-generated)
                server_session_id = response.headers.get("Mcp-Session-Id") or response.headers.get(
                    "mcp-session-id"
                )

        except Exception as e:
            logger.warning(
                f"MCP initialize failed for {redact_url(endpoint)} type={type(e).__name__}"
            )
            return None, None

        await self._send_initialized_notification(client, endpoint, headers, server_session_id)

        if server_session_id:
            logger.debug(f"Server returned session ID: {server_session_id}")
            return server_session_id, None

        # If server doesn't return a session ID, generate one for stateless servers
        client_session_id = str(uuid.uuid4())
        logger.debug(
            f"Server did not return session ID, using client-generated: {client_session_id}"
        )
        return client_session_id, None

    async def _send_initialized_notification(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
        server_session_id: str | None,
    ) -> None:
        """Complete the MCP handshake by sending notifications/initialized.

        The MCP lifecycle requires this notification after a successful
        initialize. Servers that enforce it reject the following ping with
        404 Session not found until it arrives (issue #1817).

        Best effort: a server that rejects the notification or a network error
        is logged and does not fail the check, so lenient servers keep their
        current result and the ping that follows decides health.

        Args:
            client: httpx AsyncClient instance
            endpoint: The MCP endpoint URL
            headers: Headers sent with initialize
            server_session_id: Session ID the server issued, or None for a
                stateless server (no Mcp-Session-Id header is sent then)
        """
        notify_headers = headers.copy()
        if server_session_id:
            notify_headers["Mcp-Session-Id"] = server_session_id

        try:
            # Streamed for the same reason as initialize: only the status is needed.
            async with client.stream(
                "POST",
                endpoint,
                headers=notify_headers,
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                timeout=httpx.Timeout(5.0),
                follow_redirects=True,
            ) as response:
                if response.status_code >= 400:
                    logger.debug(
                        f"MCP initialized notification rejected endpoint={redact_url(endpoint)} "
                        f"status={response.status_code}"
                    )
        except Exception as e:
            logger.debug(
                f"MCP initialized notification failed endpoint={redact_url(endpoint)} "
                f"type={type(e).__name__}"
            )

    async def _try_ping_without_auth(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        server_info: dict | None = None,
        accept_unknown_session: bool = False,
    ) -> bool:
        """
        Try a simple ping without authentication headers.
        Used as fallback when auth fails to determine if server is reachable.

        Args:
            client: httpx AsyncClient instance
            endpoint: The MCP endpoint URL to ping
            server_info: The server record. An OpenAPI MCP server's hub refuses
                any call without its admission marker, which is a routing proof
                rather than a credential, so the ping still sends it. Without
                it the hub answers 401, and a missing hub would read as healthy.
            accept_unknown_session: Also count a JSON 404 "Session not found" as
                reachable. Only callers that then report HEALTHY_AUTH_EXPIRED set
                it: the 404 proves an MCP server answered, not that it works, so
                it must never produce a fully healthy status.

        Returns:
            bool: True if server responds (indicating it's reachable but auth expired)
        """
        import uuid

        from ..services.openapi_ownership import admission_headers

        try:
            # Minimal headers without auth but with session ID (required by some servers)
            headers = {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Mcp-Session-Id": str(uuid.uuid4()),
            }
            info = server_info or {}
            headers.update(
                admission_headers(
                    info.get("path") or info.get("service_path"),
                    info.get("proxy_pass_url"),
                    endpoint,
                )
            )
            ping_payload = '{ "jsonrpc": "2.0", "id": "0", "method": "ping" }'

            response = await client.post(
                endpoint,
                headers=headers,
                content=ping_payload,
                timeout=httpx.Timeout(5.0),
                follow_redirects=True,
            )

            # Check if we get any valid response (even auth errors indicate server is up).
            if response.status_code in [200, 400, 401, 403]:
                logger.info(
                    f"Ping without auth succeeded for {redact_url(endpoint)} - server is reachable but auth may have expired"
                )
                return True
            # A 404 that rejects the random session id is also a live MCP server: the
            # Streamable HTTP spec answers an unknown Mcp-Session-Id with 404, and some
            # servers check the session before they ask for credentials. The caller
            # opts in only when it reports HEALTHY_AUTH_EXPIRED, never HEALTHY.
            if accept_unknown_session and _is_unknown_session_response(response):
                logger.info(
                    f"Ping without auth reached {redact_url(endpoint)}: 404 Session not found "
                    "(server checks the session before credentials)"
                )
                return True
            else:
                logger.warning(
                    f"Ping without auth failed for {redact_url(endpoint)}: Status {response.status_code}"
                )
                return False

        except Exception as e:
            logger.warning(
                f"Ping without auth failed for {redact_url(endpoint)}: {type(e).__name__}"
            )
            return False

    async def _probe_mcp_endpoint(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        headers: dict[str, str],
        payload: str,
    ) -> httpx.Response:
        """POST an MCP probe and return the response with its head available.

        Streamed, not buffered. A streamable-http server may answer with
        Content-Type: text/event-stream and hold the connection open past the
        response we care about; client.post() blocks until that body completes
        and burns the whole health-check timeout. Only the response head is
        needed -- except on a 400, the sole status whose body decides health
        (the JSON-RPC -32600 check in _is_mcp_endpoint_healthy_streamable). A
        400 is a finite error response that closes normally, so reading it is
        safe.

        Args:
            client: httpx AsyncClient instance
            endpoint: The MCP endpoint URL
            headers: Headers to send with the request
            payload: Raw JSON-RPC request body

        Returns:
            The response. Its body is read only when the status is 400.
        """
        async with client.stream(
            "POST",
            endpoint,
            headers=headers,
            content=payload,
            follow_redirects=True,
            timeout=httpx.Timeout(settings.health_check_timeout_seconds),
        ) as response:
            if response.status_code == 400:
                await response.aread()
            return response

    async def _check_server_endpoint_transport_aware(
        self,
        client: httpx.AsyncClient,
        proxy_pass_url: str,
        server_info: dict,
    ) -> tuple[bool, str]:
        """Check server endpoint using transport-aware logic.

        An unhealthy result drops the server's handshake-era entry, so the
        next check asks server/discover again. A modern server that was down
        when it was first probed is then recognized once it is back.

        Returns:
            tuple[bool, str]: (is_healthy, status_detail)
        """
        is_healthy, status_detail = await self._check_transport_endpoints(
            client, proxy_pass_url, server_info
        )
        if not is_healthy:
            self._forget_legacy_endpoint(_health_server_path(server_info))
        return is_healthy, status_detail

    async def _check_transport_endpoints(
        self,
        client: httpx.AsyncClient,
        proxy_pass_url: str,
        server_info: dict,
    ) -> tuple[bool, str]:
        """Run the transport-aware probes for one server.

        Returns:
            tuple[bool, str]: (is_healthy, status_detail)
        """
        if not proxy_pass_url:
            return False, HealthStatus.UNHEALTHY_MISSING_PROXY_URL

        # Fail closed on SSRF before any credential decryption or header build:
        # a proxy_pass_url that resolves to a private/metadata target (or uses a
        # disallowed scheme) must never receive the server's decrypted
        # credentials. This validates the URL up front; the guarded client used
        # for the actual request additionally pins the resolved public IP so the
        # host cannot rebind to a private address after this check.
        try:
            entity_path = server_info.get("path") or server_info.get("service_path")
            registered_target = server_info.get("proxy_pass_url")
            profile = proxy_profile_for_entity_target(
                "mcp_server", entity_path, registered_target, proxy_pass_url
            )
            validate_url(proxy_pass_url, profile=profile)
            # A privileged profile selected from the registered built-in base
            # must not validate a different actual override URL. Check both
            # optional transports before any credential is decrypted.
            for field_name in ("mcp_endpoint", "sse_endpoint"):
                outbound_url = server_info.get(field_name)
                if not outbound_url:
                    continue
                outbound_profile = proxy_profile_for_entity_target(
                    "mcp_server", entity_path, registered_target, outbound_url
                )
                validate_url(outbound_url, profile=outbound_profile)
        except UrlValidationError as e:
            if _is_dns_failure(e):
                logger.warning(
                    f"Health check could not resolve the host of {redact_url(proxy_pass_url)} "
                    "(credentials NOT sent)",
                )
                return False, HealthStatus.UNHEALTHY_HOST_NOT_RESOLVED
            logger.warning(
                f"Health check blocked by SSRF guard for {redact_url(proxy_pass_url)} (credentials NOT sent)",
            )
            return False, HealthStatus.UNHEALTHY_URL_BLOCKED

        # Get transport information from server_info
        supported_transports = server_info.get("supported_transports", ["streamable-http"])

        # If URL already has transport endpoint, use it directly
        # BUT skip this shortcut for streamable-http to ensure proper POST ping is used
        has_transport_in_url = (
            proxy_pass_url.endswith("/mcp")
            or proxy_pass_url.endswith("/sse")
            or "/mcp/" in proxy_pass_url
            or "/sse/" in proxy_pass_url
        )

        if has_transport_in_url and "streamable-http" not in supported_transports:
            logger.info(f"[TRACE] Found transport endpoint in URL: {redact_url(proxy_pass_url)}")
            logger.info(
                f"[TRACE] URL contains /mcp: {'/mcp' in proxy_pass_url}, URL contains /sse: {'/sse' in proxy_pass_url}"
            )
            try:
                # Build headers including server-specific headers
                headers = self._build_headers_for_server(
                    server_info,
                    destination_url=proxy_pass_url,
                )
                # For SSE endpoints, use a shorter timeout since they start streaming immediately
                if proxy_pass_url.endswith("/sse") or "/sse/" in proxy_pass_url:
                    logger.info("[TRACE] Detected SSE endpoint in URL, using SSE-specific handling")
                    timeout = httpx.Timeout(connect=5.0, read=2.0, write=5.0, pool=5.0)
                    try:
                        response = await client.get(
                            proxy_pass_url, headers=headers, follow_redirects=True, timeout=timeout
                        )
                        if self._is_mcp_endpoint_healthy(response):
                            return True, HealthStatus.HEALTHY
                        return False, HealthStatus.UNHEALTHY_ENDPOINT_CHECK_FAILED
                    except (TimeoutError, httpx.TimeoutException) as e:
                        # For SSE endpoints, timeout while reading streaming response is normal after getting 200 OK
                        logger.debug(
                            f"SSE endpoint {redact_url(proxy_pass_url)} timed out while streaming (expected) type={type(e).__name__}"
                        )
                        # If we can extract status code from response, check if it was 200
                        if hasattr(e, "response") and e.response and e.response.status_code == 200:
                            logger.debug(
                                f"SSE endpoint {redact_url(proxy_pass_url)} returned 200 OK before timeout - considering healthy"
                            )
                            return True, HealthStatus.HEALTHY
                        # For SSE, timeout after initial connection usually means server is responding
                        return True, HealthStatus.HEALTHY
                    except Exception as e:
                        logger.warning(
                            f"SSE endpoint {redact_url(proxy_pass_url)} failed with exception: {type(e).__name__}"
                        )
                        return False, _status_for_exception(e)
                else:
                    logger.info(
                        "[TRACE] Detected MCP endpoint in URL, using standard HTTP handling"
                    )
                    response = await client.get(
                        proxy_pass_url, headers=headers, follow_redirects=True
                    )

                    # Check for auth failures first
                    if response.status_code in [401, 403]:
                        logger.info(
                            f"[TRACE] Auth failure detected status={response.status_code} endpoint={redact_url(proxy_pass_url)}; trying ping without auth",
                        )
                        if await self._try_ping_without_auth(
                            client,
                            proxy_pass_url,
                            server_info,
                            accept_unknown_session=True,
                        ):
                            return True, HealthStatus.HEALTHY_AUTH_EXPIRED
                        else:
                            return False, "unhealthy: auth failed and ping without auth failed"

                    if self._is_mcp_endpoint_healthy(response):
                        return True, HealthStatus.HEALTHY
                    else:
                        return False, f"unhealthy: status {response.status_code}"
            except Exception as e:
                logger.warning(
                    f"Health check failed for {redact_url(proxy_pass_url)}: {type(e).__name__}"
                )
                return False, _status_for_exception(e)

        # Skip health checks for stdio transport (as requested)
        if supported_transports == ["stdio"]:
            logger.info(
                f"[TRACE] Skipping health check for stdio transport: {redact_url(proxy_pass_url)}"
            )
            return True, HealthStatus.UNKNOWN

        # Try endpoints based on supported transports, prioritizing streamable-http
        logger.info(f"[TRACE] No transport endpoint in URL: {redact_url(proxy_pass_url)}")
        logger.info(f"[TRACE] Supported transports: {supported_transports}")

        # Try streamable-http first (default preference)
        if "streamable-http" in supported_transports:
            logger.info("[TRACE] Trying streamable-http transport")
            # Resolve the exact endpoint before building any credential headers.
            # Priority: explicit mcp_endpoint > URL detection > append /mcp
            endpoint = get_endpoint_url_from_server_info(
                server_info, transport_type="streamable-http"
            )
            headers = self._build_headers_for_server(
                server_info,
                destination_url=endpoint,
                include_session_id=False,
            )
            logger.info(f"[TRACE] Resolved streamable-http endpoint: {redact_url(endpoint)}")

            # Step 0: an MCP 2026-07-28 server has no initialize handshake. If it
            # answers server/discover as a modern server, it is healthy. Any other
            # answer falls through to the handshake-era probe below, unchanged.
            if await self._probe_server_discover(
                client, endpoint, headers, server_path=_health_server_path(server_info)
            ):
                logger.info(
                    f"Health check succeeded at {redact_url(endpoint)} "
                    f"(server/discover, MCP {MODERN_MCP_PROTOCOL_VERSION})"
                )
                return True, HealthStatus.HEALTHY

            try:
                # Step 1: Initialize session to get session ID
                logger.info(
                    f"[TRACE] Initializing MCP session for endpoint: {redact_url(endpoint)}"
                )
                session_id, init_status = await self._initialize_mcp_session_with_status(
                    client, endpoint, headers
                )

                # If initialize failed, check if it was due to auth (401/403)
                # Try ping without auth before giving up
                if not session_id:
                    logger.warning(
                        f"Failed to initialize MCP session for {redact_url(endpoint)}, trying ping without auth"
                    )
                    # A session 404 proves only that an MCP server answered, so it
                    # counts only when initialize was refused for its credentials,
                    # which reports HEALTHY_AUTH_EXPIRED below, never HEALTHY.
                    if await self._try_ping_without_auth(
                        client,
                        endpoint,
                        server_info,
                        accept_unknown_session=init_status in (401, 403),
                    ):
                        # Reachable, but it refused the gateway's credentials (or
                        # their absence): report that, so callers that need a
                        # working credential, such as virtual servers, can tell
                        # (issues #167 and #2079).
                        if init_status in (401, 403):
                            return True, HealthStatus.HEALTHY_AUTH_EXPIRED
                        return True, HealthStatus.HEALTHY
                    else:
                        return (
                            False,
                            "unhealthy: session initialization failed and ping without auth failed",
                        )

                # Step 2: Add session ID to headers for ping
                headers["Mcp-Session-Id"] = session_id
                ping_payload = '{ "jsonrpc": "2.0", "id": "0", "method": "ping" }'

                logger.info(f"[TRACE] Sending ping to endpoint: {redact_url(endpoint)}")
                logger.debug(f"Health request header names={sorted(headers)}")
                response = await self._probe_mcp_endpoint(client, endpoint, headers, ping_payload)
                logger.info(f"[TRACE] Response status: {response.status_code}")

                # Check for auth failures first
                if response.status_code in [401, 403]:
                    logger.info(
                        f"[TRACE] Auth failure detected ({response.status_code}) for {redact_url(endpoint)}, trying ping without auth"
                    )
                    if await self._try_ping_without_auth(
                        client,
                        endpoint,
                        server_info,
                        accept_unknown_session=True,
                    ):
                        # Reachable, but the request was refused for its credentials.
                        # healthy-auth-expired still routes (get_healthy_statuses),
                        # and per-user egress credentials now come from the egress
                        # broker, which ends the #167 workaround (issue #2079).
                        return True, HealthStatus.HEALTHY_AUTH_EXPIRED
                    else:
                        return False, "unhealthy: auth failed and ping without auth failed"

                # Check normal health status
                if self._is_mcp_endpoint_healthy_streamable(response):
                    logger.info(f"Health check succeeded at {redact_url(endpoint)}")
                    return True, HealthStatus.HEALTHY
                else:
                    logger.warning(
                        f"Health check failed for {redact_url(endpoint)}: status={response.status_code}"
                    )
                    return False, f"unhealthy: status {response.status_code}"

            except Exception as e:
                logger.warning(
                    f"Health check failed for {redact_url(endpoint)}: {type(e).__name__}"
                )
                return False, _status_for_exception(e)

        # Fallback to SSE
        if "sse" in supported_transports:
            logger.info("[TRACE] Trying SSE transport")
            try:
                # Resolve SSE endpoint URL using centralized utility
                # Priority: explicit sse_endpoint > URL detection > append /sse
                sse_endpoint = get_endpoint_url_from_server_info(server_info, transport_type="sse")
                logger.info(f"[TRACE] Resolved SSE endpoint: {redact_url(sse_endpoint)}")
                # Build headers including server-specific headers
                headers = self._build_headers_for_server(
                    server_info,
                    destination_url=sse_endpoint,
                )
                # Use shorter timeout for SSE since it starts streaming immediately
                timeout = httpx.Timeout(connect=5.0, read=2.0, write=5.0, pool=5.0)
                response = await client.get(
                    sse_endpoint, headers=headers, follow_redirects=True, timeout=timeout
                )
                if self._is_mcp_endpoint_healthy(response):
                    return True, HealthStatus.HEALTHY
            except (TimeoutError, httpx.TimeoutException) as e:
                # For SSE endpoints, timeout while reading streaming response is normal after getting 200 OK
                logger.info(
                    f"SSE endpoint {redact_url(sse_endpoint)} timed out while streaming (expected) type={type(e).__name__}"
                )
                # If we can extract status code from response, check if it was 200
                if hasattr(e, "response") and e.response and e.response.status_code == 200:
                    logger.info(
                        f"SSE endpoint {redact_url(sse_endpoint)} returned 200 OK before timeout - considering healthy"
                    )
                    return True, HealthStatus.HEALTHY
                # For SSE, timeout after initial connection usually means server is responding
                return True, "healthy"
            except Exception as e:
                logger.error(
                    f"SSE endpoint {redact_url(sse_endpoint)} failed with exception: {type(e).__name__}"
                )
                pass

        # If no specific transports, try default streamable-http then sse
        if not supported_transports or supported_transports == []:
            logger.info("[TRACE] No specific transports defined, trying defaults")
            # Resolve the exact default endpoint before building credentials.
            endpoint = get_endpoint_url_from_server_info(
                server_info, transport_type="streamable-http"
            )
            headers = self._build_headers_for_server(
                server_info,
                destination_url=endpoint,
            )
            logger.info(
                f"[TRACE] Resolved default streamable-http endpoint: {redact_url(endpoint)}"
            )
            # Same modern-server check as the streamable-http path above. The
            # ping below gets 400 -32020 from a 2026-07-28 server (no headers).
            if await self._probe_server_discover(
                client, endpoint, headers, server_path=_health_server_path(server_info)
            ):
                logger.info(
                    f"Health check succeeded at {redact_url(endpoint)} "
                    f"(server/discover, MCP {MODERN_MCP_PROTOCOL_VERSION})"
                )
                return True, HealthStatus.HEALTHY
            ping_payload = '{ "jsonrpc": "2.0", "id": "0", "method": "ping" }'

            try:
                logger.info(f"[TRACE] Trying default endpoint: {redact_url(endpoint)}")
                logger.debug(f"Health request header names={sorted(headers)}")
                response = await self._probe_mcp_endpoint(client, endpoint, headers, ping_payload)
                logger.info(f"[TRACE] Response status: {response.status_code}")
                if self._is_mcp_endpoint_healthy_streamable(response):
                    logger.info(f"Health check succeeded at {redact_url(endpoint)}")
                    return True, HealthStatus.HEALTHY
                else:
                    logger.warning(
                        f"Health check failed for {redact_url(endpoint)}: status={response.status_code}"
                    )
                    return False, f"unhealthy: status {response.status_code}"
            except Exception as e:
                logger.warning(
                    f"Health check failed for {redact_url(endpoint)}: {type(e).__name__}"
                )

            try:
                # Resolve default SSE endpoint using centralized utility
                sse_endpoint = get_endpoint_url_from_server_info(server_info, transport_type="sse")
                logger.info(
                    f"[TRACE] Resolved default SSE endpoint: {redact_url(sse_endpoint)}",
                )
                # Build headers including server-specific headers
                headers = self._build_headers_for_server(
                    server_info,
                    destination_url=sse_endpoint,
                )
                # Use shorter timeout for SSE since it starts streaming immediately
                timeout = httpx.Timeout(connect=5.0, read=2.0, write=5.0, pool=5.0)
                response = await client.get(
                    sse_endpoint, headers=headers, follow_redirects=True, timeout=timeout
                )
                if self._is_mcp_endpoint_healthy(response):
                    return True, HealthStatus.HEALTHY
            except (TimeoutError, httpx.TimeoutException) as e:
                # For SSE endpoints, timeout while reading streaming response is normal after getting 200 OK
                logger.info(
                    f"SSE endpoint {redact_url(sse_endpoint)} timed out while streaming (expected) type={type(e).__name__}"
                )
                # If we can extract status code from response, check if it was 200
                if hasattr(e, "response") and e.response and e.response.status_code == 200:
                    logger.info(
                        f"SSE endpoint {redact_url(sse_endpoint)} returned 200 OK before timeout - considering healthy"
                    )
                    return True, HealthStatus.HEALTHY
                # For SSE, timeout after initial connection usually means server is responding
                return True, "healthy"
            except Exception as e:
                logger.error(
                    f"SSE endpoint {redact_url(sse_endpoint)} failed with exception: {type(e).__name__}"
                )
                pass

        return False, "unhealthy: all transport checks failed"

    def _is_mcp_endpoint_healthy_streamable(self, response) -> bool:
        """
        Determine if a streamable-http MCP endpoint is healthy based on HTTP response.

        For streamable-http MCP endpoints, we consider them healthy if:
        1. HTTP 200 OK - Normal successful response
        2. HTTP 400 Bad Request with JSON-RPC error code -32600

        Args:
            response: httpx.Response object from the health check request

        Returns:
            bool: True if the endpoint is considered healthy, False otherwise
        """
        # HTTP 200 is always healthy
        if response.status_code == 200:
            return True

        # HTTP 400 is healthy only if it has JSON-RPC error code -32600
        if response.status_code == 400:
            try:
                # Parse the JSON response
                response_data = response.json()

                # Check for error dictionary with code -32600 (standard MCP error)
                if isinstance(response_data.get("error"), dict):
                    error = response_data["error"]
                    if isinstance(error.get("code"), int) and error.get("code") == -32600:
                        return True

                # Check for streamable-http no auth specific query parameter error
                if isinstance(response_data.get("error"), str):
                    error_msg = response_data["error"]
                    if "Missing required query parameter: strata_id or instance_id" in error_msg:
                        return True

            except (ValueError, KeyError, TypeError):
                # If we can't parse JSON or the structure is wrong, treat as unhealthy
                pass

        # All other status codes are considered unhealthy
        return False

    def _is_mcp_endpoint_healthy(self, response) -> bool:
        """
        Determine if an MCP endpoint is healthy based on HTTP response.

        For MCP endpoints, we consider them healthy if:
        1. HTTP 200 OK - Normal successful response
        2. HTTP 400 Bad Request with specific JSON-RPC error indicating missing session ID

        The 400 status with "Missing session ID" error is considered healthy because:
        - It proves the MCP endpoint is reachable and functioning
        - The server is properly validating requests according to MCP protocol
        - It's rejecting our basic GET request because we're not providing a session ID
        - This is expected behavior for a working MCP server when accessed without proper session

        Args:
            response: httpx.Response object from the health check request

        Returns:
            bool: True if the endpoint is considered healthy, False otherwise
        """
        # HTTP 200 is always healthy
        if response.status_code == 200:
            return True

        # HTTP 400 is healthy only if it's the expected MCP session error
        if response.status_code == 400:
            try:
                # Parse the JSON response
                response_data = response.json()

                # Check for the specific JSON-RPC error indicating missing session ID
                # This is the expected response from a healthy MCP endpoint when accessed without session
                if (
                    response_data.get("jsonrpc") == "2.0"
                    and response_data.get("id") == "server-error"
                    and isinstance(response_data.get("error"), dict)
                ):
                    error = response_data["error"]
                    if error.get("code") == -32600 and "Missing session ID" in error.get(
                        "message", ""
                    ):
                        return True

            except (ValueError, KeyError, TypeError):
                # If we can't parse JSON or the structure is wrong, treat as unhealthy
                pass

        # All other status codes (404, 500, etc.) are considered unhealthy
        return False

    async def refresh_tools_now(
        self,
        service_path: str,
    ) -> None:
        """Run the tool refresh for one server and return when it is done.

        perform_immediate_health_check starts the same refresh in the background;
        callers that must answer with the new tool list (OpenAPI MCP servers,
        issue #2022) await this instead of polling the record.
        """
        from ..services.server_service import server_service

        server_info = await server_service.get_server_info(service_path)
        if not server_info or not server_info.get("proxy_pass_url"):
            logger.warning(f"Tool refresh skipped for {service_path}: no proxy_pass_url")
            return
        await self._update_tools_background(service_path, server_info["proxy_pass_url"])

    async def _fetch_tools_for_server(
        self,
        service_path: str,
        proxy_pass_url: str,
    ) -> tuple[list[dict] | None, Mapping[str, Any] | None]:
        """Fetch one server's tools and serverInfo, within TOOL_FETCH_TIMEOUT_SECONDS.

        Returns:
            (tool_list, mcp_server_info). tool_list is None when the fetch failed.
        """
        from ..core.mcp_client import mcp_client_service
        from ..services.server_service import server_service

        async with asyncio.timeout(TOOL_FETCH_TIMEOUT_SECONDS):
            # Let the health check's session close first. Some servers (for
            # example currenttime and realserverfaketools) refuse a second
            # concurrent session on the same endpoint.
            await asyncio.sleep(0.5)

            # Credentialed read: the fetch needs transport settings and secrets.
            server_info = await server_service.get_server_info(
                service_path, include_credentials=True
            )
            logger.info(f"Fetching tools from {redact_url(proxy_pass_url)} for {service_path}")
            connection_result = await mcp_client_service.get_mcp_connection_result(
                proxy_pass_url, server_info
            )

        tool_list = connection_result.get("tools") if connection_result else None
        mcp_server_info = connection_result.get("server_info") if connection_result else None
        logger.info(
            f"Tool fetch result for {service_path}: {len(tool_list) if tool_list else 'None'} tools"
        )
        return tool_list, mcp_server_info

    def _add_server_version_fields(
        self,
        service_path: str,
        current_server_info: dict,
        mcp_server_info: Mapping[str, Any] | None,
        updated_server_info: dict,
        discovered_fields: list[str],
    ) -> None:
        """Copy the MCP server's name and version into the update, tracking a version change."""
        if not mcp_server_info:
            return
        current_version = current_server_info.get("mcp_server_version")
        new_version = mcp_server_info.get("version")
        if new_version:
            if current_version and current_version != new_version:
                logger.warning(
                    f"MCP server version change detected for {service_path}: "
                    f"{current_version} -> {new_version}"
                )
                updated_server_info["mcp_server_version_previous"] = current_version
                updated_server_info["mcp_server_version_updated_at"] = datetime.now(UTC).isoformat()
                discovered_fields += [
                    "mcp_server_version_previous",
                    "mcp_server_version_updated_at",
                ]
            updated_server_info["mcp_server_version"] = new_version
            discovered_fields.append("mcp_server_version")
            logger.info(f"Storing MCP server version for {service_path}: {new_version}")
        if mcp_server_info.get("name"):
            updated_server_info["mcp_server_name"] = mcp_server_info["name"]
            discovered_fields.append("mcp_server_name")

    def _build_discovered_update(
        self,
        service_path: str,
        current_server_info: dict,
        tool_list: list[dict],
        mcp_server_info: Mapping[str, Any] | None,
    ) -> tuple[dict, list[str], ToolListChanges] | None:
        """Decide whether a fetched tool list must be saved, and build the update.

        The stored list is hashed every time rather than trusting the stored
        tool_list_hash, because a registrant can write tool_list through the API
        and servers stored before the hash existed have none.

        Returns:
            (updated_server_info, discovered_fields, changes), or None when the
            stored copy already matches and nothing needs writing.
        """
        current_tool_list = current_server_info.get("tool_list") or []
        new_hash = tool_list_hash(tool_list)
        list_changed = tool_list_hash(current_tool_list) != new_hash
        new_version = mcp_server_info.get("version") if mcp_server_info else None
        # A fetch that reports no version is not a version change: nothing new
        # would be stored, and with refresh on it would rewrite every period.
        version_changed = bool(new_version) and (
            current_server_info.get("mcp_server_version") != new_version
        )
        if not (list_changed or version_changed):
            return None

        # Persist only discovery-owned fields. The read above omits credentials
        # and may predate concurrent registration edits.
        updated_server_info = {
            "tool_list": tool_list,
            "num_tools": len(tool_list),
            "num_mcp_app_tools": count_mcp_app_tools(tool_list),
            "tool_list_hash": new_hash,
        }
        discovered_fields = ["tool_list", "num_tools", "num_mcp_app_tools", "tool_list_hash"]
        # The first discovery fills an empty list; that is not a change.
        if list_changed and current_tool_list:
            updated_server_info["tool_list_changed_at"] = datetime.now(UTC).isoformat()
            discovered_fields.append("tool_list_changed_at")

        self._add_server_version_fields(
            service_path,
            current_server_info,
            mcp_server_info,
            updated_server_info,
            discovered_fields,
        )
        changes = compare_tool_lists(current_tool_list, tool_list)
        return updated_server_info, discovered_fields, changes

    async def _warn_on_removed_blocked_tools(
        self,
        service_path: str,
        removed: list[str],
    ) -> None:
        """Warn when a tool that had a block override disappears from a server.

        Blocks are keyed by tool name. If the server renamed the tool, the new
        name is not blocked, so an operator has to block it again.
        """
        if not removed:
            return
        try:
            from ..services.tool_blocks import blocked_names_for

            blocked = await blocked_names_for(service_path, {})
        except Exception as e:
            logger.debug(f"Could not read tool blocks for {service_path} type={type(e).__name__}")
            return
        removed_blocked = sorted(set(removed) & blocked)
        if removed_blocked:
            logger.warning(
                f"Blocked tools no longer listed by {service_path}: "
                f"{_names_for_log(removed_blocked)}. If the server renamed them, "
                "the new names are not blocked."
            )

    async def _apply_scope_update(
        self,
        service_path: str,
        server_name: str,
        tool_list: list[dict],
        changes: ToolListChanges,
        first_discovery: bool,
    ) -> None:
        """Update scopes for the server's tool names, only when those names changed.

        update_server_scopes reloads the auth server, so a description-only
        change skips it.
        """
        if not (first_discovery or changes.names_changed):
            return
        try:
            from ..services.scope_service import update_server_scopes

            tool_names = [tool["name"] for tool in tool_list if "name" in tool]
            await update_server_scopes(service_path, server_name, tool_names)
            logger.info(
                f"Updated scopes for {service_path} with {len(tool_names)} discovered tools"
            )
        except Exception as e:
            logger.error(
                f"Failed to update scopes for {service_path} after tool discovery "
                f"type={type(e).__name__}"
            )

    async def _save_discovered_tools(
        self,
        service_path: str,
        tool_list: list[dict],
        mcp_server_info: Mapping[str, Any] | None,
    ) -> str:
        """Save a fetched tool list when it differs from the stored one.

        Returns:
            "changed" when something was written, "unchanged" otherwise.
        """
        from ..services.server_service import server_service

        current_server_info = await server_service.get_server_info(service_path)
        if not current_server_info:
            return "unchanged"
        update = self._build_discovered_update(
            service_path, current_server_info, tool_list, mcp_server_info
        )
        if update is None:
            return "unchanged"
        updated_server_info, discovered_fields, changes = update

        first_discovery = not current_server_info.get("tool_list")
        if changes.any_change and not first_discovery:
            _log_tool_list_changes(service_path, len(tool_list), changes)
        await server_service.update_server(
            service_path,
            updated_server_info,
            updated_fields=discovered_fields,
        )
        await self._warn_on_removed_blocked_tools(service_path, changes.removed)
        await self._apply_scope_update(
            service_path,
            current_server_info.get("server_name", "Unknown"),
            tool_list,
            changes,
            first_discovery,
        )
        await self.broadcast_health_update(service_path)
        return "changed"

    async def _update_tools_background(
        self,
        service_path: str,
        proxy_pass_url: str,
    ) -> str:
        """Fetch a server's tools and save them if they changed.

        The fetch is bounded by TOOL_FETCH_TIMEOUT_SECONDS. The writes that
        follow are not, so a slow database never leaves the tool list saved but
        the scopes not updated.

        Returns:
            "changed", "unchanged", "failed" or "timeout", for the fetch metric.
        """
        logger.info(f"Starting background tool update for {service_path}")
        try:
            tool_list, mcp_server_info = await self._fetch_tools_for_server(
                service_path, proxy_pass_url
            )
        except TimeoutError:
            logger.warning(f"Tool fetch for {service_path} exceeded {TOOL_FETCH_TIMEOUT_SECONDS}s")
            return "timeout"
        except Exception as e:
            logger.warning(f"Failed to fetch tools for {service_path} type={type(e).__name__}")
            return "failed"
        if tool_list is None:
            return "failed"
        try:
            return await self._save_discovered_tools(service_path, tool_list, mcp_server_info)
        except Exception as e:
            logger.warning(f"Failed to save tools for {service_path} type={type(e).__name__}")
            return "failed"

    async def get_all_health_status(self) -> dict:
        """Get health status for all services.

        Unfiltered: every registered server. A route that serves a user must
        filter the result with server_list_access.
        """
        from ..services.server_service import server_service

        all_servers = await server_service.get_all_servers()

        data = {}
        for path, server_info in all_servers.items():
            data[path] = self._get_service_health_data_fast(path, server_info)

        return data

    async def perform_immediate_health_check(
        self, service_path: str
    ) -> tuple[str, datetime | None]:
        """Perform an immediate health check for a single service."""
        import httpx

        from ..services.server_service import server_service

        server_info = await server_service.get_server_info(service_path, include_credentials=True)
        if not server_info:
            return "error: server not registered", None

        # Local (stdio) servers have no HTTP endpoint to probe. Mirror the
        # background-loop short-circuit so toggling a local server
        # ON doesn't return a misleading 'missing proxy URL' error and doesn't
        # stamp last_check_time (the check never happened). Defensively clear
        # any stale timestamp from a previous remote→local conversion.
        if server_info.get("deployment") == DeploymentType.LOCAL:
            self.server_health_status[service_path] = HealthStatus.LOCAL
            self.server_last_check_time.pop(service_path, None)
            return HealthStatus.LOCAL, None

        proxy_pass_url = server_info.get("proxy_pass_url")

        # Resolve+cache an OAuth2 client_credentials bearer (no-op unless
        # auth_scheme == 'oauth') for the probe and any triggered tool fetch.
        #
        # Same gate as periodic loop(_check_single_service) : report on
        # incomplete backend OAuth config by name rather than probing.
        if (server_info.get("auth_scheme") or "none") == "oauth":
            bo = server_info.get("backend_oauth") or {}
            if not bo.get("token_url") or not bo.get("client_id"):
                new_status = "unhealthy: backend OAuth not configured"
                self.server_health_status[service_path] = new_status
                last_checked_time = datetime.now(UTC)
                self.server_last_check_time[service_path] = last_checked_time
                return new_status, last_checked_time
        server_info = await _with_backend_oauth(server_info)

        # Record check time
        last_checked_time = datetime.now(UTC)
        self.server_last_check_time[service_path] = last_checked_time

        # Same gate as the periodic loop. This is the path the UI's refresh calls, so
        # omitting it here left the card reporting "Healthy, 45 tools" while the loop
        # had already recorded the server as unhealthy -- the operator sees this one.
        if _discovery_identity_unconnected(server_info):
            self.server_health_status[service_path] = DISCOVERY_IDENTITY_UNCONNECTED
            return DISCOVERY_IDENTITY_UNCONNECTED, last_checked_time

        if not proxy_pass_url:
            current_status: str = HealthStatus.UNHEALTHY_MISSING_PROXY_URL
            self.server_health_status[service_path] = current_status
            logger.info(f"Health check skipped for {service_path}: Missing URL.")
            return current_status, last_checked_time

        # Set status to 'checking' before performing the check
        logger.info(
            f"Setting status to '{HealthStatus.CHECKING}' for {service_path} ({redact_url(proxy_pass_url)})..."
        )
        previous_status = self.server_health_status.get(service_path, HealthStatus.UNKNOWN)
        self.server_health_status[service_path] = HealthStatus.CHECKING

        try:
            profile = proxy_profile_for_entity_target("mcp_server", service_path, proxy_pass_url)
            async with guarded_async_client(
                profile=profile,
                timeout=httpx.Timeout(settings.health_check_timeout_seconds),
            ) as client:
                # Use transport-aware endpoint checking
                is_healthy, status_detail = await self._check_server_endpoint_transport_aware(
                    client, proxy_pass_url, server_info
                )

                if is_healthy:
                    current_status = status_detail  # Could be "healthy" or "healthy-auth-expired"
                    logger.info(
                        f"Health check successful for {service_path} ({redact_url(proxy_pass_url)}): {status_detail}"
                    )

                    # Schedule tool list fetch in background only for fully healthy status
                    logger.info(
                        f"DEBUG: Health check status for {service_path}: status_detail='{status_detail}' (type: {type(status_detail)}) vs HealthStatus.HEALTHY='{HealthStatus.HEALTHY}' (type: {type(HealthStatus.HEALTHY)})"
                    )
                    if status_detail == HealthStatus.HEALTHY:
                        logger.info(
                            f"DEBUG: Status detail matches HealthStatus.HEALTHY, triggering background tool update for {service_path}"
                        )
                        self._schedule_tool_fetch(service_path, proxy_pass_url, "manual")
                    elif status_detail == HealthStatus.HEALTHY_AUTH_EXPIRED:
                        logger.warning(
                            f"Auth token expired for {service_path} but server is reachable"
                        )
                    else:
                        logger.info(
                            f"DEBUG: Status detail '{status_detail}' does not match HealthStatus.HEALTHY, NOT triggering background tool update"
                        )

                else:
                    current_status = status_detail  # Detailed error from transport check
                    logger.info(
                        f"Health check failed for {service_path} ({redact_url(proxy_pass_url)}): {status_detail}"
                    )

        except httpx.TimeoutException:
            current_status = HealthStatus.UNHEALTHY_TIMEOUT
            logger.info(f"Health check timeout for {service_path}")
        except httpx.ConnectError:
            current_status = HealthStatus.UNHEALTHY_CONNECTION_ERROR
            logger.info(f"Health check connection failed for {service_path}")
        except Exception as e:
            current_status = _status_for_exception(e)
            logger.error(
                f"ERROR: Unexpected error during health check for {service_path} type={type(e).__name__}"
            )

        # Update the status
        self.server_health_status[service_path] = current_status
        logger.info(f"Final health status for {service_path}: {current_status}")

        # Regenerate nginx configuration if status changed
        if previous_status != current_status:
            try:
                from registry.core.nginx_service import nginx_reload_scheduler

                nginx_reload_scheduler.mark_dirty()
                logger.info(
                    f"Nginx config marked dirty due to status change for {service_path}: {previous_status} -> {current_status}"
                )
            except Exception as e:
                logger.error(
                    f"Failed to mark nginx config dirty after immediate health check type={type(e).__name__}"
                )

        return current_status, last_checked_time

    def _get_service_health_data(self, service_path: str, server_info: dict = None) -> dict:
        """Get health data for a specific service - legacy method, use _get_service_health_data_fast for better performance."""
        return self._get_service_health_data_fast(service_path, server_info or {})

    def _get_service_health_data_fast(self, service_path: str, server_info: dict) -> dict:
        """Get health data for a specific service - optimized version."""

        # Quick enabled check from server_info
        is_enabled = server_info.get("is_enabled", False)
        is_local = server_info.get("deployment") == DeploymentType.LOCAL

        if not is_enabled:
            status = "disabled"
            self.server_health_status[service_path] = "disabled"
        elif is_local:
            # Local (stdio) servers: registry has nothing to probe. Always
            # report LOCAL when enabled, regardless of cached transitional
            # state ('checking', 'unknown', etc.). Without this,
            # disable→enable transitions briefly show 'checking' for a server
            # that's never actually checked.
            status = HealthStatus.LOCAL
            self.server_health_status[service_path] = status
        else:
            # Use cached status, only update if transitioning from disabled
            cached_status = self.server_health_status.get(service_path, "unknown")
            if cached_status == "disabled":
                status = HealthStatus.CHECKING
                self.server_health_status[service_path] = HealthStatus.CHECKING
            else:
                status = cached_status

        # Use pre-fetched server_info instead of calling get_server_info again
        last_checked_dt = self.server_last_check_time.get(service_path)
        last_checked_iso = last_checked_dt.isoformat() if last_checked_dt else None
        num_tools = server_info.get("num_tools", 0) if server_info else 0

        return {"status": status, "last_checked_iso": last_checked_iso, "num_tools": num_tools}


# Global health monitoring service instance
health_service = HealthMonitoringService()
