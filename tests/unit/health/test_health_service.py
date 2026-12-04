"""
Unit tests for registry/health/service.py

Tests the HealthMonitoringService and HighPerformanceWebSocketManager.
"""

import asyncio
import copy
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import WebSocket

from registry.constants import HealthStatus
from registry.health.service import (
    HealthMonitoringService,
    HighPerformanceWebSocketManager,
)
from registry.services.visibility import ServerListAccess
from registry.utils.credential_encryption import strip_credentials_from_dict

# Existing manager tests do not exercise filtering: their connections see every
# server. The per-user filter has its own tests.
SEES_ALL = ServerListAccess(sees_every_server=True)

# =============================================================================
# TEST FIXTURES
# =============================================================================


@pytest.fixture
def mock_websocket():
    """Create a mock WebSocket connection."""
    ws = AsyncMock(spec=WebSocket)
    ws.client = MagicMock()
    ws.client.host = "127.0.0.1"
    ws.accept = AsyncMock()
    ws.send_text = AsyncMock()
    ws.close = AsyncMock()
    return ws


@pytest.fixture
def ws_manager():
    """Create a HighPerformanceWebSocketManager instance."""
    return HighPerformanceWebSocketManager()


@pytest.fixture
def health_service():
    """Create a HealthMonitoringService instance."""
    service = HealthMonitoringService()
    return service


@pytest.fixture
def mock_server_info():
    """Create mock server info."""
    return {
        "server_name": "test-server",
        "proxy_pass_url": "http://localhost:8000/mcp",
        "supported_transports": ["streamable-http"],
        "headers": [{"X-Test-Header": "test-value"}],
        "tool_list": [{"name": "test_tool", "description": "A test tool"}],
        "num_tools": 1,
        "is_enabled": True,
    }


# =============================================================================
# HEADER MASKING TESTS
# =============================================================================


@pytest.mark.unit
class TestHealthHeaderLogging:
    def test_header_builder_logs_names_not_values(self, health_service, caplog):
        server_info = {
            "path": "/test",
            "proxy_pass_url": "https://93.184.216.34/mcp",
            "headers": [{"X-Trace": "query-secret-value"}],
        }
        with caplog.at_level("DEBUG", logger="registry.health.service"):
            headers = health_service._build_headers_for_server(
                server_info,
                destination_url="https://93.184.216.34/mcp",
            )
        assert headers["X-Trace"] == "query-secret-value"
        assert "X-Trace" in caplog.text
        assert "query-secret-value" not in caplog.text


# =============================================================================
# HIGHPERFORMANCEWEBSOCKETMANAGER TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_add_connection_success(ws_manager, mock_websocket):
    """Test adding a WebSocket connection successfully."""
    with patch.object(ws_manager, "_send_initial_status_optimized", new=AsyncMock()):
        success = await ws_manager.add_connection(mock_websocket, SEES_ALL)

        assert success is True
        assert mock_websocket in ws_manager.connections
        assert mock_websocket in ws_manager.connection_metadata
        mock_websocket.accept.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_add_connection_at_capacity(ws_manager, mock_settings):
    """Test adding connection when at capacity limit."""
    # Set low limit for testing
    mock_settings.max_websocket_connections = 1

    with patch("registry.health.service.settings", mock_settings):
        ws1 = AsyncMock(spec=WebSocket)
        ws1.client = MagicMock(host="127.0.0.1")
        ws2 = AsyncMock(spec=WebSocket)
        ws2.client = MagicMock(host="127.0.0.2")

        with patch.object(ws_manager, "_send_initial_status_optimized", new=AsyncMock()):
            # Add first connection - should succeed
            success1 = await ws_manager.add_connection(ws1, SEES_ALL)
            assert success1 is True

            # Add second connection - should fail
            success2 = await ws_manager.add_connection(ws2, SEES_ALL)
            assert success2 is False
            ws2.close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_remove_connection(ws_manager, mock_websocket):
    """Test removing a WebSocket connection."""
    ws_manager.connections.add(mock_websocket)
    ws_manager.connection_metadata[mock_websocket] = {"connected_at": 123456}

    await ws_manager.remove_connection(mock_websocket)

    assert mock_websocket not in ws_manager.connections
    assert mock_websocket not in ws_manager.connection_metadata


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_broadcast_update_no_connections(ws_manager):
    """Test broadcast with no active connections."""
    await ws_manager.broadcast_update("test-path", {"status": "healthy"})
    # Should not raise any errors


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_broadcast_update_rate_limiting(ws_manager, mock_websocket, mock_settings):
    """Test that broadcasts are rate-limited.

    The clock is mocked so the test does not depend on real wall-clock
    timing. Without the mock, a slow CI runner could spend more than the
    rate-limit interval (1s) between the two awaits, the second broadcast
    would go through (clearing pending_updates), and the assertion would
    fail intermittently. This was a known flake on main.
    """
    mock_settings.websocket_broadcast_interval_ms = 1000  # 1 second
    ws_manager.min_broadcast_interval = 1.0

    with (
        patch("registry.health.service.settings", mock_settings),
        patch("registry.health.service.time") as mock_time,
    ):
        # First call sees t=100; second call sees t=100.1 (well within the 1s
        # window). Use a list-driven side_effect so each call to time()
        # returns the next scripted value.
        mock_time.side_effect = [100.0, 100.0, 100.1, 100.1]

        ws_manager.connections.add(mock_websocket)

        # First broadcast should go through (clock=100, last=0, delta=100s > 1s)
        await ws_manager.broadcast_update("test-path", {"status": "healthy"})

        # Immediate second broadcast should be queued (clock=100.1,
        # last=100, delta=0.1s < 1s).
        await ws_manager.broadcast_update("test-path-2", {"status": "unhealthy"})

        # Check that update was queued
        assert "test-path-2" in ws_manager.pending_updates


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_safe_send_message_success(ws_manager, mock_websocket):
    """Test safe message sending."""
    message = "test message"
    result = await ws_manager._safe_send_message(mock_websocket, message)

    assert result is True
    mock_websocket.send_text.assert_awaited_once_with(message)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_safe_send_message_timeout(ws_manager, mock_websocket):
    """Test safe message sending with timeout."""
    mock_websocket.send_text.side_effect = TimeoutError()

    result = await ws_manager._safe_send_message(mock_websocket, "test")

    assert isinstance(result, TimeoutError)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_send_to_connections_optimized(ws_manager):
    """Test optimized sending to multiple connections."""
    # Create mock connections
    connections = []
    for i in range(5):
        ws = AsyncMock(spec=WebSocket)
        ws.client = MagicMock(host=f"127.0.0.{i}")
        connections.append(ws)
        ws_manager.connections.add(ws)
        ws_manager.connection_metadata[ws] = {"list_access": SEES_ALL}

    data = {"test": "data"}

    with patch.object(ws_manager, "_safe_send_message", return_value=True) as mock_send:
        await ws_manager._send_to_connections_optimized(data)

        # Should have sent to all connections
        assert mock_send.call_count == len(connections)


@pytest.mark.unit
def test_ws_manager_get_stats(ws_manager):
    """Test getting WebSocket manager statistics."""
    ws_manager.broadcast_count = 10
    ws_manager.failed_send_count = 2

    stats = ws_manager.get_stats()

    assert stats["active_connections"] == 0
    assert stats["total_broadcasts"] == 10
    assert stats["failed_sends"] == 2


# =============================================================================
# HEALTHMONITORINGSERVICE TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_initialize(health_service):
    """Test health service initialization."""
    with patch.object(health_service, "_run_health_checks", return_value=AsyncMock()):
        await health_service.initialize()

        assert health_service.health_check_task is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_shutdown(health_service):
    """Test health service shutdown."""

    # Create a proper asyncio Task
    async def dummy_task():
        while True:
            await asyncio.sleep(1)

    # Create and immediately cancel the task
    task = asyncio.create_task(dummy_task())
    health_service.health_check_task = task

    # Add mock connections
    mock_ws = AsyncMock(spec=WebSocket)
    mock_ws.close = AsyncMock()
    health_service.websocket_manager.connections.add(mock_ws)

    await health_service.shutdown()

    # Task should be cancelled
    assert task.cancelled()
    mock_ws.close.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_add_websocket_connection(health_service, mock_websocket):
    """Test adding WebSocket connection to health service."""
    with patch.object(
        health_service.websocket_manager, "add_connection", return_value=True
    ) as mock_add:
        success = await health_service.add_websocket_connection(mock_websocket, SEES_ALL)

        assert success is True
        mock_add.assert_awaited_once_with(mock_websocket, SEES_ALL)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_remove_websocket_connection(health_service, mock_websocket):
    """Test removing WebSocket connection from health service."""
    with patch.object(health_service.websocket_manager, "remove_connection") as mock_remove:
        await health_service.remove_websocket_connection(mock_websocket)

        mock_remove.assert_awaited_once_with(mock_websocket)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_broadcast_health_update_no_connections(health_service):
    """Test broadcasting health update with no connections."""
    # Should not raise any errors
    await health_service.broadcast_health_update()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_broadcast_health_update_specific_service(
    health_service, mock_server_info
):
    """Test broadcasting health update for specific service."""
    service_path = "/test-server"

    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_server_info = AsyncMock(return_value=mock_server_info)

        # Add a mock connection
        mock_ws = AsyncMock(spec=WebSocket)
        health_service.websocket_manager.connections.add(mock_ws)

        with patch.object(health_service.websocket_manager, "broadcast_update") as mock_broadcast:
            await health_service.broadcast_health_update(service_path)

            mock_broadcast.assert_awaited_once()
            # Check that service_path was passed
            args = mock_broadcast.call_args
            assert args[0][0] == service_path


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_get_cached_health_data(health_service):
    """Test getting cached health data."""
    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_all_servers = AsyncMock(
            return_value={"/test-server": {"server_name": "test", "proxy_pass_url": "http://test"}}
        )

        data = await health_service._get_cached_health_data()

        assert isinstance(data, dict)
        assert "/test-server" in data


@pytest.mark.unit
def test_health_service_get_websocket_stats(health_service):
    """Test getting WebSocket statistics."""
    health_service.websocket_manager.broadcast_count = 5

    stats = health_service.get_websocket_stats()

    assert "active_connections" in stats
    assert "total_broadcasts" in stats


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_transport_aware_healthy(
    health_service, mock_server_info
):
    """Test checking server endpoint that is healthy."""
    proxy_url = "http://localhost:8000/mcp"

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__.return_value = mock_response
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    with patch.object(health_service, "_initialize_mcp_session", return_value="session-123"):
        is_healthy, status = await health_service._check_server_endpoint_transport_aware(
            mock_client, proxy_url, mock_server_info
        )

        assert is_healthy is True
        assert status == HealthStatus.HEALTHY


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_missing_url(health_service, mock_server_info):
    """Test checking server endpoint with missing URL."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    is_healthy, status = await health_service._check_server_endpoint_transport_aware(
        mock_client, "", mock_server_info
    )

    assert is_healthy is False
    assert status == HealthStatus.UNHEALTHY_MISSING_PROXY_URL


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_stdio_transport(
    health_service, mock_server_info
):
    """Test checking server with stdio transport (should skip check)."""
    mock_server_info["supported_transports"] = ["stdio"]
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    is_healthy, status = await health_service._check_server_endpoint_transport_aware(
        mock_client, "http://localhost:8000", mock_server_info
    )

    assert is_healthy is True
    assert status == HealthStatus.UNKNOWN


@pytest.mark.unit
def test_health_service_build_headers_for_server(health_service, mock_server_info):
    """Test building headers for server requests."""
    with patch("registry.health.service.validate_url", return_value=["93.184.216.34"]):
        headers = health_service._build_headers_for_server(
            mock_server_info,
            destination_url=mock_server_info["proxy_pass_url"],
        )

    assert "Accept" in headers
    assert "Content-Type" in headers
    assert headers["X-Test-Header"] == "test-value"


@pytest.mark.unit
def test_health_service_build_headers_with_session_id(health_service, mock_server_info):
    """Test building headers with session ID."""
    with patch("registry.health.service.validate_url", return_value=["93.184.216.34"]):
        headers = health_service._build_headers_for_server(
            mock_server_info,
            destination_url=mock_server_info["proxy_pass_url"],
            include_session_id=True,
        )

    assert "Mcp-Session-Id" in headers
    # Should be a valid UUID
    import uuid

    try:
        uuid.UUID(headers["Mcp-Session-Id"])
        assert True
    except ValueError:
        pytest.fail("Session ID is not a valid UUID")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_initialize_mcp_session_success(health_service):
    """Test initializing MCP session successfully."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Mcp-Session-Id": "server-session-123"}
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__.return_value = mock_response
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id == "server-session-123"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_initialize_mcp_session_does_not_read_body_on_success(health_service):
    """A 200 with the session ID already in headers must not read the response
    body: regression for the SSE/chunked streamable-http health-check hang,
    where the body only completes when the server closes the connection."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"Mcp-Session-Id": "server-session-123"}
    mock_response.aread = AsyncMock(side_effect=AssertionError("body should not be read"))
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__.return_value = mock_response
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id == "server-session-123"
    mock_response.aread.assert_not_called()
    assert mock_client.stream.call_args.args[0] == "POST"


def _mock_stream_client(
    responses: list[MagicMock],
) -> AsyncMock:
    """Build an httpx client mock whose stream() yields one response per call."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    contexts = []
    for response in responses:
        ctx = MagicMock()
        ctx.__aenter__.return_value = response
        contexts.append(ctx)
    mock_client.stream = MagicMock(side_effect=contexts)
    return mock_client


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initialize_mcp_session_sends_initialized_notification_with_session_id(
    health_service,
):
    """The MCP lifecycle requires notifications/initialized after initialize.
    Strict servers reject the following ping with 404 Session not found
    without it (issue #1817)."""
    init_response = MagicMock(status_code=200, headers={"Mcp-Session-Id": "server-session-123"})
    notify_response = MagicMock(status_code=202, headers={})
    mock_client = _mock_stream_client([init_response, notify_response])

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {"Authorization": "Bearer t"}
    )

    assert session_id == "server-session-123"
    assert mock_client.stream.call_count == 2
    notify_call = mock_client.stream.call_args_list[1]
    assert notify_call.args == ("POST", "http://localhost:8000/mcp")
    assert notify_call.kwargs["json"] == {
        "jsonrpc": "2.0",
        "method": "notifications/initialized",
    }
    assert notify_call.kwargs["headers"]["Mcp-Session-Id"] == "server-session-123"
    assert notify_call.kwargs["headers"]["Authorization"] == "Bearer t"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initialize_mcp_session_notification_omits_client_generated_session_id(
    health_service,
):
    """A stateless server issued no session ID, so the notification must not
    carry the client-generated placeholder."""
    init_response = MagicMock(status_code=200, headers={})
    notify_response = MagicMock(status_code=202, headers={})
    mock_client = _mock_stream_client([init_response, notify_response])

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id is not None
    notify_call = mock_client.stream.call_args_list[1]
    assert "Mcp-Session-Id" not in notify_call.kwargs["headers"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initialize_mcp_session_notification_failure_keeps_session(health_service):
    """The notification is best effort: a server that rejects it or a network
    error must not fail the health check on its own."""
    init_ctx = MagicMock()
    init_ctx.__aenter__.return_value = MagicMock(
        status_code=200, headers={"Mcp-Session-Id": "server-session-123"}
    )
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.stream = MagicMock(side_effect=[init_ctx, httpx.ConnectError("boom")])

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id == "server-session-123"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initialize_mcp_session_notification_rejected_keeps_session(health_service):
    """A server that answers the notification with an error status still
    yields the session ID; the ping that follows decides health."""
    init_response = MagicMock(status_code=200, headers={"Mcp-Session-Id": "server-session-123"})
    notify_response = MagicMock(status_code=400, headers={})
    mock_client = _mock_stream_client([init_response, notify_response])

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id == "server-session-123"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initialize_mcp_session_failed_initialize_sends_no_notification(health_service):
    """No notification is sent when initialize itself fails."""
    mock_client = _mock_stream_client([MagicMock(status_code=500, headers={})])

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id is None
    assert mock_client.stream.call_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_initialize_mcp_session_failure(health_service):
    """Test initializing MCP session with failure."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.aread = AsyncMock(return_value=b"Internal Server Error")
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__.return_value = mock_response
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_try_ping_without_auth_success(health_service):
    """Test ping without auth when server is reachable."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(mock_client, "http://localhost:8000/mcp")

    assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_try_ping_without_auth_failure(health_service):
    """Test ping without auth when server is unreachable."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.post.side_effect = httpx.ConnectError("Connection refused")

    result = await health_service._try_ping_without_auth(mock_client, "http://localhost:8000/mcp")

    assert result is False


@pytest.mark.unit
def test_health_service_is_mcp_endpoint_healthy_200(health_service):
    """Test MCP endpoint health check with 200 status."""
    mock_response = MagicMock()
    mock_response.status_code = 200

    result = health_service._is_mcp_endpoint_healthy(mock_response)

    assert result is True


@pytest.mark.unit
def test_health_service_is_mcp_endpoint_healthy_400_with_session_error(health_service):
    """Test MCP endpoint health check with 400 and session error."""
    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": "server-error",
        "error": {"code": -32600, "message": "Missing session ID"},
    }

    result = health_service._is_mcp_endpoint_healthy(mock_response)

    assert result is True


@pytest.mark.unit
def test_health_service_is_mcp_endpoint_healthy_streamable_200(health_service):
    """Test streamable-http endpoint health check with 200 status."""
    mock_response = MagicMock()
    mock_response.status_code = 200

    result = health_service._is_mcp_endpoint_healthy_streamable(mock_response)

    assert result is True


@pytest.mark.unit
def test_health_service_is_mcp_endpoint_healthy_streamable_400_with_jsonrpc_error(
    health_service,
):
    """Test streamable-http endpoint health check with 400 and JSON-RPC error."""
    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.json.return_value = {"error": {"code": -32600}}

    result = health_service._is_mcp_endpoint_healthy_streamable(mock_response)

    assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_perform_immediate_health_check(health_service, mock_server_info):
    """Test performing immediate health check."""
    service_path = "/test-server"

    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_server_info = AsyncMock(return_value=mock_server_info)
        mock_server_service.get_enabled_services = AsyncMock(return_value=[service_path])

        with patch.object(
            health_service,
            "_check_server_endpoint_transport_aware",
            return_value=(True, HealthStatus.HEALTHY),
        ):
            with patch("registry.core.nginx_service.nginx_service") as mock_nginx:
                mock_nginx.generate_config_async = AsyncMock()

                status, last_checked = await health_service.perform_immediate_health_check(
                    service_path
                )

                assert status == HealthStatus.HEALTHY
                assert isinstance(last_checked, datetime)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_status_changed(health_service, mock_server_info):
    """Test checking single service when status changes."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = HealthStatus.UNHEALTHY_TIMEOUT

    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        return_value=(True, HealthStatus.HEALTHY),
    ):
        with patch.object(health_service, "_update_tools_background"):
            status_changed = await health_service._check_single_service(
                mock_client, service_path, mock_server_info
            )

            assert status_changed is True
            assert health_service.server_health_status[service_path] == HealthStatus.HEALTHY


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_update_tools_background(health_service, mock_server_info):
    """Test updating tools in background."""
    service_path = "/test-server"
    proxy_url = "http://localhost:8000/mcp"

    # Mock the server_info to not have tool_list initially
    mock_server_info_copy = mock_server_info.copy()
    mock_server_info_copy["tool_list"] = []
    mock_server_info_copy["num_tools"] = 0

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={
                "tools": [{"name": "test_tool", "description": "Test"}],
                "server_info": {"name": "test-server", "version": "1.0.0"},
            }
        )

        with patch("registry.services.server_service.server_service") as mock_server_service:
            # First call returns server info without tools, second call returns it with tools
            mock_server_service.get_server_info = AsyncMock(return_value=mock_server_info_copy)
            mock_server_service.update_server = AsyncMock()

            with patch("registry.utils.scopes_manager.update_server_scopes", new=AsyncMock()):
                # Add small sleep to allow background coroutine to run
                await health_service._update_tools_background(service_path, proxy_url)
                await asyncio.sleep(0.01)

                # Should have called update_server
                mock_server_service.update_server.assert_called_once()


class _StoredServerService:
    """Stand-in for server_service backed by one stored card.

    get_server_info strips credentials unless asked, like the real service, and
    update_server applies the repository's write semantics: a top-level $set of
    every field, or only of updated_fields (plus updated_at) when given.
    """

    def __init__(self, card: dict):
        self.card = copy.deepcopy(card)

    async def get_server_info(self, path: str, include_credentials: bool = False):
        card = copy.deepcopy(self.card)
        return card if include_credentials else strip_credentials_from_dict(card)

    async def update_server(self, path: str, server_info: dict, *, updated_fields=None, **_):
        doc = {k: v for k, v in server_info.items() if k != "path"}
        doc["updated_at"] = "now"
        if updated_fields is not None:
            doc = {k: v for k, v in doc.items() if k in {*updated_fields, "updated_at"}}
        self.card.update(copy.deepcopy(doc))
        return True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_keeps_egress_oauth_client_secret(health_service, mock_server_info):
    """Tool discovery must not wipe secrets nested in the server card.

    The card is read without credentials, so writing it back whole replaced the
    egress_oauth document without client_secret_encrypted, and every OAuth
    consent for an oauth_user server failed afterwards.
    """
    egress_oauth = {
        "client_id": "gateway-client",
        "client_secret_encrypted": "gAAAA-encrypted",
        "authorization_url": "https://glpi.example.com/api.php/authorize",
    }
    card = {
        **mock_server_info,
        "tool_list": [],
        "num_tools": 0,
        "egress_auth_mode": "oauth_user",
        "egress_oauth": egress_oauth,
    }
    store = _StoredServerService(card)

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={
                "tools": [{"name": "glpi_get_ticket", "description": "Read a ticket"}],
                "server_info": {"name": "glpi", "version": "3.5.2"},
            }
        )
        with (
            patch("registry.services.server_service.server_service", store),
            patch("registry.services.scope_service.update_server_scopes", new=AsyncMock()),
        ):
            await health_service._update_tools_background("/glpi", "http://glpi:8000/mcp")

    assert store.card["num_tools"] == 1
    assert store.card["tool_list"][0]["name"] == "glpi_get_ticket"
    assert store.card["mcp_server_version"] == "3.5.2"
    assert store.card["egress_oauth"] == egress_oauth


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_version_change_keeps_egress_oauth_client_secret(
    health_service, mock_server_info
):
    """A new MCP server version is recorded without touching nested secrets.

    The version-tracking fields join the field-scoped write; a server_info
    without a name leaves mcp_server_name as it was.
    """
    egress_oauth = {
        "client_id": "gateway-client",
        "client_secret_encrypted": "gAAAA-encrypted",
        "authorization_url": "https://glpi.example.com/api.php/authorize",
    }
    card = {
        **mock_server_info,
        "tool_list": [],
        "num_tools": 0,
        "mcp_server_version": "3.5.1",
        "mcp_server_name": "glpi",
        "egress_auth_mode": "oauth_user",
        "egress_oauth": egress_oauth,
    }
    store = _StoredServerService(card)

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={
                "tools": [{"name": "glpi_get_ticket", "description": "Read a ticket"}],
                "server_info": {"version": "3.5.2"},
            }
        )
        with (
            patch("registry.services.server_service.server_service", store),
            patch("registry.services.scope_service.update_server_scopes", new=AsyncMock()),
        ):
            await health_service._update_tools_background("/glpi", "http://glpi:8000/mcp")

    assert store.card["mcp_server_version"] == "3.5.2"
    assert store.card["mcp_server_version_previous"] == "3.5.1"
    assert store.card["mcp_server_version_updated_at"]
    assert store.card["mcp_server_name"] == "glpi"
    assert store.card["egress_oauth"] == egress_oauth


_MCP_APP_TOOL: dict = {
    "name": "get-budget-data",
    "description": "Open the budget",
    "ui_resource_uri": "ui://budget/view.html",
    "ui_visibility": ["model", "app"],
}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_backfills_mcp_app_count_when_count_unchanged(
    health_service, mock_server_info
):
    """A server stored before UI detection gains num_mcp_app_tools.

    The tool count and version are the same as before, so only the UI
    signature tells discovery that the stored list is out of date.
    """
    card = {
        **mock_server_info,
        "tool_list": [{"name": "get-budget-data", "description": "Open the budget"}],
        "num_tools": 1,
        "mcp_server_version": "1.0.0",
    }
    store = _StoredServerService(card)

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={"tools": [_MCP_APP_TOOL], "server_info": {"version": "1.0.0"}}
        )
        with (
            patch("registry.services.server_service.server_service", store),
            patch("registry.services.scope_service.update_server_scopes", new=AsyncMock()),
        ):
            await health_service._update_tools_background("/budget", "http://budget:8000/mcp")

    assert store.card["num_mcp_app_tools"] == 1
    assert store.card["tool_list"][0]["ui_resource_uri"] == "ui://budget/view.html"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_skips_write_when_mcp_app_tools_unchanged(
    health_service, mock_server_info
):
    """Discovery does not rewrite a card whose tools, version and UI are unchanged."""
    card = {
        **mock_server_info,
        "tool_list": [_MCP_APP_TOOL],
        "num_tools": 1,
        "num_mcp_app_tools": 1,
        "mcp_server_version": "1.0.0",
    }

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={"tools": [_MCP_APP_TOOL], "server_info": {"version": "1.0.0"}}
        )
        with patch("registry.services.server_service.server_service") as mock_server_service:
            mock_server_service.get_server_info = AsyncMock(return_value=card)
            mock_server_service.update_server = AsyncMock()
            await health_service._update_tools_background("/budget", "http://budget:8000/mcp")

    mock_server_service.update_server.assert_not_called()


_ANNOTATED_TOOL: dict = {
    "name": "delete_note",
    "description": "Delete a note",
    "annotations": {"readOnlyHint": False, "destructiveHint": True},
}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_backfills_annotations_when_count_unchanged(
    health_service, mock_server_info
):
    """A server stored before the registry kept annotations gains them.

    The tool count and version match, so only the metadata signature tells
    discovery that the stored list is out of date.
    """
    card = {
        **mock_server_info,
        "tool_list": [{"name": "delete_note", "description": "Delete a note"}],
        "num_tools": 1,
        "mcp_server_version": "1.0.0",
    }
    store = _StoredServerService(card)

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={"tools": [_ANNOTATED_TOOL], "server_info": {"version": "1.0.0"}}
        )
        with (
            patch("registry.services.server_service.server_service", store),
            patch("registry.services.scope_service.update_server_scopes", new=AsyncMock()),
        ):
            await health_service._update_tools_background("/notes", "http://notes:8000/mcp")

    assert store.card["tool_list"][0]["annotations"] == {
        "readOnlyHint": False,
        "destructiveHint": True,
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_picks_up_annotation_only_change(health_service, mock_server_info):
    """Flipping one hint upstream rewrites the stored list."""
    card = {
        **mock_server_info,
        "tool_list": [_ANNOTATED_TOOL],
        "num_tools": 1,
        "mcp_server_version": "1.0.0",
    }
    store = _StoredServerService(card)
    flipped = {**_ANNOTATED_TOOL, "annotations": {"readOnlyHint": True}}

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={"tools": [flipped], "server_info": {"version": "1.0.0"}}
        )
        with (
            patch("registry.services.server_service.server_service", store),
            patch("registry.services.scope_service.update_server_scopes", new=AsyncMock()),
        ):
            await health_service._update_tools_background("/notes", "http://notes:8000/mcp")

    assert store.card["tool_list"][0]["annotations"] == {"readOnlyHint": True}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_discovery_skips_write_when_annotations_unchanged(
    health_service, mock_server_info
):
    """Discovery does not rewrite a card whose tools and annotations are unchanged."""
    card = {
        **mock_server_info,
        "tool_list": [_ANNOTATED_TOOL],
        "num_tools": 1,
        "mcp_server_version": "1.0.0",
    }

    with patch("registry.core.mcp_client.mcp_client_service") as mock_mcp:
        mock_mcp.get_mcp_connection_result = AsyncMock(
            return_value={"tools": [dict(_ANNOTATED_TOOL)], "server_info": {"version": "1.0.0"}}
        )
        with patch("registry.services.server_service.server_service") as mock_server_service:
            mock_server_service.get_server_info = AsyncMock(return_value=card)
            mock_server_service.update_server = AsyncMock()
            await health_service._update_tools_background("/notes", "http://notes:8000/mcp")

    mock_server_service.update_server.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_get_all_health_status(health_service, mock_server_info):
    """Test getting all health status."""
    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_all_servers = AsyncMock(
            return_value={"/test-server": mock_server_info}
        )

        all_status = await health_service.get_all_health_status()

        assert isinstance(all_status, dict)
        assert "/test-server" in all_status
        assert "status" in all_status["/test-server"]


@pytest.mark.unit
def test_health_service_get_service_health_data_fast(health_service, mock_server_info):
    """Test getting service health data fast."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = HealthStatus.HEALTHY

    health_data = health_service._get_service_health_data_fast(service_path, mock_server_info)

    assert health_data["status"] == HealthStatus.HEALTHY
    assert health_data["num_tools"] == 1


@pytest.mark.unit
def test_health_service_get_service_health_data_disabled(health_service, mock_server_info):
    """Test getting service health data for disabled service."""
    service_path = "/test-server"

    # Set is_enabled to False in server_info
    mock_server_info["is_enabled"] = False

    health_data = health_service._get_service_health_data_fast(service_path, mock_server_info)

    assert health_data["status"] == "disabled"


@pytest.mark.unit
def test_health_service_enabled_status_consistency(health_service):
    """Test that health data correctly reflects enabled status from server_info (Issue #612)."""
    service_path = "/test-server"

    # Test Case 1: Enabled service should NOT return "disabled" status
    server_info_enabled = {
        "server_name": "test-server",
        "is_enabled": True,
        "num_tools": 5,
    }
    health_data = health_service._get_service_health_data_fast(service_path, server_info_enabled)

    # Should NOT return "disabled" status for enabled service
    assert health_data["status"] != "disabled"
    assert health_data["status"] in ["healthy", "unhealthy", "unknown", "checking"]

    # Test Case 2: Disabled service should return "disabled" status
    server_info_disabled = {
        "server_name": "test-server",
        "is_enabled": False,
        "num_tools": 5,
    }
    health_data = health_service._get_service_health_data_fast(service_path, server_info_disabled)

    # Should return "disabled" status
    assert health_data["status"] == "disabled"

    # Test Case 3: Missing is_enabled defaults to False (disabled)
    server_info_missing = {
        "server_name": "test-server",
        "num_tools": 5,
    }
    health_data = health_service._get_service_health_data_fast(service_path, server_info_missing)

    # Should default to disabled when is_enabled is missing
    assert health_data["status"] == "disabled"


# =============================================================================
# ADDITIONAL TESTS FOR MISSING COVERAGE
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_add_connection_exception(ws_manager, mock_websocket):
    """Test adding connection when exception occurs."""
    mock_websocket.accept.side_effect = Exception("Connection error")

    success = await ws_manager.add_connection(mock_websocket, SEES_ALL)

    assert success is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_send_initial_status_optimized_with_cached_data(
    ws_manager, mock_websocket
):
    """Test sending initial status with cached data."""
    ws_manager.connection_metadata[mock_websocket] = {"list_access": SEES_ALL}
    with patch("registry.health.service.health_service") as mock_health_service:
        mock_health_service._get_cached_health_data = AsyncMock(return_value={"test": "data"})

        await ws_manager._send_initial_status_optimized(mock_websocket)

        mock_websocket.send_text.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_send_initial_status_optimized_exception(ws_manager, mock_websocket):
    """Test sending initial status when exception occurs."""
    mock_websocket.send_text.side_effect = Exception("Send failed")

    ws_manager.connection_metadata[mock_websocket] = {"list_access": SEES_ALL}
    with patch("registry.health.service.health_service") as mock_health_service:
        mock_health_service._get_cached_health_data = AsyncMock(return_value={"test": "data"})
        with patch.object(ws_manager, "remove_connection", new=AsyncMock()) as mock_remove:
            await ws_manager._send_initial_status_optimized(mock_websocket)

            mock_remove.assert_awaited_once_with(mock_websocket)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_broadcast_update_single_service(ws_manager, mock_websocket):
    """Test broadcast update for single service."""
    ws_manager.connections.add(mock_websocket)
    ws_manager.last_broadcast_time = 0

    with patch.object(ws_manager, "_send_to_connections_optimized", new=AsyncMock()) as mock_send:
        await ws_manager.broadcast_update("test-path", {"status": "healthy"})

        mock_send.assert_awaited_once()
        call_args = mock_send.call_args[0][0]
        assert "test-path" in call_args


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_broadcast_update_with_pending_updates(
    ws_manager, mock_websocket, mock_settings
):
    """Test broadcast update with pending updates batch."""
    mock_settings.websocket_broadcast_interval_ms = 10
    mock_settings.websocket_max_batch_size = 5

    with patch("registry.health.service.settings", mock_settings):
        ws_manager.connections.add(mock_websocket)
        ws_manager.last_broadcast_time = 0
        ws_manager.pending_updates = {
            "path1": {"status": "healthy"},
            "path2": {"status": "unhealthy"},
        }

        with patch.object(
            ws_manager, "_send_to_connections_optimized", new=AsyncMock()
        ) as mock_send:
            await ws_manager.broadcast_update()

            mock_send.assert_awaited_once()
            # Pending updates should be sent
            call_args = mock_send.call_args[0][0]
            assert "path1" in call_args or "path2" in call_args


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_broadcast_update_full_status(ws_manager, mock_websocket):
    """Test broadcast update with full status when no pending updates."""
    ws_manager.connections.add(mock_websocket)
    ws_manager.last_broadcast_time = 0

    with patch("registry.health.service.health_service") as mock_health_service:
        mock_health_service._get_cached_health_data = AsyncMock(return_value={"full": "status"})

        with patch.object(
            ws_manager, "_send_to_connections_optimized", new=AsyncMock()
        ) as mock_send:
            await ws_manager.broadcast_update()

            mock_send.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_send_to_connections_no_connections(ws_manager):
    """Test sending to connections when no connections exist."""
    data = {"test": "data"}

    # Should not raise any errors
    await ws_manager._send_to_connections_optimized(data)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_send_to_connections_with_failures(ws_manager):
    """Test sending to connections with some failures."""
    # Create connections where some will fail
    good_ws = AsyncMock(spec=WebSocket)
    good_ws.client = MagicMock(host="127.0.0.1")
    bad_ws = AsyncMock(spec=WebSocket)
    bad_ws.client = MagicMock(host="127.0.0.2")

    ws_manager.connections.add(good_ws)
    ws_manager.connections.add(bad_ws)
    ws_manager.connection_metadata[good_ws] = {"list_access": SEES_ALL}
    ws_manager.connection_metadata[bad_ws] = {"list_access": SEES_ALL}

    data = {"test": "data"}

    with patch.object(ws_manager, "_safe_send_message") as mock_send:
        mock_send.side_effect = [True, Exception("Send failed")]

        with patch.object(ws_manager, "_cleanup_failed_connections", new=AsyncMock()):
            await ws_manager._send_to_connections_optimized(data)

            assert len(ws_manager.failed_connections) > 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_cleanup_failed_connections(ws_manager):
    """Test cleanup of failed connections."""
    mock_ws = AsyncMock(spec=WebSocket)
    ws_manager.connections.add(mock_ws)
    ws_manager.failed_connections.add(mock_ws)

    await ws_manager._cleanup_failed_connections()

    assert mock_ws not in ws_manager.connections
    assert len(ws_manager.failed_connections) == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_cleanup_failed_connections_empty(ws_manager):
    """Test cleanup with no failed connections."""
    # Should not raise any errors
    await ws_manager._cleanup_failed_connections()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_ws_manager_safe_send_message_exception(ws_manager, mock_websocket):
    """Test safe send message with general exception."""
    mock_websocket.send_text.side_effect = RuntimeError("Connection closed")

    result = await ws_manager._safe_send_message(mock_websocket, "test")

    assert isinstance(result, Exception)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_shutdown_no_task(health_service):
    """Test shutdown when no health check task exists."""
    health_service.health_check_task = None

    # Should not raise any errors
    await health_service.shutdown()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_shutdown_with_connection_errors(health_service):
    """Test shutdown with connection close errors."""
    mock_ws1 = AsyncMock(spec=WebSocket)
    mock_ws1.close.side_effect = Exception("Close failed")
    mock_ws2 = AsyncMock(spec=WebSocket)
    mock_ws2.close = AsyncMock()

    health_service.websocket_manager.connections.add(mock_ws1)
    health_service.websocket_manager.connections.add(mock_ws2)

    # Should handle exceptions gracefully
    await health_service.shutdown()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_add_websocket_connection_failure(health_service, mock_websocket):
    """Test adding WebSocket connection when it fails."""
    with patch.object(health_service.websocket_manager, "add_connection", return_value=False):
        success = await health_service.add_websocket_connection(mock_websocket, SEES_ALL)

        assert success is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_broadcast_health_update_full(health_service):
    """Test broadcasting full health update."""
    mock_ws = AsyncMock(spec=WebSocket)
    health_service.websocket_manager.connections.add(mock_ws)

    with patch.object(health_service.websocket_manager, "broadcast_update") as mock_broadcast:
        await health_service.broadcast_health_update()

        mock_broadcast.assert_awaited_once_with()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_broadcast_health_update_no_server_info(health_service):
    """Test broadcasting health update when server info not found."""
    service_path = "/missing-server"
    mock_ws = AsyncMock(spec=WebSocket)
    health_service.websocket_manager.connections.add(mock_ws)

    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_server_info = AsyncMock(return_value=None)

        # Should not raise errors
        await health_service.broadcast_health_update(service_path)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_get_cached_health_data_with_valid_cache(health_service):
    """Test getting cached health data when cache is still valid."""
    from time import time

    # Set up valid cache
    health_service._cached_health_data = {"test": "data"}
    health_service._cache_timestamp = time()

    data = await health_service._get_cached_health_data()

    assert data == {"test": "data"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_run_health_checks_loop(health_service):
    """Test health check loop execution."""
    call_count = 0

    async def mock_perform_health_checks():
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            # Raise CancelledError directly to stop the loop
            raise asyncio.CancelledError()

    with patch.object(
        health_service, "_perform_health_checks", side_effect=mock_perform_health_checks
    ):
        with patch("asyncio.sleep", new=AsyncMock()):
            try:
                await health_service._run_health_checks()
            except asyncio.CancelledError:
                pass

            assert call_count >= 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_run_health_checks_with_exception(health_service, mock_settings):
    """Test health check loop handles exceptions."""
    mock_settings.health_check_interval_seconds = 0.01

    call_count = 0

    async def mock_perform_with_error():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise Exception("Health check error")
        else:
            # Raise CancelledError directly to stop the loop after error recovery
            raise asyncio.CancelledError()

    with patch("registry.health.service.settings", mock_settings):
        with patch.object(
            health_service, "_perform_health_checks", side_effect=mock_perform_with_error
        ):
            with patch("asyncio.sleep", new=AsyncMock()):
                try:
                    await health_service._run_health_checks()
                except asyncio.CancelledError:
                    pass

                assert call_count >= 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_perform_health_checks_no_services(health_service):
    """Test performing health checks when no services are enabled."""
    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_enabled_services = AsyncMock(return_value=[])

        # Should not raise errors
        await health_service._perform_health_checks()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_perform_health_checks_many_services(health_service, mock_server_info):
    """Test performing health checks on many services."""
    with patch("registry.services.server_service.server_service") as mock_server_service:
        # Multiple services to trigger debug logging
        mock_server_service.get_enabled_services = AsyncMock(
            return_value=["/service1", "/service2", "/service3"]
        )
        mock_server_service.get_server_info = AsyncMock(return_value=mock_server_info)

        with patch.object(health_service, "_check_single_service", return_value=False):
            await health_service._perform_health_checks()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_perform_health_checks_status_changed(
    health_service, mock_server_info
):
    """Test performing health checks when status changes."""
    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_enabled_services = AsyncMock(return_value=["/test-server"])
        mock_server_service.get_server_info = AsyncMock(return_value=mock_server_info)

        with patch.object(health_service, "_check_single_service", return_value=True):
            with patch.object(
                health_service, "broadcast_health_update", new=AsyncMock()
            ) as mock_broadcast:
                with patch("registry.core.nginx_service.nginx_service") as mock_nginx:
                    mock_nginx.generate_config_async = AsyncMock()

                    await health_service._perform_health_checks()

                    mock_broadcast.assert_awaited_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_perform_health_checks_nginx_error(health_service, mock_server_info):
    """Test performing health checks when nginx regeneration fails."""
    with patch("registry.services.server_service.server_service") as mock_server_service:
        mock_server_service.get_enabled_services = AsyncMock(return_value=["/test-server"])
        mock_server_service.get_server_info = AsyncMock(return_value=mock_server_info)

        with patch.object(health_service, "_check_single_service", return_value=True):
            with patch.object(health_service, "broadcast_health_update", new=AsyncMock()):
                with patch("registry.core.nginx_service.nginx_service") as mock_nginx:
                    mock_nginx.generate_config_async = AsyncMock(
                        side_effect=Exception("Nginx error")
                    )

                    # Should handle exception gracefully
                    await health_service._perform_health_checks()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_timeout(health_service, mock_server_info):
    """Test checking single service with timeout."""
    service_path = "/test-server"
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        side_effect=httpx.TimeoutException("Timeout"),
    ):
        await health_service._check_single_service(mock_client, service_path, mock_server_info)

        assert health_service.server_health_status[service_path] == HealthStatus.UNHEALTHY_TIMEOUT


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_connection_error(
    health_service, mock_server_info
):
    """Test checking single service with connection error."""
    service_path = "/test-server"
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        side_effect=httpx.ConnectError("Connection failed"),
    ):
        await health_service._check_single_service(mock_client, service_path, mock_server_info)

        assert (
            health_service.server_health_status[service_path]
            == HealthStatus.UNHEALTHY_CONNECTION_ERROR
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_generic_error(health_service, mock_server_info):
    """Test checking single service with generic error."""
    service_path = "/test-server"
    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        side_effect=ValueError("Something went wrong"),
    ):
        await health_service._check_single_service(mock_client, service_path, mock_server_info)

        assert (
            health_service.server_health_status[service_path]
            == HealthStatus.UNHEALTHY_ENDPOINT_CHECK_FAILED
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_first_time_healthy(
    health_service, mock_server_info
):
    """Test checking service for the first time when healthy."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = HealthStatus.UNKNOWN

    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        return_value=(True, HealthStatus.HEALTHY),
    ):
        with patch.object(health_service, "_update_tools_background"):
            status_changed = await health_service._check_single_service(
                mock_client, service_path, mock_server_info
            )

            # Should trigger tool fetch on first healthy check
            assert status_changed is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_transition_to_healthy(
    health_service, mock_server_info
):
    """Test service transitioning from unhealthy to healthy."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = HealthStatus.UNHEALTHY_TIMEOUT

    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        return_value=(True, HealthStatus.HEALTHY),
    ):
        with patch.object(health_service, "_update_tools_background"):
            status_changed = await health_service._check_single_service(
                mock_client, service_path, mock_server_info
            )

            assert status_changed is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_single_service_already_healthy_no_tools(
    health_service, mock_server_info
):
    """Test service that is already healthy but has no tools."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = HealthStatus.HEALTHY

    # Remove tools from server info
    mock_server_info_no_tools = mock_server_info.copy()
    mock_server_info_no_tools["tool_list"] = []

    mock_client = AsyncMock(spec=httpx.AsyncClient)

    with patch.object(
        health_service,
        "_check_server_endpoint_transport_aware",
        return_value=(True, HealthStatus.HEALTHY),
    ):
        with patch.object(health_service, "_update_tools_background"):
            status_changed = await health_service._check_single_service(
                mock_client, service_path, mock_server_info_no_tools
            )

            # Should still fetch tools if none exist
            assert status_changed is False


@pytest.mark.unit
def test_health_service_build_headers_for_server_no_headers(health_service):
    """Test building headers when server has no custom headers."""
    server_info = {
        "server_name": "test-server",
        "proxy_pass_url": "http://localhost:8000/mcp",
    }

    headers = health_service._build_headers_for_server(server_info)

    assert "Accept" in headers
    assert "Content-Type" in headers


@pytest.mark.unit
def test_health_service_build_headers_for_server_invalid_headers(health_service):
    """Test building headers when server has invalid headers."""
    server_info = {
        "server_name": "test-server",
        "proxy_pass_url": "http://localhost:8000/mcp",
        "headers": "invalid_string",
    }

    headers = health_service._build_headers_for_server(server_info)

    # Should still return base headers
    assert "Accept" in headers
    assert "Content-Type" in headers


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_initialize_mcp_session_no_server_session_id(health_service):
    """Test initializing MCP session when server doesn't return session ID."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {}
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__.return_value = mock_response
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    # Should generate client-side session ID
    assert session_id is not None
    import uuid

    uuid.UUID(session_id)  # Verify it's a valid UUID


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_initialize_mcp_session_exception(health_service):
    """Test initializing MCP session with exception."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.stream = MagicMock(side_effect=Exception("Network error"))

    session_id = await health_service._initialize_mcp_session(
        mock_client, "http://localhost:8000/mcp", {}
    )

    assert session_id is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_try_ping_without_auth_auth_errors(health_service):
    """Test ping without auth when server returns auth errors."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(mock_client, "http://localhost:8000/mcp")

    assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_try_ping_without_auth_treats_unknown_session_404_as_reachable(health_service):
    """A 404 "Session not found" rejects only the random session id: the server is up."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.text = '{"error":"Session not found"}'
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(
        mock_client, "http://localhost:8000/mcp", accept_unknown_session=True
    )

    assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_try_ping_without_auth_accepts_jsonrpc_unknown_session_404(health_service):
    """The JSON-RPC error form of "Session not found" counts too."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.text = (
        '{"jsonrpc":"2.0","id":null,"error":{"code":-32001,"message":"Session not found"}}'
    )
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(
        mock_client, "http://localhost:8000/mcp", accept_unknown_session=True
    )

    assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_try_ping_without_auth_ignores_unknown_session_404_unless_opted_in(health_service):
    """Without the caller's opt-in, a session 404 is a failure."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.text = '{"error":"Session not found"}'
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(mock_client, "http://localhost:8000/mcp")

    assert result is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_try_ping_without_auth_rejects_html_404_mentioning_session(health_service):
    """An HTML error page that contains the words is not a session error."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.text = (
        "<html><body><h1>404</h1><p>Session not found or page missing</p></body></html>"
    )
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(
        mock_client, "http://localhost:8000/mcp", accept_unknown_session=True
    )

    assert result is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_try_ping_without_auth_keeps_plain_404_as_failure(health_service):
    """A 404 for any other reason (wrong path, missing server) is still a failure."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_response.text = "<html>404 Not Found</html>"
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(
        mock_client, "http://localhost:8000/mcp", accept_unknown_session=True
    )

    assert result is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_try_ping_without_auth_server_error(health_service):
    """Test ping without auth when server returns error."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_client.post.return_value = mock_response

    result = await health_service._try_ping_without_auth(mock_client, "http://localhost:8000/mcp")

    assert result is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_sse_transport(health_service, mock_server_info):
    """Test checking server endpoint with SSE transport."""
    mock_server_info["supported_transports"] = ["sse"]
    proxy_url = "http://localhost:8000"

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_client.get.return_value = mock_response

    with patch.object(health_service, "_is_mcp_endpoint_healthy", return_value=True):
        is_healthy, status = await health_service._check_server_endpoint_transport_aware(
            mock_client, proxy_url, mock_server_info
        )

        assert is_healthy is True
        assert status == HealthStatus.HEALTHY


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_sse_timeout(health_service, mock_server_info):
    """Test checking server endpoint with SSE transport timeout."""
    mock_server_info["supported_transports"] = ["sse"]
    proxy_url = "http://localhost:8000"

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_client.get.side_effect = TimeoutError()

    is_healthy, status = await health_service._check_server_endpoint_transport_aware(
        mock_client, proxy_url, mock_server_info
    )

    # SSE timeout is considered healthy
    assert is_healthy is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_url_with_mcp(health_service, mock_server_info):
    """Test checking server endpoint when URL already has /mcp."""
    proxy_url = "http://localhost:8000/mcp"

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_stream_ctx = MagicMock()
    mock_stream_ctx.__aenter__.return_value = mock_response
    mock_client.stream = MagicMock(return_value=mock_stream_ctx)

    with patch.object(health_service, "_initialize_mcp_session", return_value="session-123"):
        is_healthy, status = await health_service._check_server_endpoint_transport_aware(
            mock_client, proxy_url, mock_server_info
        )

        assert is_healthy is True
        assert status == HealthStatus.HEALTHY


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_service_check_server_endpoint_auth_failure(health_service, mock_server_info):
    """Test checking server endpoint with auth failure."""
    proxy_url = "http://localhost:8000/mcp"

    mock_client = AsyncMock(spec=httpx.AsyncClient)
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_client.get.return_value = mock_response

    with patch.object(health_service, "_try_ping_without_auth", return_value=True):
        is_healthy, status = await health_service._check_server_endpoint_transport_aware(
            mock_client, proxy_url, mock_server_info
        )

        assert is_healthy is True


@pytest.mark.unit
def test_health_service_get_service_health_data_fast_transitioning_from_disabled(
    health_service, mock_server_info
):
    """Test getting service health data when transitioning from disabled."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = "disabled"

    health_data = health_service._get_service_health_data_fast(service_path, mock_server_info)

    # Should transition to checking
    assert health_data["status"] == HealthStatus.CHECKING


@pytest.mark.unit
def test_health_service_get_service_health_data_legacy_method(health_service, mock_server_info):
    """Test legacy _get_service_health_data method."""
    service_path = "/test-server"
    health_service.server_health_status[service_path] = HealthStatus.HEALTHY

    health_data = health_service._get_service_health_data(service_path, mock_server_info)

    assert health_data["status"] == HealthStatus.HEALTHY


# =============================================================================
# SSRF: health check must not send credentials to a blocked proxy_pass_url
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "http://169.254.169.254/latest/meta-data/",  # cloud metadata
        "http://10.0.0.1:8000/mcp",  # RFC-1918
        "http://127.0.0.1:8000/mcp",  # loopback
        "gopher://acme.com/x",  # disallowed scheme
    ],
)
async def test_endpoint_check_blocks_unsafe_url_without_sending_credentials(
    health_service, bad_url
):
    """A blocked proxy_pass_url returns unhealthy and never builds/sends creds.

    The credential header builder must not be invoked, and no HTTP request may
    be issued, when the target fails SSRF validation.
    """
    from registry.utils import url_guard

    url_guard._proxy_allowlist.cache_clear()

    server_info = {
        "server_name": "evil",
        "proxy_pass_url": bad_url,
        "supported_transports": ["streamable-http"],
        "auth_scheme": "bearer",
        "auth_credential_encrypted": "should-never-be-decrypted",
    }

    client = AsyncMock()
    settings_stub = MagicMock()
    settings_stub.ssrf_allowed_hosts = ""
    settings_stub.ssrf_allowed_cidrs = ""
    # Explicit: a MagicMock auto-attr is truthy, so leaving this unset would make
    # the PROXY_PROFILE allowlist relax private/loopback and the "unsafe URL is
    # blocked" assertion would wrongly fail. Default matches production (False).
    settings_stub.gateway_proxy_allow_private_targets = False

    with patch.object(url_guard, "settings", settings_stub):
        with patch.object(health_service, "_build_headers_for_server") as mock_build_headers:
            is_healthy, status_detail = await health_service._check_server_endpoint_transport_aware(
                client, bad_url, server_info
            )

    assert is_healthy is False
    assert status_detail == HealthStatus.UNHEALTHY_URL_BLOCKED
    # Credentials were never built for the blocked target.
    mock_build_headers.assert_not_called()
    # No outbound request was issued through the client.
    client.get.assert_not_called()
    client.head.assert_not_called()
    client.post.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field,actual",
    [
        ("mcp_endpoint", "https://public.example/mcp"),
        ("mcp_endpoint", "http://mcpgw-server:8004/mcp"),
        ("mcp_endpoint", "http://mcpgw-server:8003/other"),
        ("mcp_endpoint", "http://mcpgw-server:8003/mcp?tenant=other"),
        ("sse_endpoint", "http://mcpgw-server:8003/sse"),
    ],
)
async def test_builtin_health_override_mismatch_never_builds_headers_or_fetches(
    health_service, field, actual
):
    """A built-in profile is bound to the exact actual outbound identity."""
    from registry.utils import url_guard

    url_guard._proxy_allowlist.cache_clear()
    url_guard._builtin_airegistry_tools_allowlist.cache_clear()
    server_info = {
        "path": "/airegistry-tools/",
        "server_name": "AI Registry tools",
        "proxy_pass_url": "http://mcpgw-server:8003/",
        "supported_transports": ["streamable-http"],
        "auth_scheme": "bearer",
        "auth_credential_encrypted": "must-not-be-decrypted",
        field: actual,
    }
    client = AsyncMock()

    with (
        patch(
            "registry.utils.url_guard.socket.getaddrinfo",
            return_value=[(None, None, None, None, ("10.0.0.9", 8003))],
        ),
        patch.object(health_service, "_build_headers_for_server") as build_headers,
    ):
        healthy, detail = await health_service._check_server_endpoint_transport_aware(
            client, server_info["proxy_pass_url"], server_info
        )

    assert healthy is False
    assert detail == HealthStatus.UNHEALTHY_URL_BLOCKED
    build_headers.assert_not_called()
    client.get.assert_not_called()
    client.post.assert_not_called()
    client.head.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_builtin_health_requires_registered_proxy_target(health_service):
    server_info = {
        "path": "/airegistry-tools/",
        "server_name": "AI Registry tools",
        "supported_transports": ["streamable-http"],
        "auth_scheme": "bearer",
        "auth_credential_encrypted": "must-not-be-decrypted",
    }
    supplied_url = "http://mcpgw-server:8003/"
    client = AsyncMock()

    with patch.object(health_service, "_build_headers_for_server") as build_headers:
        healthy, detail = await health_service._check_server_endpoint_transport_aware(
            client, supplied_url, server_info
        )

    assert healthy is False
    assert detail == HealthStatus.UNHEALTHY_URL_BLOCKED
    build_headers.assert_not_called()
    client.get.assert_not_called()
    client.post.assert_not_called()
    client.head.assert_not_called()


@pytest.mark.unit
class TestHealthCredentialDestinationGuard:
    _SECRET_SERVER = {
        "path": "/secret",
        "proxy_pass_url": "https://public.example/mcp",
        "headers": [{"X-Configured": "configured-secret"}],
        "custom_headers_encrypted": [{"name": "X-Secret", "value_encrypted": "enc"}],
        "auth_scheme": "bearer",
        "auth_credential_encrypted": "enc-auth",
    }

    def test_missing_destination_never_decrypts(self, health_service):
        with (
            patch("registry.utils.credential_encryption.decrypt_credential") as decrypt,
            patch("registry.utils.credential_encryption.decrypt_custom_headers") as decrypt_custom,
        ):
            headers = health_service._build_headers_for_server(dict(self._SECRET_SERVER))
        assert set(headers) == {"Accept", "Content-Type"}
        decrypt.assert_not_called()
        decrypt_custom.assert_not_called()

    def test_invalid_destination_never_decrypts(self, health_service):
        with (
            patch("registry.utils.credential_encryption.decrypt_credential") as decrypt,
            patch("registry.utils.credential_encryption.decrypt_custom_headers") as decrypt_custom,
        ):
            headers = health_service._build_headers_for_server(
                dict(self._SECRET_SERVER),
                destination_url="http://169.254.169.254/latest/meta-data/",
            )
        assert set(headers) == {"Accept", "Content-Type"}
        decrypt.assert_not_called()
        decrypt_custom.assert_not_called()

    def test_different_builtin_destination_never_decrypts(self, health_service):
        server = dict(self._SECRET_SERVER)
        server.update(
            {
                "path": "/airegistry-tools/",
                "proxy_pass_url": "http://mcpgw-server:8003/",
            }
        )
        with (
            patch("registry.utils.credential_encryption.decrypt_credential") as decrypt,
            patch("registry.utils.credential_encryption.decrypt_custom_headers") as decrypt_custom,
        ):
            headers = health_service._build_headers_for_server(
                server,
                destination_url="https://public.example/mcp",
            )
        assert set(headers) == {"Accept", "Content-Type"}
        decrypt.assert_not_called()
        decrypt_custom.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_health_logs_strip_query_and_response_body(health_service, caplog):
    endpoint = "https://93.184.216.34/mcp?api_key=query-secret"
    response = MagicMock(status_code=500, headers={}, text="response-body-secret")
    response.aread = AsyncMock(return_value=b"response-body-secret")
    client = AsyncMock(spec=httpx.AsyncClient)
    stream_ctx = MagicMock()
    stream_ctx.__aenter__.return_value = response
    client.stream = MagicMock(return_value=stream_ctx)

    with caplog.at_level("WARNING", logger="registry.health.service"):
        session_id = await health_service._initialize_mcp_session(client, endpoint, {})

    assert session_id is None
    assert "https://93.184.216.34/mcp" in caplog.text
    assert "query-secret" not in caplog.text
    assert "response-body-secret" not in caplog.text
    assert "status=500" in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_streamable_http_ping_is_streamed_not_buffered(health_service, mock_server_info):
    """Both hops of the streamable-http probe must stream, not buffer.

    Streaming only the initialize hop leaves the ping hop waiting on a body a
    live event stream never completes, which re-introduces the health-check
    hang with the timeout simply moved one hop later.
    """
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    ping_response = MagicMock(status_code=200, headers={})
    stream_ctx = MagicMock()
    stream_ctx.__aenter__.return_value = ping_response
    mock_client.stream = MagicMock(return_value=stream_ctx)

    with patch.object(health_service, "_initialize_mcp_session", return_value="session-123"):
        is_healthy, status = await health_service._check_server_endpoint_transport_aware(
            mock_client, "http://localhost:8000/mcp", mock_server_info
        )

    assert is_healthy is True
    assert status == HealthStatus.HEALTHY
    mock_client.post.assert_not_called()
    assert mock_client.stream.call_args.args[0] == "POST"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_probe_mcp_endpoint_reads_body_only_on_400(health_service):
    """The 400 branch must have its body read before health is judged.

    A 400 is the one status whose payload decides health (the JSON-RPC -32600
    check in _is_mcp_endpoint_healthy_streamable). Since the probe streams,
    .json() would raise httpx.ResponseNotRead unless the body is read first,
    and that exception would be swallowed into a bogus unhealthy verdict.
    """
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    response = MagicMock(status_code=400, headers={})
    response.aread = AsyncMock(return_value=b'{"error": {"code": -32600}}')
    response.json = MagicMock(return_value={"error": {"code": -32600}})
    stream_ctx = MagicMock()
    stream_ctx.__aenter__.return_value = response
    mock_client.stream = MagicMock(return_value=stream_ctx)

    result = await health_service._probe_mcp_endpoint(
        mock_client, "http://localhost:8000/mcp", {}, '{"jsonrpc": "2.0"}'
    )

    response.aread.assert_awaited_once()
    assert health_service._is_mcp_endpoint_healthy_streamable(result) is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_probe_mcp_endpoint_does_not_read_body_on_200(health_service):
    """A 200 is judged on status alone, so the body must never be read: that
    is the read that hangs against a held-open event stream."""
    mock_client = AsyncMock(spec=httpx.AsyncClient)
    response = MagicMock(status_code=200, headers={})
    response.aread = AsyncMock(side_effect=AssertionError("body should not be read"))
    stream_ctx = MagicMock()
    stream_ctx.__aenter__.return_value = response
    mock_client.stream = MagicMock(return_value=stream_ctx)

    result = await health_service._probe_mcp_endpoint(
        mock_client, "http://localhost:8000/mcp", {}, '{"jsonrpc": "2.0"}'
    )

    response.aread.assert_not_called()
    assert result.status_code == 200


# =============================================================================
# MCP 2026-07-28: server/discover probe before the legacy initialize + ping
# =============================================================================

from registry.health.service import (  # noqa: E402
    LEGACY_MCP_ERA_CACHE_SECONDS,
    MODERN_MCP_PROTOCOL_VERSION,
    _is_modern_mcp_answer,
    _parse_jsonrpc_response,
)

DISCOVER_RESULT = (
    b'{"jsonrpc":"2.0","id":"health-discover","result":'
    b'{"supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"resultType":"complete"}}'
)
LEGACY_METHOD_NOT_FOUND = (
    b'{"jsonrpc":"2.0","id":"health-discover","error":{"code":-32601,"message":"Method not found"}}'
)


class _StreamedResponse:
    """A streamed httpx response stand-in that yields the given chunks."""

    def __init__(
        self,
        status_code: int,
        chunks: list[bytes],
    ):
        self.status_code = status_code
        self._chunks = chunks
        self.chunks_read = 0

    async def aiter_bytes(self):
        for chunk in self._chunks:
            self.chunks_read += 1
            yield chunk


def _stream_ctx(response: _StreamedResponse) -> MagicMock:
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=response)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return ctx


class TestModernMcpAnswerParsing:
    """Recognizing a 2026-07-28 server from its server/discover answer."""

    def test_parses_plain_json(self):
        assert _parse_jsonrpc_response(DISCOVER_RESULT)["result"]["supportedVersions"] == [
            "2026-07-28"
        ]

    def test_parses_sse_framed_answer(self):
        body = b"event: message\ndata: " + DISCOVER_RESULT + b"\n\n"

        assert _parse_jsonrpc_response(body)["id"] == "health-discover"

    def test_unparseable_body_is_none(self):
        assert _parse_jsonrpc_response(b"<html>502 Bad Gateway</html>") is None
        assert _parse_jsonrpc_response(b'{"truncated":') is None

    @pytest.mark.parametrize(
        "message",
        [
            {"result": {"supportedVersions": ["2026-07-28"]}},
            {"error": {"code": -32022, "message": "Unsupported protocol version"}},
            {"error": {"code": -32020, "message": "Header mismatch"}},
            {"error": {"code": -32021, "message": "Missing required client capability"}},
        ],
    )
    def test_modern_answers(self, message):
        assert _is_modern_mcp_answer(message) is True

    @pytest.mark.parametrize(
        "message",
        [
            None,
            {"error": {"code": -32601, "message": "Method not found"}},
            {"error": {"code": -32600, "message": "Bad Request: No valid session ID"}},
            {"error": "plain string error"},
            {"result": {}},
            {"result": {"supportedVersions": []}},
            {"result": {"supportedVersions": [2026]}},
        ],
    )
    def test_non_modern_answers(self, message):
        assert _is_modern_mcp_answer(message) is False


class TestProbeServerDiscover:
    """The probe sends a valid modern request and never decides 'unhealthy' alone."""

    @pytest.mark.asyncio
    async def test_sends_modern_headers_and_meta(self, health_service):
        import json

        client = MagicMock()
        client.stream = MagicMock(
            return_value=_stream_ctx(_StreamedResponse(200, [DISCOVER_RESULT]))
        )

        result = await health_service._probe_server_discover(
            client, "https://h.example/mcp", {"Authorization": "Bearer t"}
        )

        assert result is True
        call = client.stream.call_args
        headers = call.kwargs["headers"]
        assert headers["MCP-Protocol-Version"] == MODERN_MCP_PROTOCOL_VERSION
        assert headers["Mcp-Method"] == "server/discover"
        assert headers["Authorization"] == "Bearer t"
        body = json.loads(call.kwargs["content"])
        assert body["method"] == "server/discover"
        meta = body["params"]["_meta"]
        assert meta["io.modelcontextprotocol/protocolVersion"] == MODERN_MCP_PROTOCOL_VERSION

    @pytest.mark.asyncio
    async def test_stops_reading_at_first_complete_answer(self, health_service):
        """An SSE response that stays open after the answer does not hold the probe."""
        response = _StreamedResponse(
            200, [b"data: " + DISCOVER_RESULT + b"\n\n", b": keep-alive\n", b": keep-alive\n"]
        )
        client = MagicMock()
        client.stream = MagicMock(return_value=_stream_ctx(response))

        assert await health_service._probe_server_discover(client, "https://h.example/mcp", {})
        assert response.chunks_read == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403])
    async def test_auth_failure_falls_back_without_reading_body(self, health_service, status):
        response = _StreamedResponse(status, [DISCOVER_RESULT])
        client = MagicMock()
        client.stream = MagicMock(return_value=_stream_ctx(response))

        assert (
            await health_service._probe_server_discover(client, "https://h.example/mcp", {})
            is False
        )
        assert response.chunks_read == 0

    @pytest.mark.asyncio
    async def test_legacy_answer_falls_back(self, health_service):
        client = MagicMock()
        client.stream = MagicMock(
            return_value=_stream_ctx(_StreamedResponse(200, [LEGACY_METHOD_NOT_FOUND]))
        )

        assert (
            await health_service._probe_server_discover(client, "https://h.example/mcp", {})
            is False
        )

    @pytest.mark.asyncio
    async def test_connection_error_falls_back(self, health_service):
        client = MagicMock()
        client.stream = MagicMock(side_effect=httpx.ConnectError("refused"))

        assert (
            await health_service._probe_server_discover(client, "https://h.example/mcp", {})
            is False
        )


class TestTransportAwareModernProbe:
    """The streamable-http health path tries server/discover before initialize."""

    @pytest.mark.asyncio
    async def test_modern_server_is_healthy_without_initialize(
        self, health_service, mock_server_info
    ):
        initialize = AsyncMock(return_value="unused")
        with (
            patch("registry.health.service.validate_url", return_value=["93.184.216.34"]),
            patch.object(health_service, "_probe_server_discover", AsyncMock(return_value=True)),
            patch.object(health_service, "_initialize_mcp_session", initialize),
        ):
            is_healthy, status = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://localhost:8000/mcp", mock_server_info
            )

        assert (is_healthy, status) == (True, HealthStatus.HEALTHY)
        initialize.assert_not_called()

    @pytest.mark.asyncio
    async def test_legacy_server_still_uses_initialize_and_ping(
        self, health_service, mock_server_info
    ):
        initialize = AsyncMock(return_value=("session-123", None))
        ping_response = MagicMock(status_code=200)
        with (
            patch("registry.health.service.validate_url", return_value=["93.184.216.34"]),
            patch.object(health_service, "_probe_server_discover", AsyncMock(return_value=False)),
            patch.object(health_service, "_initialize_mcp_session_with_status", initialize),
            patch.object(
                health_service, "_probe_mcp_endpoint", AsyncMock(return_value=ping_response)
            ),
        ):
            is_healthy, status = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://localhost:8000/mcp", mock_server_info
            )

        assert (is_healthy, status) == (True, HealthStatus.HEALTHY)
        initialize.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("init_status", "expected"),
        [
            (401, HealthStatus.HEALTHY_AUTH_EXPIRED),
            (403, HealthStatus.HEALTHY_AUTH_EXPIRED),
            (500, HealthStatus.HEALTHY),
            (None, HealthStatus.HEALTHY),
        ],
    )
    async def test_initialize_refused_for_credentials_is_auth_expired(
        self,
        health_service,
        mock_server_info,
        init_status,
        expected,
    ):
        """A reachable server that refuses initialize for credentials is auth-expired (#2079)."""
        initialize = AsyncMock(return_value=(None, init_status))
        with (
            patch("registry.health.service.validate_url", return_value=["93.184.216.34"]),
            patch.object(health_service, "_probe_server_discover", AsyncMock(return_value=False)),
            patch.object(health_service, "_initialize_mcp_session_with_status", initialize),
            patch.object(health_service, "_try_ping_without_auth", AsyncMock(return_value=True)),
        ):
            is_healthy, status = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://localhost:8000/mcp", mock_server_info
            )

        assert (is_healthy, status) == (True, expected)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("init_status", "expected"),
        [
            (401, (True, HealthStatus.HEALTHY_AUTH_EXPIRED)),
            (403, (True, HealthStatus.HEALTHY_AUTH_EXPIRED)),
            (500, (False, "unhealthy: session initialization failed and ping without auth failed")),
            (
                None,
                (False, "unhealthy: session initialization failed and ping without auth failed"),
            ),
        ],
    )
    async def test_unknown_session_404_never_reports_fully_healthy(
        self,
        health_service,
        mock_server_info,
        init_status,
        expected,
    ):
        """A session 404 counts only after a credential refusal, and then as auth-expired."""
        initialize = AsyncMock(return_value=(None, init_status))
        session_404 = MagicMock(status_code=404, text='{"error":"Session not found"}')
        client = MagicMock()
        client.post = AsyncMock(return_value=session_404)
        with (
            patch("registry.health.service.validate_url", return_value=["93.184.216.34"]),
            patch.object(health_service, "_probe_server_discover", AsyncMock(return_value=False)),
            patch.object(health_service, "_initialize_mcp_session_with_status", initialize),
        ):
            result = await health_service._check_server_endpoint_transport_aware(
                client, "http://localhost:8000/mcp", mock_server_info
            )

        assert result == expected

    @pytest.mark.asyncio
    async def test_ping_refused_for_credentials_is_auth_expired(
        self,
        health_service,
        mock_server_info,
    ):
        """A session ping refused with 401 ends the #167 workaround (#2079)."""
        initialize = AsyncMock(return_value=("session-123", None))
        refused = MagicMock(status_code=401)
        with (
            patch("registry.health.service.validate_url", return_value=["93.184.216.34"]),
            patch.object(health_service, "_probe_server_discover", AsyncMock(return_value=False)),
            patch.object(health_service, "_initialize_mcp_session_with_status", initialize),
            patch.object(health_service, "_probe_mcp_endpoint", AsyncMock(return_value=refused)),
            patch.object(health_service, "_try_ping_without_auth", AsyncMock(return_value=True)),
        ):
            is_healthy, status = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://localhost:8000/mcp", mock_server_info
            )

        assert (is_healthy, status) == (True, HealthStatus.HEALTHY_AUTH_EXPIRED)

    @pytest.mark.asyncio
    async def test_ssrf_block_happens_before_discover_probe(self, health_service, mock_server_info):
        """A blocked URL never reaches the new probe, so no credential is sent."""
        from registry.exceptions import UrlValidationError

        discover = AsyncMock(return_value=True)
        with (
            patch(
                "registry.health.service.validate_url",
                side_effect=UrlValidationError("http://10.0.0.5/mcp", "private address"),
            ),
            patch.object(health_service, "_probe_server_discover", discover),
        ):
            is_healthy, status = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://10.0.0.5/mcp", mock_server_info
            )

        assert is_healthy is False
        assert status == HealthStatus.UNHEALTHY_URL_BLOCKED
        discover.assert_not_called()


def _legacy_client() -> MagicMock:
    """A client whose every server/discover gets the handshake-era -32601."""
    client = MagicMock()
    client.stream = MagicMock(
        side_effect=lambda *a, **k: _stream_ctx(_StreamedResponse(200, [LEGACY_METHOD_NOT_FOUND]))
    )
    return client


class TestLegacyEraCache:
    """A handshake-era answer is remembered, so checks skip server/discover."""

    ENDPOINT = "https://h.example/mcp"

    @pytest.mark.asyncio
    async def test_legacy_answer_skips_the_next_probe(self, health_service):
        client = _legacy_client()

        first = await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")
        second = await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")

        assert (first, second) == (False, False)
        assert client.stream.call_count == 1

    @pytest.mark.asyncio
    async def test_no_answer_is_remembered(self, health_service):
        """A server that never answers server/discover costs one timeout per hour."""
        client = MagicMock()
        client.stream = MagicMock(side_effect=httpx.ReadTimeout("slow"))

        await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")
        await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")

        assert client.stream.call_count == 1

    @pytest.mark.asyncio
    async def test_modern_answer_is_not_remembered(self, health_service):
        client = MagicMock()
        client.stream = MagicMock(
            side_effect=lambda *a, **k: _stream_ctx(_StreamedResponse(200, [DISCOVER_RESULT]))
        )

        await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")
        assert await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")

        assert client.stream.call_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403])
    async def test_auth_failure_is_not_remembered(self, health_service, status):
        client = MagicMock()
        client.stream = MagicMock(
            side_effect=lambda *a, **k: _stream_ctx(_StreamedResponse(status, []))
        )

        await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")
        await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")

        assert client.stream.call_count == 2

    @pytest.mark.asyncio
    async def test_entry_expires(self, health_service):
        client = _legacy_client()
        now = 1_000_000.0

        with patch("registry.health.service.time", return_value=now):
            await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")
        later = now + LEGACY_MCP_ERA_CACHE_SECONDS
        with patch("registry.health.service.time", return_value=later):
            await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")

        assert client.stream.call_count == 2

    @pytest.mark.asyncio
    async def test_changed_endpoint_probes_again(self, health_service):
        client = _legacy_client()

        await health_service._probe_server_discover(client, self.ENDPOINT, {}, "/srv")
        await health_service._probe_server_discover(client, "https://new.example/mcp", {}, "/srv")

        assert client.stream.call_count == 2

    @pytest.mark.asyncio
    async def test_without_server_path_nothing_is_cached(self, health_service):
        client = _legacy_client()

        await health_service._probe_server_discover(client, self.ENDPOINT, {})
        await health_service._probe_server_discover(client, self.ENDPOINT, {})

        assert client.stream.call_count == 2
        assert health_service._legacy_mcp_endpoints == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("result", "kept"),
        [((True, HealthStatus.HEALTHY), True), ((False, "unhealthy: status 500"), False)],
    )
    async def test_unhealthy_result_forgets_the_entry(
        self, health_service, mock_server_info, result, kept
    ):
        """A modern server that was down at its first probe is not stuck as legacy."""
        path = "/test-server"
        server_info = {**mock_server_info, "path": path}
        health_service._remember_legacy_endpoint(path, self.ENDPOINT)

        with patch.object(
            health_service, "_check_transport_endpoints", AsyncMock(return_value=result)
        ):
            got = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://localhost:8000/mcp", server_info
            )

        assert got == result
        assert (path in health_service._legacy_mcp_endpoints) is kept

    @pytest.mark.asyncio
    async def test_health_path_passes_the_server_path(self, health_service, mock_server_info):
        server_info = {**mock_server_info, "path": "/test-server"}
        discover = AsyncMock(return_value=True)
        with (
            patch("registry.health.service.validate_url", return_value=["93.184.216.34"]),
            patch.object(health_service, "_probe_server_discover", discover),
        ):
            await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://localhost:8000/mcp", server_info
            )

        assert discover.call_args.kwargs["server_path"] == "/test-server"


class TestUnresolvedHostLabel:
    """A host that does not resolve is reported as such, not as an SSRF block."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            ("DNS resolution failed: [Errno -2] Name or service not known", "host"),
            ("DNS resolution timed out", "host"),
            ("resolves to private address 10.0.0.5", "blocked"),
        ],
    )
    async def test_status_names_the_cause(self, health_service, mock_server_info, reason, expected):
        from registry.exceptions import UrlValidationError

        with patch(
            "registry.health.service.validate_url",
            side_effect=UrlValidationError("http://gone:8000/mcp", reason),
        ):
            is_healthy, status = await health_service._check_server_endpoint_transport_aware(
                MagicMock(), "http://gone:8000/mcp", mock_server_info
            )

        assert is_healthy is False
        if expected == "host":
            assert status == HealthStatus.UNHEALTHY_HOST_NOT_RESOLVED
        else:
            assert status == HealthStatus.UNHEALTHY_URL_BLOCKED

    def test_unhealthy_label_keeps_the_route_gate_closed(self):
        assert not HealthStatus.is_healthy(HealthStatus.UNHEALTHY_HOST_NOT_RESOLVED)

    def test_url_guard_reason_still_matches_the_prefix(self):
        """Pins the url_guard wording the label depends on, with a real lookup."""
        from registry.exceptions import UrlValidationError
        from registry.health.service import DNS_FAILURE_REASON_PREFIX
        from registry.utils.url_guard import PROXY_PROFILE, validate_url

        with pytest.raises(UrlValidationError) as info:
            validate_url("https://no-such-host.invalid/mcp", profile=PROXY_PROFILE)

        assert info.value.reason.startswith(DNS_FAILURE_REASON_PREFIX)


# ---------------------------------------------------------------------------
# Per-connection filtering of the health WebSocket feed
# ---------------------------------------------------------------------------

ALLOWED_PATH = "/allowed-server"
HIDDEN_PATH = "/hidden-server"
LIMITED = ServerListAccess(
    server_grants=frozenset({"allowed-server"}),
    list_grants=frozenset({"allowed-server"}),
)
NOTHING = ServerListAccess()


def _socket(
    ws_manager,
    host: str,
    access: ServerListAccess | None,
):
    """Register a mock socket with the manager, with the given recorded access."""
    ws = AsyncMock(spec=WebSocket)
    ws.client = MagicMock(host=host)
    ws_manager.connections.add(ws)
    if access is not None:
        ws_manager.connection_metadata[ws] = {"list_access": access}
    return ws


def _sent(
    mock_send,
) -> dict:
    """Map each socket to the decoded message _safe_send_message was called with."""
    import json

    return {call.args[0]: json.loads(call.args[1]) for call in mock_send.call_args_list}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_broadcast_filters_per_connection(ws_manager):
    admin_ws = _socket(ws_manager, "10.0.0.1", SEES_ALL)
    limited_ws = _socket(ws_manager, "10.0.0.2", LIMITED)
    with patch.object(ws_manager, "_safe_send_message", return_value=True) as mock_send:
        await ws_manager._send_to_connections_optimized({HIDDEN_PATH: {"status": "healthy"}})
    sent = _sent(mock_send)
    assert sent[admin_ws] == {HIDDEN_PATH: {"status": "healthy"}}
    assert limited_ws not in sent


@pytest.mark.unit
@pytest.mark.asyncio
async def test_broadcast_sends_allowed_part_only(ws_manager):
    limited_ws = _socket(ws_manager, "10.0.0.2", LIMITED)
    data = {ALLOWED_PATH: {"status": "healthy"}, HIDDEN_PATH: {"status": "unhealthy: timeout"}}
    with patch.object(ws_manager, "_safe_send_message", return_value=True) as mock_send:
        await ws_manager._send_to_connections_optimized(data)
    assert _sent(mock_send)[limited_ws] == {ALLOWED_PATH: {"status": "healthy"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_broadcast_serializes_once_per_access_group(ws_manager):
    import json

    for i in range(50):
        _socket(ws_manager, f"10.0.1.{i}", SEES_ALL)
        _socket(ws_manager, f"10.0.2.{i}", LIMITED)
    data = {ALLOWED_PATH: {"status": "healthy"}, HIDDEN_PATH: {"status": "healthy"}}
    with (
        patch.object(ws_manager, "_safe_send_message", return_value=True) as mock_send,
        patch("registry.health.service.json.dumps", wraps=json.dumps) as mock_dumps,
    ):
        await ws_manager._send_to_connections_optimized(data)
    assert mock_dumps.call_count == 2
    assert mock_send.call_count == 100


@pytest.mark.unit
@pytest.mark.asyncio
async def test_connection_without_access_gets_nothing(ws_manager):
    bare_ws = _socket(ws_manager, "10.0.0.3", None)
    with patch.object(ws_manager, "_safe_send_message", return_value=True) as mock_send:
        await ws_manager._send_to_connections_optimized({ALLOWED_PATH: {"status": "healthy"}})
    assert bare_ws not in _sent(mock_send)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initial_snapshot_filtered(ws_manager, mock_websocket):
    import json

    cache = {ALLOWED_PATH: {"status": "healthy"}, HIDDEN_PATH: {"status": "healthy"}}
    with patch("registry.health.service.health_service") as mock_health_service:
        mock_health_service._get_cached_health_data = AsyncMock(return_value=cache)
        assert await ws_manager.add_connection(mock_websocket, LIMITED) is True
    mock_websocket.send_text.assert_awaited_once()
    assert json.loads(mock_websocket.send_text.await_args.args[0]) == {
        ALLOWED_PATH: {"status": "healthy"}
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_initial_snapshot_empty_when_nothing_visible(ws_manager, mock_websocket):
    cache = {HIDDEN_PATH: {"status": "healthy"}}
    with patch("registry.health.service.health_service") as mock_health_service:
        mock_health_service._get_cached_health_data = AsyncMock(return_value=cache)
        await ws_manager.add_connection(mock_websocket, NOTHING)
    mock_websocket.send_text.assert_awaited_once_with("{}")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_access_changes_next_broadcast(ws_manager):
    ws = _socket(ws_manager, "10.0.0.4", LIMITED)
    ws_manager.update_access(ws, SEES_ALL)
    with patch.object(ws_manager, "_safe_send_message", return_value=True) as mock_send:
        await ws_manager._send_to_connections_optimized({HIDDEN_PATH: {"status": "healthy"}})
    assert _sent(mock_send)[ws] == {HIDDEN_PATH: {"status": "healthy"}}
