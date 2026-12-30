"""Regression tests: health feeds list only the servers the caller can list."""

from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

ALLOWED: str = "/allowed-server"
HIDDEN: str = "/hidden-server"

SERVERS: dict[str, dict[str, Any]] = {
    ALLOWED: {
        "server_name": "allowed-server",
        "path": ALLOWED,
        "is_enabled": True,
        "num_tools": 3,
        "visibility": "public",
    },
    HIDDEN: {
        "server_name": "hidden-server",
        "path": HIDDEN,
        "is_enabled": True,
        "num_tools": 12,
        "visibility": "private",
        "registered_by": "another-user",
    },
}


def _limited_ctx() -> dict[str, Any]:
    """Non-admin whose grants name only ALLOWED."""
    return {
        "username": "low-priv",
        "is_admin": False,
        "groups": ["team-a"],
        "scopes": ["team-a"],
        "accessible_servers": ["allowed-server"],
        "accessible_services": ["allowed-server"],
        "accessible_agents": [],
        "ui_permissions": {"list_service": ["allowed-server"]},
        "auth_method": "oauth2",
    }


def _admin_ctx() -> dict[str, Any]:
    """Admin."""
    return {**_limited_ctx(), "username": "admin", "is_admin": True}


def _view_all_ctx() -> dict[str, Any]:
    """Read-only admin: view_all, same narrow grants otherwise."""
    ctx = _limited_ctx()
    ctx["username"] = "auditor"
    ctx["ui_permissions"] = {"list_service": ["allowed-server"], "view_all": ["all"]}
    return ctx


@contextmanager
def _client(
    user_ctx: dict[str, Any],
):
    """TestClient with storage and auth mocked; routes and health service are real."""
    from registry.auth.dependencies import nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = lambda: user_ctx
    try:
        with patch(
            "registry.services.server_service.server_service.get_all_servers",
            AsyncMock(return_value=SERVERS),
        ):
            yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _ws_first_message(
    user_ctx: dict[str, Any],
) -> dict[str, Any]:
    """Open the health WebSocket as user_ctx and return its first message."""
    with (
        _client(user_ctx) as client,
        patch(
            "registry.health.routes.browser_session_context",
            AsyncMock(return_value=user_ctx),
        ),
        patch(
            "registry.health.service.health_service._get_cached_health_data",
            AsyncMock(
                return_value={
                    path: {"status": "healthy", "last_checked_iso": None, "num_tools": 1}
                    for path in SERVERS
                }
            ),
        ),
    ):
        with client.websocket_connect("/api/health/ws/health_status") as ws:
            return ws.receive_json()


@pytest.mark.unit
class TestHealthFeedsFilterPerUser:
    """Each health surface lists only the servers the caller can list."""

    def test_health_get_hides_servers_outside_grant(self) -> None:
        with _client(_limited_ctx()) as client:
            response = client.get("/api/health/ws/health_status")
        assert response.status_code == 200
        assert set(response.json()) == {ALLOWED}

    def test_servers_health_hides_servers_outside_grant(self) -> None:
        with _client(_limited_ctx()) as client:
            response = client.get("/api/servers/health")
        assert response.status_code == 200
        assert set(response.json()) == {ALLOWED}

    def test_websocket_first_message_hides_servers_outside_grant(self) -> None:
        assert set(_ws_first_message(_limited_ctx())) == {ALLOWED}

    @pytest.mark.parametrize("ctx_factory", [_admin_ctx, _view_all_ctx])
    @pytest.mark.parametrize(
        "path",
        ["/api/health/ws/health_status", "/api/servers/health"],
    )
    def test_admin_and_view_all_get_every_server_http(
        self,
        ctx_factory,
        path: str,
    ) -> None:
        with _client(ctx_factory()) as client:
            response = client.get(path)
        assert set(response.json()) == {ALLOWED, HIDDEN}

    @pytest.mark.parametrize("ctx_factory", [_admin_ctx, _view_all_ctx])
    def test_admin_and_view_all_get_every_server_websocket(
        self,
        ctx_factory,
    ) -> None:
        assert set(_ws_first_message(ctx_factory())) == {ALLOWED, HIDDEN}


@pytest.mark.unit
class TestHealthWebSocketSession:
    """The WebSocket refuses a missing session and re-checks an open one."""

    def test_handshake_refused_without_session(self) -> None:
        from starlette.websockets import WebSocketDisconnect

        with (
            _client(_limited_ctx()) as client,
            patch("registry.health.routes.browser_session_context", AsyncMock(return_value=None)),
        ):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/api/health/ws/health_status") as ws:
                    ws.receive_json()

    def test_handshake_refused_when_session_lookup_fails(self) -> None:
        from starlette.websockets import WebSocketDisconnect

        with (
            _client(_limited_ctx()) as client,
            patch(
                "registry.health.routes.browser_session_context",
                AsyncMock(side_effect=RuntimeError("scope store down")),
            ),
        ):
            with pytest.raises(WebSocketDisconnect):
                with client.websocket_connect("/api/health/ws/health_status") as ws:
                    ws.receive_json()

    @pytest.mark.asyncio
    async def test_recheck_closes_when_session_ended(self) -> None:
        from registry.health import routes

        ws = AsyncMock()
        ws.receive_text = AsyncMock(return_value="ping")
        with (
            patch.object(routes, "WEBSOCKET_SESSION_RECHECK_SECONDS", 0.0),
            patch.object(routes, "_connection_list_access", AsyncMock(return_value=None)),
        ):
            await routes._serve_until_disconnect(ws)
        ws.close.assert_awaited_once_with(code=1008, reason="Session ended")

    @pytest.mark.asyncio
    async def test_recheck_refreshes_access(self) -> None:
        from starlette.websockets import WebSocketDisconnect

        from registry.health import routes
        from registry.services.visibility import ServerListAccess

        refreshed = ServerListAccess(sees_every_server=True)
        ws = AsyncMock()
        ws.receive_text = AsyncMock(side_effect=["ping", WebSocketDisconnect()])
        with (
            patch.object(routes, "WEBSOCKET_SESSION_RECHECK_SECONDS", 0.0),
            patch.object(routes, "_connection_list_access", AsyncMock(return_value=refreshed)),
            patch.object(routes.health_service, "update_websocket_access") as mock_update,
        ):
            with pytest.raises(WebSocketDisconnect):
                await routes._serve_until_disconnect(ws)
        mock_update.assert_called_once_with(ws, refreshed)
        ws.close.assert_not_awaited()
