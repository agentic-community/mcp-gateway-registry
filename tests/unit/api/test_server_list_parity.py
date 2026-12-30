"""Parity: every health feed lists exactly the servers GET /api/servers lists.

For each kind of caller, the paths in the default server listing must equal the
keys of GET /api/servers/health, GET /api/health/ws/health_status and the
health WebSocket's first message. Storage and auth are mocked; the routes, the
shared server_list_access rule and the health service are real.
"""

from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

ALLOWED: str = "/allowed-server"
HIDDEN: str = "/hidden-server"

SERVERS: dict[str, dict[str, Any]] = {
    ALLOWED: {"server_name": "allowed-server", "path": ALLOWED, "is_enabled": True, "num_tools": 3},
    HIDDEN: {"server_name": "hidden-server", "path": HIDDEN, "is_enabled": True, "num_tools": 5},
}


def _base_ctx(
    servers: list[str],
    services: list[str],
    **extra: Any,
) -> dict[str, Any]:
    """Return a non-admin context with the given grants."""
    ctx: dict[str, Any] = {
        "username": "parity-user",
        "is_admin": False,
        "groups": ["team-a"],
        "scopes": ["team-a"],
        "accessible_servers": servers,
        "accessible_services": services,
        "accessible_agents": [],
        "ui_permissions": {"list_service": services},
        "auth_method": "oauth2",
    }
    ctx.update(extra)
    return ctx


CONTEXTS: dict[str, dict[str, Any]] = {
    "admin": _base_ctx(["allowed-server"], ["allowed-server"], is_admin=True),
    "view_all": _base_ctx(
        ["allowed-server"],
        ["allowed-server"],
        ui_permissions={"list_service": ["allowed-server"], "view_all": ["all"]},
    ),
    "list_all": _base_ctx(["allowed-server"], ["all"]),
    "wildcard_scope": _base_ctx(["*"], ["allowed-server"]),
    "limited": _base_ctx(["allowed-server"], ["allowed-server"]),
    "nothing": _base_ctx([], []),
}


# What the default listing shows each kind, so parity cannot pass by listing nothing.
EXPECTED: dict[str, set[str]] = {
    "admin": {ALLOWED, HIDDEN},
    "view_all": {ALLOWED, HIDDEN},
    "list_all": {ALLOWED, HIDDEN},
    "wildcard_scope": {ALLOWED},
    "limited": {ALLOWED},
    "nothing": set(),
}


async def _servers_with_permissions(
    accessible_servers: list[str],
    exclude_tool_list: bool = False,
) -> dict[str, dict[str, Any]]:
    """Mimic get_all_servers_with_permissions: '*' is every server, else names match."""
    if "*" in accessible_servers:
        return dict(SERVERS)
    names = {name.strip("/") for name in accessible_servers}
    return {path: info for path, info in SERVERS.items() if path.strip("/") in names}


@contextmanager
def _client(
    user_ctx: dict[str, Any],
):
    """TestClient with storage, scans and auth mocked."""
    from registry.auth.dependencies import nginx_proxied_auth
    from registry.main import app

    health_cache = {
        path: {"status": "healthy", "last_checked_iso": None, "num_tools": 1} for path in SERVERS
    }
    app.dependency_overrides[nginx_proxied_auth] = lambda: user_ctx
    try:
        with (
            patch(
                "registry.services.server_service.server_service.get_all_servers",
                AsyncMock(return_value=dict(SERVERS)),
            ),
            patch(
                "registry.services.server_service.server_service.get_servers_paginated",
                AsyncMock(return_value=(dict(SERVERS), len(SERVERS))),
            ),
            patch(
                "registry.services.server_service.server_service.get_all_servers_with_permissions",
                AsyncMock(side_effect=_servers_with_permissions),
            ),
            patch(
                "registry.api.server_routes.security_scanner_service.get_scan_summaries",
                AsyncMock(return_value={}),
            ),
            patch(
                "registry.health.routes.browser_session_context",
                AsyncMock(return_value=user_ctx),
            ),
            patch(
                "registry.health.service.health_service._get_cached_health_data",
                AsyncMock(return_value=health_cache),
            ),
        ):
            yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _listed_paths(
    client: TestClient,
) -> set[str]:
    """Return the paths of the default GET /api/servers listing."""
    response = client.get("/api/servers", params={"include_tools": "false", "limit": 2000})
    assert response.status_code == 200, response.text
    body = response.json()
    return {server["path"] for server in body["servers"]}


@pytest.mark.unit
@pytest.mark.parametrize("kind", sorted(CONTEXTS))
def test_health_feeds_match_the_server_list(
    kind: str,
) -> None:
    with _client(CONTEXTS[kind]) as client:
        listed = _listed_paths(client)
        servers_health = client.get("/api/servers/health")
        health_get = client.get("/api/health/ws/health_status")
        with client.websocket_connect("/api/health/ws/health_status") as ws:
            first_message = ws.receive_json()

    assert listed == EXPECTED[kind]
    assert servers_health.status_code == 200, servers_health.text
    assert health_get.status_code == 200, health_get.text
    assert set(servers_health.json()) == listed
    assert set(health_get.json()) == listed
    assert set(first_message) == listed
