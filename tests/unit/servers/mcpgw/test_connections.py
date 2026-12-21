"""Unit tests for manage_connections and disconnect_connection in servers/mcpgw/server.py.

manage_connections lists the caller's per-user OAuth (oauth_user) servers with
their connection status, and disconnect_connection removes the caller's own
vault entry. Both must call the registry as the calling user, never with the
service's static or M2M credential, because the registry answers these routes
for whoever is authenticated. PAT servers come back from the same registry
route and must never be listed or disconnected.
"""

import asyncio
import sys
import types
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from registry.egress_auth.providers import list_provider_names

# The mcpgw server depends on `fastmcp`, which is not installed in the main
# project venv. Stub it before importing the server module. FastMCP.tool() is a
# decorator, so make it a passthrough to keep the functions callable.
if "fastmcp" not in sys.modules:
    _fastmcp_stub = types.ModuleType("fastmcp")
    _fastmcp_stub.Context = type("Context", (), {})
    _mock_mcp = MagicMock()
    _mock_mcp.tool.return_value = lambda fn: fn
    _fastmcp_stub.FastMCP = MagicMock(return_value=_mock_mcp)
    sys.modules["fastmcp"] = _fastmcp_stub

_mcpgw_path = str(Path(__file__).resolve().parents[4] / "servers" / "mcpgw")
if _mcpgw_path not in sys.path:
    sys.path.insert(0, _mcpgw_path)

import connections as mcpgw_connections  # noqa: E402

import servers.mcpgw.server as mcpgw_server  # noqa: E402

CALLER_TOKEN: str = "caller-token"
GATEWAY: str = "https://gw.example.com"
FIXED_NOW: datetime = datetime(2026, 12, 21, 12, 0, 0, tzinfo=UTC)

AVAILABLE: list[dict] = [
    {
        "server_path": "/atlassian",
        "server_name": "Atlassian",
        "provider": "atlassian",
        "egress_auth_mode": "oauth_user",
        "connect_url": f"{GATEWAY}/oauth2/egress/connect?server=%2Fatlassian",
    },
    {
        "server_path": "/github",
        "server_name": "GitHub",
        "provider": "github",
        "egress_auth_mode": "oauth_user",
        "connect_url": f"{GATEWAY}/oauth2/egress/connect?server=%2Fgithub",
    },
    {
        "server_path": "/slack",
        "server_name": "Slack",
        "provider": "slack",
        "egress_auth_mode": "oauth_user",
        "connect_url": f"{GATEWAY}/oauth2/egress/connect?server=%2Fslack",
    },
    {
        "server_path": "/datadog",
        "server_name": "Datadog",
        "provider": "custom",
        "egress_auth_mode": "pat",
        "connect_url": None,
    },
]

CONNECTIONS: list[dict] = [
    {
        "provider": "atlassian",
        "server_path": "/atlassian",
        "scopes": ["read:jira-work"],
        "expires_at": "2026-12-21T18:00:00Z",
        "status": "active",
        "last_refreshed_at": "2026-12-21T11:30:00Z",
    },
    {
        "provider": "github",
        "server_path": "/github",
        "scopes": [],
        "expires_at": None,
        "status": "refresh_failed",
        "last_refreshed_at": None,
    },
    # A PAT server's entry must not surface: it is not an oauth_user server.
    {"provider": "custom", "server_path": "/datadog", "status": "active"},
]


def _caller_ctx(
    headers: dict[str, str] | None = None,
) -> MagicMock:
    """A FastMCP context whose request carries the caller's bearer token."""
    ctx = MagicMock()
    ctx.request_context.request.headers = (
        {"authorization": f"Bearer {CALLER_TOKEN}"} if headers is None else headers
    )
    return ctx


class _Registry:
    """Fake registry over httpx.MockTransport returning real httpx.Response objects."""

    def __init__(
        self,
        *,
        available: object = None,
        connections: object = None,
        available_status: int = 200,
        connections_status: int = 200,
        delete_status: int = 200,
        delete_body: object = None,
        handler: Callable[[httpx.Request], httpx.Response] | None = None,
    ) -> None:
        self.available = AVAILABLE if available is None else available
        self.connections = CONNECTIONS if connections is None else connections
        self.available_status = available_status
        self.connections_status = connections_status
        self.delete_status = delete_status
        self.delete_body = {"status": "revoked"} if delete_body is None else delete_body
        self._custom_handler = handler
        self.calls: list[dict] = []

    def _handle(
        self,
        request: httpx.Request,
    ) -> httpx.Response:
        self.calls.append(
            {
                "method": request.method,
                "url": str(request.url),
                "path": request.url.path,
                "headers": dict(request.headers),
            }
        )
        if self._custom_handler is not None:
            return self._custom_handler(request)
        if request.method == "GET" and request.url.path == "/api/egress-auth/available-servers":
            return httpx.Response(self.available_status, json=self.available)
        if request.method == "GET" and request.url.path == "/api/egress-auth/connections":
            return httpx.Response(self.connections_status, json=self.connections)
        if request.method == "DELETE" and request.url.path.startswith(
            "/api/egress-auth/connections/"
        ):
            return httpx.Response(self.delete_status, json=self.delete_body)
        raise AssertionError(f"unexpected registry call {request.method} {request.url}")

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self._handle))

    def deletes(self) -> list[dict]:
        return [call for call in self.calls if call["method"] == "DELETE"]


async def _call(
    tool_name: str,
    registry: _Registry,
    *,
    ctx: MagicMock | None = None,
    registry_url: str = "http://registry",
    now: datetime = FIXED_NOW,
    **kwargs,
) -> dict:
    """Call a Connections tool with the fake registry and service credentials configured.

    REGISTRY_API_TOKEN and an M2M manager are both set, so a test fails if the
    tool falls back to a service credential instead of the caller's token.
    """
    m2m = MagicMock()
    m2m.get_token = AsyncMock(return_value="m2m-token")
    original_connection_rows = mcpgw_server.connection_rows

    def _clocked_rows(servers, conns):
        return original_connection_rows(servers, conns, now=now)

    async with registry.client() as client:
        with (
            patch.object(mcpgw_server, "shared_async_client", return_value=client),
            patch.object(mcpgw_server, "REGISTRY_URL", registry_url),
            patch.object(mcpgw_server, "REGISTRY_API_TOKEN", "static-service-token"),
            patch.object(mcpgw_server, "_m2m_manager", m2m),
            patch.object(mcpgw_server, "REGISTRY_EXTERNAL_URL", GATEWAY),
            patch.object(mcpgw_server, "connection_rows", side_effect=_clocked_rows),
        ):
            tool = getattr(mcpgw_server, tool_name)
            return await tool(ctx=ctx or _caller_ctx(), **kwargs)


def _row(
    result: dict,
    server_path: str,
) -> dict:
    return next(row for row in result["connections"] if row["server_path"] == server_path)


@pytest.mark.unit
class TestRegistryContract:
    """Pin mcpgw's local validation rules against the registry definitions."""

    def test_every_registry_provider_matches_provider_pattern(self):
        for name in list_provider_names():
            assert mcpgw_connections.PROVIDER_PATTERN.match(name), name


@pytest.mark.unit
class TestManageConnections:
    """manage_connections joins oauth_user servers with the caller's vault entries."""

    async def test_lists_only_per_user_oauth_servers(self):
        result = await _call("manage_connections", _Registry())

        assert [row["server_path"] for row in result["connections"]] == [
            "/atlassian",
            "/github",
            "/slack",
        ]

    @pytest.mark.parametrize(
        ("server_path", "status"),
        [
            ("/atlassian", "connected"),
            ("/github", "needs_reconnect"),
            ("/slack", "not_connected"),
        ],
    )
    async def test_maps_vault_status(self, server_path, status):
        result = await _call("manage_connections", _Registry())

        assert _row(result, server_path)["status"] == status

    async def test_row_carries_vault_metadata_and_connect_url(self):
        result = await _call("manage_connections", _Registry())

        assert _row(result, "/atlassian") == {
            "server_path": "/atlassian",
            "server_name": "Atlassian",
            "provider": "atlassian",
            "status": "connected",
            "scopes": ["read:jira-work"],
            "expires_at": "2026-12-21T18:00:00Z",
            "last_refreshed_at": "2026-12-21T11:30:00Z",
            "connect_url": f"{GATEWAY}/oauth2/egress/connect?server=%2Fatlassian",
        }

    @pytest.mark.parametrize(
        ("expires_at", "expected_status"),
        [
            ("2026-12-21T11:59:59Z", "needs_reconnect"),
            ("2026-12-21T12:00:00Z", "needs_reconnect"),
            ("2026-12-21T11:00:00", "needs_reconnect"),
            ("2026-12-21T12:00:01Z", "connected"),
            (None, "connected"),
            ("", "connected"),
            ("not-a-timestamp", "needs_reconnect"),
            (12345, "needs_reconnect"),
        ],
    )
    async def test_expiration_maps_status_with_controlled_clock(
        self,
        expires_at,
        expected_status,
    ):
        conns = [
            {
                "provider": "atlassian",
                "server_path": "/atlassian",
                "status": "active",
                "expires_at": expires_at,
            }
        ]

        result = await _call("manage_connections", _Registry(connections=conns))

        assert _row(result, "/atlassian")["status"] == expected_status

    async def test_expired_connection_includes_sign_in_link_in_summary(self):
        conns = [
            {
                "provider": "atlassian",
                "server_path": "/atlassian",
                "status": "active",
                "expires_at": "2020-01-01T00:00:00Z",
            }
        ]

        result = await _call("manage_connections", _Registry(connections=conns))

        assert (
            f"- Atlassian (/atlassian): needs_reconnect. Sign in: "
            f"{GATEWAY}/oauth2/egress/connect?server=%2Fatlassian"
        ) in result["summary"]

    async def test_calls_registry_as_the_caller_not_the_service(self):
        registry = _Registry()

        await _call("manage_connections", registry, registry_url="http://registry/")

        assert len(registry.calls) == 2
        for call in registry.calls:
            assert call["headers"]["x-authorization"] == f"Bearer {CALLER_TOKEN}"
            assert "authorization" not in call["headers"]
            assert call["headers"]["x-forwarded-host"] == "gw.example.com"
            assert not call["path"].startswith("//")

    async def test_prefers_x_authorization_like_the_auth_server(self):
        registry = _Registry()
        ctx = _caller_ctx(
            {"authorization": "Bearer backend-credential", "x-authorization": "Bearer gateway-user"}
        )

        await _call("manage_connections", registry, ctx=ctx)

        assert {call["headers"]["x-authorization"] for call in registry.calls} == {
            "Bearer gateway-user"
        }

    @pytest.mark.parametrize("bad_x_auth", ["Basic bad", "   "])
    async def test_malformed_or_blank_x_authorization_fails_closed_without_fallback(
        self,
        bad_x_auth,
    ):
        registry = _Registry()
        ctx = _caller_ctx({"x-authorization": bad_x_auth, "authorization": "Bearer fallback"})

        result = await _call("manage_connections", registry, ctx=ctx)

        assert result["status"] == "failed"
        assert registry.calls == []

    async def test_oauth_proxy_uses_resolved_upstream_token(self):
        registry = _Registry()
        ctx = _caller_ctx({"authorization": "Bearer reference-proxy-jwt"})
        fake_deps = types.ModuleType("fastmcp.server.dependencies")
        fake_deps.get_access_token = lambda: SimpleNamespace(token="upstream-idp-jwt")

        with (
            patch.object(mcpgw_server, "_auth_provider", object()),
            patch.dict(sys.modules, {"fastmcp.server.dependencies": fake_deps}),
        ):
            result = await _call("manage_connections", registry, ctx=ctx)

        assert result["status"] == "success"
        assert {call["headers"]["x-authorization"] for call in registry.calls} == {
            "Bearer upstream-idp-jwt"
        }

    async def test_oauth_proxy_missing_upstream_token_fails_closed(self):
        registry = _Registry()
        ctx = _caller_ctx({"authorization": "Bearer reference-proxy-jwt"})
        fake_deps = types.ModuleType("fastmcp.server.dependencies")
        fake_deps.get_access_token = lambda: None

        with (
            patch.object(mcpgw_server, "_auth_provider", object()),
            patch.dict(sys.modules, {"fastmcp.server.dependencies": fake_deps}),
        ):
            result = await _call("manage_connections", registry, ctx=ctx)

        assert result["status"] == "failed"
        assert registry.calls == []

    async def test_unknown_vault_status_is_not_shown_as_connected(self):
        connections = [{"provider": "slack", "server_path": "/slack", "status": "revoked"}]

        result = await _call("manage_connections", _Registry(connections=connections))

        assert _row(result, "/slack")["status"] == "needs_reconnect"

    async def test_entry_for_a_different_provider_does_not_count(self):
        connections = [{"provider": "other", "server_path": "/slack", "status": "active"}]

        result = await _call("manage_connections", _Registry(connections=connections))

        assert _row(result, "/slack")["status"] == "not_connected"

    async def test_malformed_rows_do_not_crash_listing(self):
        available = [
            *AVAILABLE[:1],
            {"server_path": ["/bad"], "provider": "x", "egress_auth_mode": "oauth_user"},
            {
                "server_path": "/slack",
                "provider": ["list-provider"],
                "egress_auth_mode": "oauth_user",
                "connect_url": f"{GATEWAY}/oauth2/egress/connect?server=%2Fslack",
            },
        ]
        connections = [
            {"provider": ["bad"], "server_path": "/atlassian", "status": ["active"]},
            {
                "provider": "atlassian",
                "server_path": "/atlassian",
                "status": ["unhashable"],
                "scopes": ["ok", 42, None],
            },
        ]

        result = await _call(
            "manage_connections",
            _Registry(available=available, connections=connections),
        )

        assert result["status"] == "success"
        assert [row["server_path"] for row in result["connections"]] == ["/atlassian"]
        assert result["connections"][0]["status"] == "needs_reconnect"
        assert result["connections"][0]["scopes"] == ["ok"]

    async def test_summary_gives_sign_in_links_for_clients_without_apps(self):
        result = await _call("manage_connections", _Registry())

        assert result["summary"].splitlines() == [
            "1 of 3 per-user OAuth connections are active.",
            "- Atlassian (/atlassian): connected",
            "- GitHub (/github): needs_reconnect. Sign in: "
            f"{GATEWAY}/oauth2/egress/connect?server=%2Fgithub",
            "- Slack (/slack): not_connected. Sign in: "
            f"{GATEWAY}/oauth2/egress/connect?server=%2Fslack",
        ]

    @pytest.mark.parametrize(
        "unsafe_url",
        [
            "http://evil.example.com/phish",
            "javascript:alert(1)",
            "https://user:pass@gw.example.com/oauth2/egress/connect?server=%2Fslack",
            "https://gw.example.com:99999/oauth2/egress/connect?server=%2Fslack",
            "https://gw.example.com/path\nInjected",
        ],
    )
    async def test_unsafe_sign_in_urls_are_withheld_from_rows_and_summary(self, unsafe_url):
        available = [
            {
                "server_path": "/slack",
                "server_name": "Slack",
                "provider": "slack",
                "egress_auth_mode": "oauth_user",
                "connect_url": unsafe_url,
            }
        ]

        result = await _call(
            "manage_connections",
            _Registry(available=available, connections=[]),
        )

        assert result["status"] == "success"
        assert result["connections"][0]["connect_url"] == ""
        assert unsafe_url not in result["summary"]
        assert "Sign-in link unavailable" in result["summary"]

    async def test_summary_allows_loopback_http_for_local_stack(self):
        local_url = "http://localhost:7860/oauth2/egress/connect?server=%2Fslack"
        available = [
            {
                "server_path": "/slack",
                "server_name": "Slack",
                "provider": "slack",
                "egress_auth_mode": "oauth_user",
                "connect_url": local_url,
            }
        ]

        result = await _call(
            "manage_connections",
            _Registry(available=available, connections=[]),
        )

        assert f"Sign in: {local_url}" in result["summary"]

    async def test_no_per_user_oauth_servers_is_a_success(self):
        result = await _call("manage_connections", _Registry(available=[AVAILABLE[3]]))

        assert result["status"] == "success"
        assert result["connections"] == []

    async def test_registry_error_fails_without_rows(self):
        result = await _call("manage_connections", _Registry(available_status=401))

        assert result == {
            "connections": [],
            "error": "Registry API error: 401",
            "status": "failed",
        }

    async def test_connections_endpoint_error_fails_independently(self):
        result = await _call("manage_connections", _Registry(connections_status=503))

        assert result == {
            "connections": [],
            "error": "Registry API error: 503",
            "status": "failed",
        }

    async def test_disabled_feature_404_reports_clear_message(self):
        result = await _call(
            "manage_connections",
            _Registry(available_status=404, connections_status=404),
        )

        assert result == {
            "connections": [],
            "error": "Per-user OAuth connections are not enabled on this registry (HTTP 404)",
            "status": "failed",
        }

    async def test_non_json_registry_response_returns_clean_error(self):
        registry = _Registry(
            handler=lambda _req: httpx.Response(200, text="<html>login page</html>")
        )

        result = await _call("manage_connections", registry)

        assert result == {
            "connections": [],
            "error": "Registry returned a non-JSON response",
            "status": "failed",
        }

    async def test_unreachable_registry_fails_without_rows(self):
        def _fail(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        result = await _call("manage_connections", _Registry(handler=_fail))

        assert result == {"connections": [], "error": "Registry unreachable", "status": "failed"}

    async def test_malformed_registry_response_fails(self):
        result = await _call("manage_connections", _Registry(available={"servers": []}))

        assert result["status"] == "failed"
        assert result["connections"] == []

    async def test_missing_caller_token_fails_closed(self):
        registry = _Registry()

        result = await _call("manage_connections", registry, ctx=_caller_ctx({}))

        assert result["status"] == "failed"
        assert registry.calls == []

    async def test_child_cancellation_propagates(self):
        async def _cancel(*_args, **_kwargs):
            raise asyncio.CancelledError()

        with (
            patch.object(
                mcpgw_server,
                "_caller_headers_for_request",
                return_value={"X-Authorization": f"Bearer {CALLER_TOKEN}"},
            ),
            patch.object(mcpgw_server, "_caller_registry_json", side_effect=_cancel),
        ):
            with pytest.raises(asyncio.CancelledError):
                await mcpgw_server._list_caller_connections(_caller_ctx())


@pytest.mark.unit
class TestDisconnectConnection:
    """disconnect_connection deletes only the caller's own oauth_user vault entry."""

    async def test_deletes_the_callers_entry(self):
        registry = _Registry()

        result = await _call(
            "disconnect_connection", registry, provider="slack", server_path="/slack"
        )

        assert result == {"provider": "slack", "server_path": "/slack", "status": "revoked"}
        [delete] = registry.deletes()
        assert delete["path"] == "/api/egress-auth/connections/slack/slack"
        for call in registry.calls:
            assert call["headers"]["x-authorization"] == f"Bearer {CALLER_TOKEN}"
            assert "authorization" not in call["headers"]

    @pytest.mark.parametrize(
        ("server_path", "expected_delete_path"),
        [
            ("/team/service/", "/api/egress-auth/connections/slack/team/service/"),
            ("/.internal", "/api/egress-auth/connections/slack/.internal"),
            ("/v1..2", "/api/egress-auth/connections/slack/v1..2"),
        ],
    )
    async def test_supports_registry_valid_unusual_paths(self, server_path, expected_delete_path):
        available = [
            {
                "server_path": server_path,
                "server_name": "Custom",
                "provider": "slack",
                "egress_auth_mode": "oauth_user",
                "connect_url": f"{GATEWAY}/oauth2/egress/connect?server=x",
            }
        ]
        registry = _Registry(available=available)

        result = await _call(
            "disconnect_connection", registry, provider="slack", server_path=server_path
        )

        assert result == {"provider": "slack", "server_path": server_path, "status": "revoked"}
        [delete] = registry.deletes()
        assert delete["path"] == expected_delete_path

    async def test_refuses_a_pat_server(self):
        registry = _Registry()

        result = await _call(
            "disconnect_connection", registry, provider="custom", server_path="/datadog"
        )

        assert result["status"] == "failed"
        assert registry.deletes() == []

    async def test_refuses_a_server_the_caller_cannot_reach(self):
        registry = _Registry()

        result = await _call(
            "disconnect_connection", registry, provider="google", server_path="/drive"
        )

        assert result == {
            "error": "/drive is not a per-user OAuth server you can reach",
            "status": "failed",
        }
        assert registry.deletes() == []

    async def test_refuses_trailing_slash_mismatch_against_registered_path(self):
        registry = _Registry()

        result = await _call(
            "disconnect_connection", registry, provider="slack", server_path="/slack/"
        )

        assert result["status"] == "failed"
        assert registry.deletes() == []

    async def test_refuses_a_provider_that_does_not_match_the_server(self):
        registry = _Registry()

        result = await _call(
            "disconnect_connection", registry, provider="github", server_path="/slack"
        )

        assert result["status"] == "failed"
        assert registry.deletes() == []

    @pytest.mark.parametrize(
        ("provider", "server_path"),
        [
            ("slack", "/../../api/servers"),
            ("slack", "/slack/../admin"),
            ("slack", "/slack/./admin"),
            ("slack", "/."),
            ("slack", "/.."),
            ("slack", "/"),
            ("slack", "//slack"),
            ("slack", "/slack//"),
            ("slack", "/a//b"),
            ("slack", "slack"),
            ("slack", "/slack?x=1"),
            ("slack", "/slack#x"),
            ("slack", "/slack%2F..%2Fadmin"),
            ("slack", "/slack\\admin"),
            ("slack", "/slack\n"),
            ("slack", "/" + "a" * 513),
            ("../admin", "/slack"),
            ("Slack", "/slack"),
            ("sl ack", "/slack"),
            ("", "/slack"),
        ],
    )
    async def test_rejects_malformed_targets_before_any_request(self, provider, server_path):
        registry = _Registry()

        result = await _call(
            "disconnect_connection", registry, provider=provider, server_path=server_path
        )

        assert result["status"] == "failed"
        assert registry.calls == []

    async def test_available_servers_error_blocks_delete(self):
        registry = _Registry(available_status=403)

        result = await _call(
            "disconnect_connection",
            registry,
            provider="slack",
            server_path="/slack",
        )

        assert result == {"error": "Registry API error: 403", "status": "failed"}
        assert registry.deletes() == []

    async def test_delete_endpoint_error_is_reported(self):
        registry = _Registry(delete_status=503)

        result = await _call(
            "disconnect_connection",
            registry,
            provider="slack",
            server_path="/slack",
        )

        assert result == {"error": "Registry API error: 503", "status": "failed"}
        assert len(registry.deletes()) == 1

    async def test_unexpected_delete_response_body_fails(self):
        registry = _Registry(delete_body={"status": "pending"})

        result = await _call(
            "disconnect_connection",
            registry,
            provider="slack",
            server_path="/slack",
        )

        assert result == {
            "error": "Registry returned an unexpected disconnect response",
            "status": "failed",
        }

    async def test_missing_caller_token_fails_closed(self):
        registry = _Registry()

        result = await _call(
            "disconnect_connection",
            registry,
            ctx=_caller_ctx({}),
            provider="slack",
            server_path="/slack",
        )

        assert result["status"] == "failed"
        assert registry.calls == []
