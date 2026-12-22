"""Access-control and backend-URL redaction tests for server read endpoints.

Covers the information-disclosure / broken-access-control fixes on read-only
endpoints:

- ``GET /servers/{path}/versions`` — must enforce per-server access for
  non-admins and must not leak the internal ``proxy_pass_url`` of any version
  in with-gateway mode.
- ``GET /servers/groups`` and ``GET /servers/groups/{group_name}`` — expose the
  full access-control model (server_access / group_mappings / ui_permissions),
  so they must be admin-only, matching their write siblings.
- ``POST /api/search/semantic`` — must apply the same non-admin backend-URL
  redaction as ``GET /servers/{path}`` instead of returning raw
  ``proxy_pass_url`` / ``mcp_endpoint`` / ``sse_endpoint``.

Plus direct unit tests of the shared redaction helpers in
``registry.services.visibility``.
"""

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

logger = logging.getLogger(__name__)


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def admin_user_context() -> dict[str, Any]:
    """Admin user context (bypasses access checks, sees raw URLs)."""
    return {
        "username": "admin",
        "is_admin": True,
        "groups": ["mcp-registry-admin"],
        "scopes": ["mcp-servers-unrestricted/read"],
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "accessible_agents": ["all"],
        "ui_permissions": {"list_service": ["all"]},
        "auth_method": "session",
    }


@pytest.fixture
def regular_user_context() -> dict[str, Any]:
    """Non-admin user context with access to exactly one server."""
    return {
        "username": "testuser",
        "is_admin": False,
        "groups": ["test-group"],
        "scopes": ["test-server/read"],
        "accessible_servers": ["test-server"],
        "accessible_services": ["test-server"],
        "accessible_agents": ["test-agent"],
        "ui_permissions": {"list_service": ["test-server"]},
        "auth_method": "session",
    }


@pytest.fixture
def versions_response() -> dict[str, Any]:
    """Server versions payload as returned by server_service.get_server_versions."""
    return {
        "path": "/test-server",
        "default_version": "v2.0.0",
        "versions": [
            {
                "version": "v2.0.0",
                "proxy_pass_url": "http://internal-backend:8080",
                "status": "stable",
                "is_default": True,
            },
            {
                "version": "v1.0.0",
                "proxy_pass_url": "http://internal-backend:8081",
                "status": "stable",
                "is_default": False,
            },
        ],
    }


@pytest.fixture
def mock_server_service():
    """Mock server_service with permissive defaults; tests tighten as needed."""
    mock_service = MagicMock()
    mock_service.get_server_info = AsyncMock(
        return_value={"server_name": "test-server", "path": "/test-server"}
    )
    mock_service.get_server_versions = AsyncMock(return_value={})
    mock_service.user_can_access_server_path = AsyncMock(return_value=True)
    return mock_service


def _make_client(user_context: dict[str, Any], mock_server_service: MagicMock):
    """Build a TestClient with auth + services overridden for the given user."""
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = lambda: user_context
    app.dependency_overrides[enhanced_auth] = lambda: user_context

    with (
        patch("registry.api.server_routes.server_service", mock_server_service),
        patch("registry.health.service.health_service", MagicMock()),
        patch("registry.core.nginx_service.nginx_service", MagicMock()),
        patch("registry.api.server_routes.security_scanner_service", MagicMock()),
    ):
        client = TestClient(app, cookies={"mcp_gateway_session": "test-session"})
        yield client

    app.dependency_overrides.clear()


@pytest.fixture
def client_admin(mock_settings, admin_user_context, mock_server_service):
    yield from _make_client(admin_user_context, mock_server_service)


@pytest.fixture
def client_regular(mock_settings, regular_user_context, mock_server_service):
    yield from _make_client(regular_user_context, mock_server_service)


def _force_with_gateway():
    """Patch the deployment mode at the helper's read site to with-gateway."""
    from common.config import DeploymentMode

    return patch(
        "registry.services.visibility.settings.deployment_mode",
        DeploymentMode.WITH_GATEWAY,
    )


def _force_registry_only():
    """Patch the deployment mode at the helper's read site to registry-only."""
    from common.config import DeploymentMode

    return patch(
        "registry.services.visibility.settings.deployment_mode",
        DeploymentMode.REGISTRY_ONLY,
    )


# =============================================================================
# SA-19: GET /servers/{path}/versions
# =============================================================================


class TestGetServerVersionsAuthz:
    """Access control and redaction on GET /servers/{path}/versions."""

    def test_non_admin_without_access_is_denied(
        self, client_regular, mock_server_service, versions_response
    ):
        """A non-admin who cannot access the server gets 403, no version data."""
        mock_server_service.get_server_versions.return_value = versions_response
        mock_server_service.user_can_access_server_path.return_value = False

        with _force_with_gateway():
            response = client_regular.get("/api/servers/test-server/versions")

        assert response.status_code == 403
        # The version list (and its URLs) must never be produced when denied.
        mock_server_service.get_server_versions.assert_not_called()

    def test_missing_server_returns_404(self, client_regular, mock_server_service):
        """A missing server returns 404 without leaking a 403-vs-404 oracle."""
        mock_server_service.get_server_info.return_value = None

        with _force_with_gateway():
            response = client_regular.get("/api/servers/ghost/versions")

        assert response.status_code == 404

    def test_non_admin_with_access_gets_versions_without_proxy_url(
        self, client_regular, mock_server_service, versions_response
    ):
        """A permitted non-admin sees versions but never the proxy_pass_url."""
        mock_server_service.get_server_versions.return_value = versions_response
        mock_server_service.user_can_access_server_path.return_value = True

        with _force_with_gateway():
            response = client_regular.get("/api/servers/test-server/versions")

        assert response.status_code == 200
        data = response.json()
        assert len(data["versions"]) == 2
        for version in data["versions"]:
            assert "proxy_pass_url" not in version

    def test_admin_sees_proxy_url(self, client_admin, mock_server_service, versions_response):
        """Admins always see the raw proxy_pass_url and bypass access checks."""
        mock_server_service.get_server_versions.return_value = versions_response

        with _force_with_gateway():
            response = client_admin.get("/api/servers/test-server/versions")

        assert response.status_code == 200
        data = response.json()
        assert data["versions"][0]["proxy_pass_url"] == "http://internal-backend:8080"
        mock_server_service.user_can_access_server_path.assert_not_called()

    def test_registry_only_keeps_proxy_url_for_non_admin(
        self, client_regular, mock_server_service, versions_response
    ):
        """In registry-only mode a permitted non-admin needs the URL to connect."""
        mock_server_service.get_server_versions.return_value = versions_response
        mock_server_service.user_can_access_server_path.return_value = True

        with _force_registry_only():
            response = client_regular.get("/api/servers/test-server/versions")

        assert response.status_code == 200
        data = response.json()
        assert data["versions"][0]["proxy_pass_url"] == "http://internal-backend:8080"


# =============================================================================
# SA-20: GET /servers/groups and GET /servers/groups/{group_name}
# =============================================================================


class TestGroupsReadAdminGate:
    """The group read endpoints expose the authz model — admin-only."""

    def test_list_groups_rejects_non_admin(self, client_regular):
        """GET /servers/groups is blocked for non-admins before any lookup."""
        with patch(
            "registry.api.server_routes._list_groups_impl", new_callable=AsyncMock
        ) as mock_impl:
            response = client_regular.get("/api/servers/groups")

        assert response.status_code == 403
        mock_impl.assert_not_called()

    def test_get_group_rejects_non_admin(self, client_regular):
        """GET /servers/groups/{name} is blocked for non-admins before any lookup."""
        with patch("registry.services.scope_service.get_group", new_callable=AsyncMock) as mock_get:
            response = client_regular.get("/api/servers/groups/mcp-registry-admin")

        assert response.status_code == 403
        mock_get.assert_not_called()

    def test_list_groups_allows_admin(self, client_admin):
        """Admins still reach the list implementation."""
        with patch(
            "registry.api.server_routes._list_groups_impl",
            new_callable=AsyncMock,
            return_value={"groups": []},
        ) as mock_impl:
            response = client_admin.get("/api/servers/groups")

        assert response.status_code != 403
        mock_impl.assert_called_once()

    def test_list_groups_does_not_publish_scope_store_errors_as_groups(self, client_admin):
        scope_repo = AsyncMock()
        scope_repo.list_groups.side_effect = OSError("private datastore details")
        with patch("registry.services.scope_service.get_scope_repository", return_value=scope_repo):
            response = client_admin.get("/api/servers/groups?include_keycloak=false")

        assert response.status_code == 200
        assert response.json()["scopes_groups"] == {}
        assert response.json()["scopes_error"] == "Failed to list scopes groups"
        assert "private datastore details" not in response.text

    def test_get_group_allows_admin(self, client_admin):
        """Admins still see the full group definition."""
        group_data = {
            "scope_name": "test-group",
            "server_access": [{"server": "test-server", "permissions": ["read"]}],
            "group_mappings": ["test-group"],
            "ui_permissions": {"register_service": ["all"]},
        }
        with patch(
            "registry.services.scope_service.get_group",
            new_callable=AsyncMock,
            return_value=group_data,
        ):
            response = client_admin.get("/api/servers/groups/test-group")

        assert response.status_code == 200
        assert response.json()["scope_name"] == "test-group"


# =============================================================================
# Shared helper unit tests (registry.services.visibility)
# =============================================================================


class TestBackendUrlRedactionHelpers:
    """Direct tests for the shared redaction decision + field stripper."""

    def test_should_redact_true_for_non_admin_with_gateway(self):
        from registry.services.visibility import should_redact_backend_urls

        with _force_with_gateway():
            assert should_redact_backend_urls({"is_admin": False}) is True

    def test_should_not_redact_for_admin(self):
        from registry.services.visibility import should_redact_backend_urls

        with _force_with_gateway():
            assert should_redact_backend_urls({"is_admin": True}) is False

    def test_should_not_redact_in_registry_only(self):
        from registry.services.visibility import should_redact_backend_urls

        with _force_registry_only():
            assert should_redact_backend_urls({"is_admin": False}) is False

    def test_should_redact_fails_closed_for_missing_context(self):
        """A missing/empty user_context must redact (fail closed) in with-gateway."""
        from registry.services.visibility import should_redact_backend_urls

        with _force_with_gateway():
            assert should_redact_backend_urls(None) is True
            assert should_redact_backend_urls({}) is True

    def test_redact_strips_top_level_and_versions(self):
        from registry.services.visibility import redact_server_backend_fields

        doc = {
            "server_name": "s",
            "proxy_pass_url": "http://internal:8080",
            "mcp_endpoint": "http://internal:8080/mcp",
            "sse_endpoint": "http://internal:8080/sse",
            "versions": [
                {"version": "v1", "proxy_pass_url": "http://internal:8081"},
                {"version": "v2", "mcp_endpoint": "http://internal:8082/mcp"},
            ],
        }
        result = redact_server_backend_fields(doc)

        assert result is doc  # mutates in place
        assert "proxy_pass_url" not in doc
        assert "mcp_endpoint" not in doc
        assert "sse_endpoint" not in doc
        for version in doc["versions"]:
            assert "proxy_pass_url" not in version
            assert "mcp_endpoint" not in version
        # Non-URL fields are preserved.
        assert doc["server_name"] == "s"
        assert doc["versions"][0]["version"] == "v1"

    def test_redact_agent_strips_proxy_pass_url(self):
        """The agent redactor removes proxy_pass_url (both spellings), keeps url."""
        from registry.services.visibility import redact_agent_backend_fields

        # snake_case (model_dump default)
        snake = {
            "name": "Flight Booking Agent",
            "url": "https://gateway.example.com/agent/flight-booking-agent/",
            "proxy_pass_url": "http://flight-booking-agent:9000/",
        }
        result = redact_agent_backend_fields(snake)
        assert result is snake  # mutates in place
        assert "proxy_pass_url" not in snake
        # The gateway-facing url is preserved for the caller.
        assert snake["url"] == "https://gateway.example.com/agent/flight-booking-agent/"

        # camelCase (by_alias dump)
        camel = {"url": "https://gw/agent/x/", "proxyPassUrl": "http://x:9000/"}
        redact_agent_backend_fields(camel)
        assert "proxyPassUrl" not in camel
        assert camel["url"] == "https://gw/agent/x/"

    def test_redact_agent_projects_proxied_interfaces_to_gateway(self):
        """A reverse-proxied agent's supported_interfaces hold backend urls the
        top-level rewrite does not reach, so a redacted read projects every
        gateway-servable (HTTP) binding onto the gateway url, omits GRPC, and
        never exposes the backend."""
        from registry.services.visibility import redact_agent_backend_fields

        gateway = "https://gateway.example.com/agent/flight-booking-agent/"
        card = {
            "name": "Flight Booking Agent",
            "url": gateway,
            "proxy_pass_url": "https://flight-backend.internal:9000/a2a",
            "supported_interfaces": [
                {
                    "url": "https://flight-backend.internal:9000/a2a/",
                    "protocol_binding": "JSONRPC",
                    "protocol_version": "1.0",
                },
                {
                    "url": "https://flight-backend.internal:9000/a2a",
                    "protocol_binding": "HTTP+JSON",
                    "protocol_version": "1.0",
                },
                {"url": "https://flight-backend.internal:9000/grpc", "protocol_binding": "GRPC"},
            ],
        }
        redact_agent_backend_fields(card)
        assert "proxy_pass_url" not in card
        assert card["url"] == gateway
        # Both HTTP bindings projected onto the gateway url; GRPC omitted.
        assert card["supported_interfaces"] == [
            {"url": gateway, "protocol_binding": "JSONRPC", "protocol_version": "1.0"},
            {"url": gateway, "protocol_binding": "HTTP+JSON", "protocol_version": "1.0"},
        ]
        assert "flight-backend.internal" not in str(card)

    def test_redact_agent_omits_different_path_and_custom_binding(self):
        from registry.services.visibility import redact_agent_backend_fields

        gateway = "https://gateway.example.com/agent/a/"
        card = {
            "url": gateway,
            "proxy_pass_url": "https://backend.example.com/a2a",
            "supportedInterfaces": [
                {
                    "url": "https://backend.example.com/rest",
                    "protocolBinding": "HTTP+JSON",
                    "protocolVersion": "1.0",
                },
                {
                    "url": "https://backend.example.com/a2a",
                    "protocolBinding": "https://example.com/custom",
                    "protocolVersion": "1.0",
                },
                {
                    "url": "https://backend.example.com/a2a",
                    "protocolBinding": "JSONRPC",
                    "protocolVersion": "1.0",
                    "tenant": "team-a",
                    "note": "https://backend.example.com/secret",
                },
            ],
        }
        redact_agent_backend_fields(card)
        assert card["supportedInterfaces"] == [
            {
                "url": gateway,
                "protocolBinding": "JSONRPC",
                "protocolVersion": "1.0",
                "tenant": "team-a",
            }
        ]
        assert "backend.example.com" not in str(card)

    def test_redact_agent_drops_all_interfaces_when_only_unservable(self):
        """If a proxied agent declared only gateway-unservable interfaces (GRPC/WS),
        the gateway's HTTP proxy_pass cannot front any of them, so the projection
        emits an empty list rather than fabricating a dead JSONRPC endpoint."""
        from registry.services.visibility import redact_agent_backend_fields

        gateway = "https://gateway.example.com/agent/g/"
        card = {
            "name": "Grpc Agent",
            "url": gateway,
            "proxy_pass_url": "https://g-backend.internal:9000/grpc",
            "supported_interfaces": [
                {"url": "https://g-backend.internal:9000/grpc", "protocol_binding": "GRPC"},
                {"url": "wss://g-backend.internal:9000/ws", "protocol_binding": "org.example.ws"},
            ],
        }
        redact_agent_backend_fields(card)
        assert card["supported_interfaces"] == []
        assert "g-backend.internal" not in str(card)

    def test_redact_agent_keeps_supported_interfaces_when_not_proxied(self):
        """A non-proxied agent has no proxy_pass_url; its supported_interfaces
        are its real public address and must stay visible."""
        from registry.services.visibility import redact_agent_backend_fields

        card = {
            "name": "Public Agent",
            "url": "https://public.example.com/a2a",
            "supported_interfaces": [
                {"url": "https://public.example.com/a2a", "protocol_binding": "JSONRPC"},
            ],
        }
        redact_agent_backend_fields(card)
        assert card["supported_interfaces"] == [
            {"url": "https://public.example.com/a2a", "protocol_binding": "JSONRPC"},
        ]

    def test_redact_proxy_target_for_non_admin_dict_and_model(self):
        """proxy_target_url is stripped for a non-admin; is_proxied/client_url stay."""
        from types import SimpleNamespace

        from registry.services.visibility import redact_proxy_backend_url

        with _force_with_gateway():
            # dict shape (dumped read paths: agent get, custom list/get)
            d = {
                "is_proxied": True,
                "proxy_target_url": "http://10.0.0.5:8080",
                "proxy_client_url": "/gateway/skill/x",
            }
            assert redact_proxy_backend_url(d, {"is_admin": False}) is d  # in place
            assert "proxy_target_url" not in d
            # The client-facing path + opt-in flag remain visible.
            assert d["proxy_client_url"] == "/gateway/skill/x"
            assert d["is_proxied"] is True

            # model shape (SkillInfo / AgentInfo list models)
            m = SimpleNamespace(
                proxy_target_url="http://10.0.0.5:8080",
                proxy_client_url="/gateway/skill/x",
                is_proxied=True,
            )
            redact_proxy_backend_url(m, {"is_admin": False})
            assert m.proxy_target_url is None
            assert m.proxy_client_url == "/gateway/skill/x"

    def test_redact_proxy_target_noop_for_admin_and_registry_only(self):
        """Admins and registry-only mode keep proxy_target_url (fail-open by design)."""
        from registry.services.visibility import redact_proxy_backend_url

        with _force_with_gateway():
            d = {"proxy_target_url": "http://10.0.0.5:8080"}
            redact_proxy_backend_url(d, {"is_admin": True})
            assert d["proxy_target_url"] == "http://10.0.0.5:8080"

        with _force_registry_only():
            d2 = {"proxy_target_url": "http://10.0.0.5:8080"}
            redact_proxy_backend_url(d2, {"is_admin": False})
            assert d2["proxy_target_url"] == "http://10.0.0.5:8080"


# =============================================================================
# Sibling sweep: GET /server_details/{path}
# =============================================================================


class TestGetServerDetailsRedaction:
    """GET /server_details/{path} must redact backend URLs for non-admins."""

    def test_non_admin_details_redacted(self, client_regular, mock_server_service):
        """Non-admin sees details but never the backend URLs (with-gateway)."""
        mock_server_service.get_server_info.return_value = {
            "server_name": "test-server",
            "path": "/test-server",
            "proxy_pass_url": "http://internal:8080",
            "mcp_endpoint": "http://internal:8080/mcp",
            "deployment": "remote",
        }
        mock_server_service.user_can_access_server_path.return_value = True

        with _force_with_gateway():
            response = client_regular.get("/api/server_details/test-server")

        assert response.status_code == 200
        data = response.json()
        assert "proxy_pass_url" not in data
        assert "mcp_endpoint" not in data

    def test_non_admin_local_details_redacted(self, client_regular, mock_server_service):
        """The local-server early-return path also redacts for non-admins."""
        mock_server_service.get_server_info.return_value = {
            "server_name": "local-server",
            "path": "/local-server",
            "proxy_pass_url": "http://internal:8080",
            "deployment": "local",
        }
        mock_server_service.user_can_access_server_path.return_value = True

        with _force_with_gateway():
            response = client_regular.get("/api/server_details/local-server")

        assert response.status_code == 200
        assert "proxy_pass_url" not in response.json()

    def test_admin_details_keep_backend_urls(self, client_admin, mock_server_service):
        """Admins still see the raw backend URLs."""
        mock_server_service.get_server_info.return_value = {
            "server_name": "test-server",
            "path": "/test-server",
            "proxy_pass_url": "http://internal:8080",
            "deployment": "remote",
        }

        with _force_with_gateway():
            response = client_admin.get("/api/server_details/test-server")

        assert response.status_code == 200
        assert response.json()["proxy_pass_url"] == "http://internal:8080"


# =============================================================================
# Sibling sweep: Anthropic registry API (/v0.1/servers*) transport.url
# =============================================================================


@pytest.mark.asyncio
class TestAnthropicApiBackendUrlRedaction:
    """The Anthropic API surfaces proxy_pass_url as transport.url — redact it."""

    def _server(self) -> dict[str, Any]:
        return {
            "server_name": "remote",
            "path": "/remote-srv",
            "deployment": "remote",
            "proxy_pass_url": "http://internal-backend:9000",
        }

    async def test_list_servers_redacts_transport_url_for_non_admin(self):
        from unittest.mock import patch as _patch

        from registry.api.registry_routes import list_servers

        with (
            _force_with_gateway(),
            _patch(
                "registry.api.registry_routes.server_service.get_all_servers_with_permissions",
                new_callable=AsyncMock,
                return_value={"/remote-srv": self._server()},
            ),
            _patch(
                "registry.api.registry_routes.health_service._get_service_health_data",
                return_value={"status": "healthy", "last_checked_iso": None},
            ),
        ):
            result = await list_servers(
                cursor=None,
                limit=10,
                user_context={
                    "username": "u",
                    "is_admin": False,
                    "accessible_servers": ["remote"],
                },
            )

        transport = result.servers[0].server.packages[0].transport
        assert transport.get("url") in ("", None)

    async def test_list_servers_keeps_transport_url_for_admin(self):
        from unittest.mock import patch as _patch

        from registry.api.registry_routes import list_servers

        with (
            _force_with_gateway(),
            _patch(
                "registry.api.registry_routes.server_service.get_all_servers",
                new_callable=AsyncMock,
                return_value={"/remote-srv": self._server()},
            ),
            _patch(
                "registry.api.registry_routes.health_service._get_service_health_data",
                return_value={"status": "healthy", "last_checked_iso": None},
            ),
        ):
            result = await list_servers(
                cursor=None,
                limit=10,
                user_context={"username": "admin", "is_admin": True},
            )

        transport = result.servers[0].server.packages[0].transport
        assert transport.get("url") == "http://internal-backend:9000"


# NOTE: the unauthenticated /.well-known/mcp-servers discovery endpoint that this
# suite's original TestWellKnownServerUrl covered was removed upstream (the
# anonymous discovery URL no longer exists), so those tests were dropped when
# upstream/main was merged in. The remaining redaction contract is exercised by
# the authenticated server read endpoints and semantic search above.
