"""
Unit tests for registry/api/server_routes.py

Tests the main server routes including:
- GET / - Main dashboard
- GET /servers - JSON API for servers list
- POST /toggle/{service_path:path} - Toggle service on/off
- POST /register - Register new service
- POST /internal/register - Internal registration with JWT Bearer Auth
- POST /internal/remove - Internal removal with JWT Bearer Auth
"""

import json
import logging
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.templating import Jinja2Templates
from fastapi.testclient import TestClient

from registry.auth.internal import generate_internal_token
from registry.schemas.registration_gate_models import RegistrationGateResult

logger = logging.getLogger(__name__)


# =============================================================================
# AUTH MOCK FIXTURES (Following test_search_integration.py pattern)
# =============================================================================


@pytest.fixture
def admin_user_context() -> dict[str, Any]:
    """Create admin user context."""
    return {
        "username": "admin",
        "is_admin": True,
        "groups": ["mcp-registry-admin"],
        "scopes": ["mcp-servers-unrestricted/read", "mcp-servers-unrestricted/execute"],
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "accessible_agents": ["all"],
        "ui_permissions": {
            "list_service": ["all"],
            "toggle_service": ["all"],
            "register_service": ["all"],
            "view_tools": ["all"],
            "refresh_service": ["all"],
            "modify_service": ["all"],
        },
        "auth_method": "session",
    }


@pytest.fixture
def regular_user_context() -> dict[str, Any]:
    """Create regular (non-admin) user context."""
    return {
        "username": "testuser",
        "is_admin": False,
        "groups": ["test-group"],
        "scopes": ["test-server/read"],
        "accessible_servers": ["test-server"],
        "accessible_services": ["test-server"],
        "accessible_agents": ["test-agent"],
        "ui_permissions": {"list_service": ["test-server"], "view_tools": ["test-server"]},
        "auth_method": "session",
    }


@pytest.fixture
def mock_auth_admin(admin_user_context, mock_settings):
    """
    Mock authentication dependencies with admin user.
    Following test_search_integration.py pattern.
    Note: depends on mock_settings to ensure environment is set up before importing app.
    """
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app

    def mock_enhanced_auth_override():
        return admin_user_context

    def mock_nginx_proxied_auth_override():
        return admin_user_context

    # Override dependencies at the app level
    app.dependency_overrides[enhanced_auth] = mock_enhanced_auth_override
    app.dependency_overrides[nginx_proxied_auth] = mock_nginx_proxied_auth_override

    yield admin_user_context

    # Cleanup
    app.dependency_overrides.clear()


@pytest.fixture
def mock_auth_regular(regular_user_context, mock_settings):
    """
    Mock authentication dependencies with regular user.
    Note: depends on mock_settings to ensure environment is set up before importing app.
    """
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app

    def mock_enhanced_auth_override():
        return regular_user_context

    def mock_nginx_proxied_auth_override():
        return regular_user_context

    # Override dependencies at the app level
    app.dependency_overrides[enhanced_auth] = mock_enhanced_auth_override
    app.dependency_overrides[nginx_proxied_auth] = mock_nginx_proxied_auth_override

    yield regular_user_context

    # Cleanup
    app.dependency_overrides.clear()


# =============================================================================
# SERVICE MOCK FIXTURES
# =============================================================================


@pytest.fixture
def mock_server_service():
    """Mock server_service dependency."""
    mock_service = MagicMock()
    mock_service.get_all_servers = AsyncMock(return_value={})
    mock_service.get_all_servers_with_permissions = AsyncMock(return_value={})
    mock_service.get_server_info = AsyncMock(return_value=None)
    mock_service.is_service_enabled = AsyncMock(return_value=True)
    mock_service.toggle_service = AsyncMock(return_value=True)
    # register_server now returns a dict with success, message, is_new_version
    mock_service.register_server = AsyncMock(
        return_value={
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }
    )
    mock_service.update_server = AsyncMock(return_value=True)
    # $unset companion to update_server: the edit routes call it to genuinely remove
    # cleared credential fields, which a {"$set"} merge cannot express.
    mock_service.remove_server_fields = AsyncMock(return_value=None)
    mock_service.remove_server = AsyncMock(return_value=True)
    mock_service.get_enabled_services = AsyncMock(return_value=[])
    mock_service.user_can_access_server_path = AsyncMock(return_value=True)
    return mock_service


@pytest.fixture
def mock_health_service():
    """Mock health_service dependency."""
    mock_service = MagicMock()
    mock_service._get_service_health_data = MagicMock(
        return_value={"status": "healthy", "last_checked_iso": "2025-01-01T00:00:00Z"}
    )
    mock_service.perform_immediate_health_check = AsyncMock(return_value=("healthy", None))
    mock_service.broadcast_health_update = AsyncMock()
    return mock_service


@pytest.fixture
def mock_security_scanner_service():
    """Mock security_scanner_service dependency."""
    from registry.schemas.security import SecurityScanConfig, SecurityScanResult

    mock_service = MagicMock()

    # Return config with scanning disabled to avoid scan during registration
    mock_service.get_scan_config.return_value = SecurityScanConfig(
        enabled=False, scan_on_registration=False, block_unsafe_servers=False
    )

    # If scan is called anyway, return a passing result
    mock_service.scan_server = AsyncMock(
        return_value=SecurityScanResult(
            server_url="http://localhost:9000/mcp",
            server_path="/test-server",
            scan_timestamp="2025-01-01T00:00:00Z",
            is_safe=True,
            critical_issues=0,
            high_severity=0,
            medium_severity=0,
            low_severity=0,
            analyzers_used=["yara"],
            raw_output={},
            scan_failed=False,
        )
    )

    # Bulk scan-summary lookup used by the servers list endpoint (path -> summary).
    mock_service.get_scan_summaries = AsyncMock(return_value={})

    return mock_service


@pytest.fixture
def mock_nginx_service():
    """Mock nginx_service dependency."""
    mock_service = MagicMock()
    mock_service.generate_config_async = AsyncMock()
    return mock_service


@pytest.fixture
def mock_nginx_reload_scheduler():
    """Mock nginx_reload_scheduler dependency."""
    mock_scheduler = MagicMock()
    mock_scheduler.mark_dirty = MagicMock()
    mock_scheduler.flush_now = AsyncMock()
    return mock_scheduler


@pytest.fixture
def mock_templates():
    """Mock Jinja2 templates."""
    mock = MagicMock(spec=Jinja2Templates)
    mock.TemplateResponse = MagicMock(return_value=MagicMock(status_code=200))
    return mock


@pytest.fixture
def sample_server_info() -> dict[str, Any]:
    """Create sample server info for testing."""
    return {
        "server_name": "test-server",
        "description": "A test server",
        "path": "/test-server",
        "proxy_pass_url": "http://localhost:8080",
        "tags": ["test", "demo"],
        "num_tools": 5,
        "license": "MIT",
        "tool_list": [
            {"name": "test_tool", "description": "A test tool", "inputSchema": {"type": "object"}}
        ],
    }


@pytest.fixture
def mock_search_repo():
    """Mock search repository for search indexing calls."""
    mock = AsyncMock()
    mock.index_server = AsyncMock()
    mock.index_agent = AsyncMock()
    mock.remove_entity = AsyncMock()
    return mock


@pytest.fixture
def test_client_admin(
    mock_settings,
    mock_server_service,
    mock_health_service,
    mock_nginx_service,
    mock_nginx_reload_scheduler,
    mock_security_scanner_service,
    mock_auth_admin,
    admin_user_context,
    mock_search_repo,
):
    """Create FastAPI test client with admin auth and all services mocked."""

    # For /api/ route, enhanced_auth is called directly (not as dependency)
    def mock_enhanced_auth_func(session=None):
        return admin_user_context

    # Patch services - server_service is imported at module level, others are lazy imports
    # For module-level imports, patch where used: registry.api.server_routes.server_service
    with (
        patch("registry.api.server_routes.server_service", mock_server_service),
        patch("registry.health.service.health_service", mock_health_service),
        patch("registry.core.nginx_service.nginx_service", mock_nginx_service),
        patch("registry.core.nginx_service.nginx_reload_scheduler", mock_nginx_reload_scheduler),
        patch("registry.api.server_routes.security_scanner_service", mock_security_scanner_service),
        patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        patch("registry.api.server_routes.enhanced_auth", mock_enhanced_auth_func),
        patch("registry.repositories.factory.get_search_repository", return_value=mock_search_repo),
    ):
        from registry.auth.csrf import verify_csrf_token_flexible
        from registry.main import app

        # Override CSRF verification for tests
        app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

        # Create client with session cookie (uses the default cookie name mcp_gateway_session)
        client = TestClient(app, cookies={"mcp_gateway_session": "test-session"})
        yield client

        app.dependency_overrides.pop(verify_csrf_token_flexible, None)


@pytest.fixture
def test_client_regular(
    mock_settings,
    mock_server_service,
    mock_health_service,
    mock_nginx_service,
    mock_nginx_reload_scheduler,
    mock_security_scanner_service,
    mock_auth_regular,
    regular_user_context,
    mock_search_repo,
):
    """Create FastAPI test client with regular user auth and all services mocked."""

    # For /api/ route, enhanced_auth is called directly (not as dependency)
    def mock_enhanced_auth_func(session=None):
        return regular_user_context

    # Patch services - server_service is imported at module level, others are lazy imports
    with (
        patch("registry.api.server_routes.server_service", mock_server_service),
        patch("registry.health.service.health_service", mock_health_service),
        patch("registry.core.nginx_service.nginx_service", mock_nginx_service),
        patch("registry.core.nginx_service.nginx_reload_scheduler", mock_nginx_reload_scheduler),
        patch("registry.api.server_routes.security_scanner_service", mock_security_scanner_service),
        patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        patch("registry.api.server_routes.enhanced_auth", mock_enhanced_auth_func),
        patch("registry.repositories.factory.get_search_repository", return_value=mock_search_repo),
    ):
        from registry.auth.csrf import verify_csrf_token_flexible
        from registry.main import app

        # Override CSRF verification for tests
        app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

        # Create client with session cookie (uses the default cookie name mcp_gateway_session)
        client = TestClient(app, cookies={"mcp_gateway_session": "test-session"})
        yield client

        app.dependency_overrides.pop(verify_csrf_token_flexible, None)


@pytest.fixture
def test_client_no_auth(
    mock_settings,
    mock_server_service,
    mock_health_service,
    mock_nginx_service,
    mock_security_scanner_service,
    mock_search_repo,
):
    """Create FastAPI test client without auth mocking."""
    # Patch services - server_service is imported at module level, others are lazy imports
    with (
        patch("registry.api.server_routes.server_service", mock_server_service),
        patch("registry.health.service.health_service", mock_health_service),
        patch("registry.core.nginx_service.nginx_service", mock_nginx_service),
        patch("registry.api.server_routes.security_scanner_service", mock_security_scanner_service),
        patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        patch("registry.repositories.factory.get_search_repository", return_value=mock_search_repo),
    ):
        from registry.main import app

        # Clear any leftover auth overrides
        app.dependency_overrides.clear()
        client = TestClient(app)
        yield client


# =============================================================================
# TEST GET / - Main Dashboard
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestRootDashboard:
    """Tests for GET / endpoint."""

    def test_no_session_cookie_redirects_to_login(self, test_client_no_auth):
        """Test that missing session cookie redirects to login page."""
        # Act
        response = test_client_no_auth.get("/api/", follow_redirects=False)

        # Assert - without auth, should redirect to login
        assert response.status_code == 302
        assert response.headers["location"] == "/login"

    @pytest.mark.skip(
        reason="Root dashboard uses Cookie() parameter which requires complex session mocking. "
        "Business logic is tested via TestGetServersJSON.test_admin_gets_all_servers"
    )
    def test_admin_sees_all_servers(self, test_client_admin, mock_server_service):
        """Test that admin user sees all servers."""
        pass

    @pytest.mark.skip(
        reason="Root dashboard uses Cookie() parameter which requires complex session mocking. "
        "Business logic is tested via TestGetServersJSON.test_non_admin_gets_filtered_servers"
    )
    def test_non_admin_sees_filtered_servers(
        self, test_client_regular, mock_server_service, regular_user_context
    ):
        """Test that non-admin user sees only accessible servers."""
        pass

    @pytest.mark.skip(
        reason="Root dashboard uses Cookie() parameter which requires complex session mocking. "
        "Business logic is tested via TestGetServersJSON.test_search_query_filters_results"
    )
    def test_search_query_filters_services(self, test_client_admin, mock_server_service):
        """Test that search query filters services by name, description, and tags."""
        pass


# =============================================================================
# TEST GET /servers - JSON API
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestGetServersJSON:
    """Tests for GET /servers endpoint."""

    def test_admin_gets_all_servers(self, test_client_admin, mock_server_service):
        """Test that admin user gets all servers via JSON API (fast path)."""
        # Arrange - admin with no filters uses fast path (get_servers_paginated)
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(
                {
                    "/server1": {
                        "server_name": "Server 1",
                        "description": "Test 1",
                        "tags": [],
                        "num_tools": 3,
                        "license": "MIT",
                        "proxy_pass_url": "http://localhost:8080",
                    }
                },
                1,
            )
        )

        # Act
        response = test_client_admin.get("/api/servers")

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "servers" in data
        assert len(data["servers"]) == 1
        assert data["total_count"] == 1
        assert data["limit"] == 20
        assert data["offset"] == 0
        assert data["has_next"] is False
        mock_server_service.get_servers_paginated.assert_called_once_with(
            skip=0, limit=20, exclude_tool_list=False, metadata_paths=None
        )

    def test_pending_route_hides_previous_url_scan_summary(
        self, test_client_admin, mock_server_service, mock_security_scanner_service
    ):
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(
                {
                    "/server1": {
                        "server_name": "Server 1",
                        "proxy_pass_url": "https://example.com/mcp",
                        "security_scan_pending": True,
                    }
                },
                1,
            )
        )
        mock_security_scanner_service.get_scan_summaries.return_value = {
            "/server1": {"is_safe": True}
        }
        response = test_client_admin.get("/api/servers")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["security_scan_pending"] is True
        assert server["security_scan"] is None
        assert "pending_route_scan_id" not in server

    def test_list_response_includes_local_server_fields(
        self, test_client_admin, mock_server_service
    ):
        """GET /api/servers must surface deployment + local_runtime so the
        frontend can render the LOCAL badge and the connect modal can emit a
        stdio launch recipe."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(
                {
                    "/local-weather": {
                        "server_name": "Local Weather",
                        "description": "stdio",
                        "tags": ["security-pending-local"],
                        "num_tools": 0,
                        "license": "MIT",
                        "deployment": "local",
                        "local_runtime": {
                            "type": "npx",
                            "package": "@acme/weather-mcp",
                            "version": "1.0.0",
                        },
                        "registered_by": "admin",
                    },
                    "/remote-srv": {
                        "server_name": "Remote",
                        "description": "http",
                        "tags": [],
                        "num_tools": 5,
                        "license": "Apache-2.0",
                        "proxy_pass_url": "http://upstream:9000",
                        "deployment": "remote",
                    },
                },
                2,
            )
        )

        response = test_client_admin.get("/api/servers")
        assert response.status_code == 200
        servers_by_path = {s["path"]: s for s in response.json()["servers"]}

        local = servers_by_path["/local-weather"]
        assert local["deployment"] == "local"
        assert local["local_runtime"]["type"] == "npx"
        assert local["local_runtime"]["package"] == "@acme/weather-mcp"
        assert local["registered_by"] == "admin"

        # Remote servers carry deployment too (default echoed back).
        remote = servers_by_path["/remote-srv"]
        assert remote["deployment"] == "remote"
        assert remote["local_runtime"] is None

    def test_non_admin_gets_filtered_servers(
        self, test_client_regular, mock_server_service, regular_user_context
    ):
        """Test that non-admin user gets only accessible servers."""
        # Arrange
        mock_server_service.get_all_servers_with_permissions.return_value = {
            "/test-server": {
                "server_name": "test-server",
                "description": "Test",
                "tags": [],
                "num_tools": 2,
                "license": "Apache-2.0",
                "proxy_pass_url": "http://localhost:9000",
            }
        }

        # Act
        response = test_client_regular.get("/api/servers")

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "servers" in data
        assert len(data["servers"]) == 1
        assert data["servers"][0]["display_name"] == "test-server"

    def test_search_query_filters_results(self, test_client_admin, mock_server_service):
        """Test that search query filters server results."""
        # Arrange
        mock_server_service.get_all_servers.return_value = {
            "/server1": {
                "server_name": "Python Server",
                "description": "A Python-based server",
                "tags": ["python"],
                "num_tools": 3,
                "license": "MIT",
                "proxy_pass_url": "http://localhost:8080",
            },
            "/server2": {
                "server_name": "Node Server",
                "description": "A Node.js-based server",
                "tags": ["nodejs"],
                "num_tools": 2,
                "license": "MIT",
                "proxy_pass_url": "http://localhost:8081",
            },
        }

        # Act
        response = test_client_admin.get("/api/servers?query=python")

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert "servers" in data
        assert len(data["servers"]) == 1
        assert "Python" in data["servers"][0]["display_name"]

    def test_returns_health_status(
        self, test_client_admin, mock_server_service, mock_health_service
    ):
        """Test that server list includes health status (fast path)."""
        # Arrange - admin with no filters uses fast path
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(
                {
                    "/server1": {
                        "server_name": "Server 1",
                        "description": "Test",
                        "tags": [],
                        "num_tools": 3,
                        "license": "MIT",
                        "proxy_pass_url": "http://localhost:8080",
                    }
                },
                1,
            )
        )
        mock_health_service._get_service_health_data.return_value = {
            "status": "healthy",
            "last_checked_iso": "2025-01-01T12:00:00Z",
        }

        # Act
        response = test_client_admin.get("/api/servers")

        # Assert
        assert response.status_code == 200
        data = response.json()
        assert data["servers"][0]["health_status"] == "healthy"
        assert data["servers"][0]["last_checked_iso"] == "2025-01-01T12:00:00Z"

    def test_include_tools_false_omits_tool_list(self, test_client_admin, mock_server_service):
        """include_tools=false drops the heavy tool_list but keeps num_tools
        from the stored doc, letting the dashboard render the tool-count badge
        without paying for per-server tool schemas + filtering."""
        # Arrange - server doc carries both num_tools and a populated tool_list
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(
                {
                    "/server1": {
                        "server_name": "Server 1",
                        "description": "Test",
                        "tags": [],
                        "num_tools": 3,
                        "license": "MIT",
                        "proxy_pass_url": "http://localhost:8080",
                        "tool_list": [
                            {"name": "tool_a", "description": "A"},
                            {"name": "tool_b", "description": "B"},
                            {"name": "tool_c", "description": "C"},
                        ],
                    }
                },
                1,
            )
        )

        # Act
        response = test_client_admin.get("/api/servers?include_tools=false")

        # Assert
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["tool_list"] == []
        assert server["num_tools"] == 3

    def test_include_tools_true_returns_tool_list(self, test_client_admin, mock_server_service):
        """Default (include_tools=true) still returns the per-server tool_list
        so API consumers keep full payloads."""
        # Arrange
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(
                {
                    "/server1": {
                        "server_name": "Server 1",
                        "description": "Test",
                        "tags": [],
                        "num_tools": 2,
                        "license": "MIT",
                        "proxy_pass_url": "http://localhost:8080",
                        "tool_list": [
                            {"name": "tool_a", "description": "A"},
                            {"name": "tool_b", "description": "B"},
                        ],
                    }
                },
                1,
            )
        )

        # Act
        response = test_client_admin.get("/api/servers")

        # Assert
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert len(server["tool_list"]) == 2
        assert server["num_tools"] == 2

    def _mcp_app_server_page(self) -> tuple[dict, int]:
        """One server whose stored MCP App count (5) disagrees with its tool list (1)."""
        return (
            {
                "/budget": {
                    "server_name": "Budget",
                    "description": "Test",
                    "tags": [],
                    "num_tools": 2,
                    "num_mcp_app_tools": 5,
                    "license": "MIT",
                    "proxy_pass_url": "http://localhost:8080",
                    "tool_list": [
                        {
                            "name": "open_budget",
                            "description": "Open",
                            "ui_resource_uri": "ui://budget/view.html",
                            "ui_visibility": ["model", "app"],
                        },
                        {"name": "plain", "description": "No page"},
                    ],
                }
            },
            1,
        )

    def test_include_tools_false_returns_stored_mcp_app_count(
        self, test_client_admin, mock_server_service
    ):
        """Without the tool list, the badge count is the one the health check stored."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=self._mcp_app_server_page()
        )

        response = test_client_admin.get("/api/servers?include_tools=false")

        assert response.json()["servers"][0]["num_mcp_app_tools"] == 5

    def test_include_tools_true_recounts_mcp_app_tools(
        self, test_client_admin, mock_server_service
    ):
        """With the tool list loaded, the count comes from the tools the caller can see."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=self._mcp_app_server_page()
        )

        response = test_client_admin.get("/api/servers")

        assert response.json()["servers"][0]["num_mcp_app_tools"] == 1

    def test_status_filter_returns_only_matching(self, test_client_admin, mock_server_service):
        """?status=beta returns only beta servers (Issue #1330). Forces fallback path."""
        mock_server_service.get_all_servers = AsyncMock(
            return_value={
                "/a": {
                    "server_name": "A",
                    "description": "",
                    "tags": [],
                    "num_tools": 0,
                    "license": "MIT",
                    "proxy_pass_url": "http://x",
                    "status": "beta",
                },
                "/b": {
                    "server_name": "B",
                    "description": "",
                    "tags": [],
                    "num_tools": 0,
                    "license": "MIT",
                    "proxy_pass_url": "http://y",
                    "status": "draft",
                },
            }
        )

        response = test_client_admin.get("/api/servers?status=beta")

        assert response.status_code == 200
        servers = response.json()["servers"]
        assert {s["display_name"] for s in servers} == {"A"}

    def test_status_filter_active_includes_missing_status(
        self, test_client_admin, mock_server_service
    ):
        """?status=active also matches legacy docs with no status field."""
        mock_server_service.get_all_servers = AsyncMock(
            return_value={
                "/legacy": {
                    "server_name": "Legacy",
                    "description": "",
                    "tags": [],
                    "num_tools": 0,
                    "license": "MIT",
                    "proxy_pass_url": "http://x",
                    # no status field
                },
                "/draft": {
                    "server_name": "Draft",
                    "description": "",
                    "tags": [],
                    "num_tools": 0,
                    "license": "MIT",
                    "proxy_pass_url": "http://y",
                    "status": "draft",
                },
            }
        )

        response = test_client_admin.get("/api/servers?status=active")

        assert response.status_code == 200
        servers = response.json()["servers"]
        assert {s["display_name"] for s in servers} == {"Legacy"}

    def test_status_filter_invalid_returns_400(self, test_client_admin):
        """An invalid status value is rejected with 400."""
        response = test_client_admin.get("/api/servers?status=bogus")
        assert response.status_code == 400
        assert "Invalid status" in response.json()["detail"]


# =============================================================================
# TEST POST /toggle/{service_path:path} - Toggle Service
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestToggleService:
    """Tests for POST /toggle/{service_path:path} endpoint."""

    def test_toggle_service_on_success(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
        sample_server_info,
    ):
        """Test successful toggle service on."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.toggle_service.return_value = True

        # Patch at the actual module location (imported inside functions)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post("/api/toggle/test-server", data={"enabled": "on"})

            # Assert
            assert response.status_code == 200
            data = response.json()
            assert data["new_enabled_state"] is True
            assert data["service_path"] == "/test-server"
            mock_server_service.toggle_service.assert_called_once_with("/test-server", True)
            mock_nginx_reload_scheduler.flush_now.assert_called()

    def test_toggle_service_off_success(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        sample_server_info,
    ):
        """Test successful toggle service off."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.toggle_service.return_value = True

        # Patch at the actual module location (imported inside functions)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post("/api/toggle/test-server", data={"enabled": "off"})

            # Assert
            assert response.status_code == 200
            data = response.json()
            assert data["new_enabled_state"] is False
            assert data["status"] == "disabled"
            mock_server_service.toggle_service.assert_called_once_with("/test-server", False)

    def test_toggle_service_not_found(self, test_client_admin, mock_server_service):
        """Test toggle fails when service not found."""
        # Arrange
        mock_server_service.get_server_info.return_value = None

        # Act
        response = test_client_admin.post("/api/toggle/nonexistent", data={"enabled": "on"})

        # Assert
        assert response.status_code == 404
        assert "not registered" in response.json()["detail"]

    @pytest.mark.skip(
        reason="Bug in server_routes.py: local variable 'status' shadows imported 'status' module"
    )
    def test_toggle_service_no_permission(
        self, test_client_regular, mock_server_service, sample_server_info
    ):
        """Test toggle fails when user lacks toggle_service permission."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=False
        ):
            # Act
            response = test_client_regular.post("/api/toggle/test-server", data={"enabled": "on"})

            # Assert
            assert response.status_code == 403
            assert "permission" in response.json()["detail"].lower()

    @pytest.mark.skip(
        reason="Bug in server_routes.py: local variable 'status' shadows imported 'status' module"
    )
    def test_toggle_service_no_server_access(
        self, test_client_regular, mock_server_service, sample_server_info
    ):
        """Test toggle fails when non-admin user lacks server access."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.user_can_access_server_path.return_value = False

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_regular.post("/api/toggle/test-server", data={"enabled": "on"})

            # Assert
            assert response.status_code == 403
            assert "access" in response.json()["detail"].lower()

    def test_toggle_service_performs_health_check_when_enabling(
        self, test_client_admin, mock_server_service, mock_health_service, sample_server_info
    ):
        """Test that enabling a service triggers immediate health check."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.toggle_service.return_value = True
        mock_health_service.perform_immediate_health_check.return_value = ("healthy", None)

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post("/api/toggle/test-server", data={"enabled": "on"})

            # Assert
            assert response.status_code == 200
            mock_health_service.perform_immediate_health_check.assert_called_once_with(
                "/test-server"
            )
            mock_health_service.broadcast_health_update.assert_called_once_with("/test-server")


# =============================================================================
# TEST POST /register - Register Service
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestRegisterService:
    """Tests for POST /register endpoint."""

    def test_register_service_success(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Test successful service registration."""
        # Arrange - register_server returns a dict now
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        def fake_encrypt(entry):
            entry["auth_credential_encrypted"] = "registration-ciphertext"
            entry.pop("auth_credential", None)
            return entry

        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch(
                "registry.api.server_routes.encrypt_credential_in_server_dict",
                side_effect=fake_encrypt,
            ),
        ):
            # Act
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "New Server",
                    "description": "A new test server",
                    "path": "/new-server",
                    "proxy_pass_url": "http://localhost:9000",
                    "tags": "test, new",
                    "num_tools": 5,
                    "license": "MIT",
                    "auth_scheme": "bearer",
                    "auth_credential": "registration-plaintext",
                },
            )

            # Assert
            assert response.status_code == 201
            data = response.json()
            assert data["message"] == "Service registered successfully"
            assert data["service"]["server_name"] == "New Server"
            persisted = mock_server_service.register_server.call_args.args[0]
            assert persisted["auth_credential_encrypted"] == "registration-ciphertext"
            serialized = str(data)
            assert "auth_credential_encrypted" not in serialized
            assert "registration-ciphertext" not in serialized
            assert "registration-plaintext" not in serialized
            mock_server_service.register_server.assert_called_once()
            mock_nginx_reload_scheduler.mark_dirty.assert_called()

    def test_register_new_version_response_strips_encrypted_credential(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server version registered successfully",
            "is_new_version": True,
            "existing_version": "1.0.0",
        }

        def fake_encrypt(entry):
            entry["auth_credential_encrypted"] = "version-ciphertext"
            entry.pop("auth_credential", None)
            return entry

        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch(
                "registry.api.server_routes.encrypt_credential_in_server_dict",
                side_effect=fake_encrypt,
            ),
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Versioned Server",
                    "description": "A new version",
                    "path": "/versioned-server",
                    "proxy_pass_url": "http://localhost:9000",
                    "auth_scheme": "bearer",
                    "auth_credential": "version-plaintext",
                },
            )

        assert response.status_code == 201
        serialized = str(response.json())
        assert "auth_credential_encrypted" not in serialized
        assert "version-ciphertext" not in serialized
        assert "version-plaintext" not in serialized
        persisted = mock_server_service.register_server.call_args.args[0]
        assert persisted["auth_credential_encrypted"] == "version-ciphertext"

    def test_register_service_honors_supplied_id(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """A caller-supplied id reaches the persisted entry and the response (#1276)."""
        supplied_id = "arn:aws:bedrock:us-east-1:123456789012:server/my-server"
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
            patch("registry.api.server_routes.settings.allow_caller_supplied_asset_id", True),
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Id Server",
                    "description": "Server with a caller-supplied id",
                    "path": "/id-server",
                    "proxy_pass_url": "http://localhost:9000",
                    "tags": "test",
                    "num_tools": 0,
                    "license": "MIT",
                    "id": supplied_id,
                },
            )

        assert response.status_code == 201
        assert response.json()["service"]["id"] == supplied_id
        entry = mock_server_service.register_server.call_args.args[0]
        assert entry["id"] == supplied_id

    def test_register_service_rejects_invalid_id(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """A blank-after-strip supplied id is rejected with 422 (#1276).

        The /register form route has no Pydantic model, so resolve_asset_id is
        the only id validation -- the route maps InvalidAssetIdError to 422.
        The flag is enabled so this exercises the blank-id path, not the gate.
        """
        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
            patch("registry.api.server_routes.settings.allow_caller_supplied_asset_id", True),
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Bad Id Server",
                    "description": "Server with an invalid id",
                    "path": "/bad-id-server",
                    "proxy_pass_url": "http://localhost:9000",
                    "tags": "test",
                    "num_tools": 0,
                    "license": "MIT",
                    "id": "   ",
                },
            )

        assert response.status_code == 422
        mock_server_service.register_server.assert_not_called()

    @pytest.mark.parametrize(
        "proxy_pass_url",
        ["http://169.254.169.254/latest/meta-data/", "http://openapi-mcp:9876/s/evil/mcp"],
    )
    def test_register_api_refused_url_is_400_not_500(
        self,
        test_client_admin,
        mock_server_service,
        proxy_pass_url,
    ):
        """A URL the guard or the OpenAPI MCP ownership rule refuses is a 400 with the reason.

        The route's catch-all used to turn the UrlValidationError into a bare 500.
        """
        from registry.exceptions import UrlValidationError

        mock_server_service.get_server_info = AsyncMock(return_value=None)
        mock_server_service.register_server = AsyncMock(
            side_effect=UrlValidationError(proxy_pass_url, "refused by test")
        )
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_admin.post(
                "/api/servers/register",
                data={
                    "name": "Refused",
                    "description": "test",
                    "path": "/evil",
                    "proxy_pass_url": proxy_pass_url,
                },
            )

        assert response.status_code == 400
        assert "refused by test" in response.json()["detail"]

    def test_register_api_enforced_status_rejects_mismatch(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """POST /api/servers/register with status != enforced status returns 400.

        Regression test for issue #1330: enforcement must run on the PUBLIC
        register_service_api handler (/api/servers/register), not only the
        legacy /register route.
        """
        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch(
                "registry.services.lifecycle_events.settings.registration_enforced_status",
                "draft",
            ),
        ):
            response = test_client_admin.post(
                "/api/servers/register",
                data={
                    "name": "Enf Mismatch",
                    "description": "test",
                    "path": "/enf-mismatch",
                    "proxy_pass_url": "http://localhost:9000",
                    "status": "active",
                },
            )

        assert response.status_code == 400
        assert "draft" in response.json()["detail"].lower()
        mock_server_service.register_server.assert_not_called()

    def test_register_api_enforced_status_forces_missing(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """POST /api/servers/register with no status is forced to the enforced value."""
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }
        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch(
                "registry.services.lifecycle_events.settings.registration_enforced_status",
                "draft",
            ),
        ):
            response = test_client_admin.post(
                "/api/servers/register",
                data={
                    "name": "Enf Missing",
                    "description": "test",
                    "path": "/enf-missing",
                    "proxy_pass_url": "http://localhost:9000",
                },
            )

        assert response.status_code == 201
        # The persisted server_entry carries the forced status.
        persisted = mock_server_service.register_server.call_args[0][0]
        assert persisted["status"] == "draft"

    def test_register_api_no_enforcement_keeps_status(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """With enforcement unset, an explicit status is preserved (backwards compat)."""
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }
        with (
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service",
                return_value=True,
            ),
            patch(
                "registry.services.lifecycle_events.settings.registration_enforced_status",
                None,
            ),
        ):
            response = test_client_admin.post(
                "/api/servers/register",
                data={
                    "name": "No Enf",
                    "description": "test",
                    "path": "/no-enf",
                    "proxy_pass_url": "http://localhost:9000",
                    "status": "active",
                },
            )

        assert response.status_code == 201
        persisted = mock_server_service.register_server.call_args[0][0]
        assert persisted["status"] == "active"

    def test_register_service_no_permission(self, test_client_regular, mock_server_service):
        """Test registration fails when user lacks register_service permission."""
        # Arrange - regular user context already lacks register_service permission

        # Act
        response = test_client_regular.post(
            "/api/register",
            data={
                "name": "New Server",
                "description": "Test",
                "path": "/new-server",
                "proxy_pass_url": "http://localhost:9000",
            },
        )

        # Assert
        assert response.status_code == 403
        assert "permission" in response.json()["detail"].lower()

    def test_register_service_path_already_exists(self, test_client_admin, mock_server_service):
        """Test registration fails when path already exists with same version."""
        # Arrange - register_server returns a dict now
        mock_server_service.register_server.return_value = {
            "success": False,
            "message": "Server already exists at path /existing-server with the same version",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Duplicate Server",
                    "description": "Test",
                    "path": "/existing-server",
                    "proxy_pass_url": "http://localhost:9000",
                },
            )

            # Assert - returns 409 Conflict with generic error (no internal details)
            assert response.status_code == 409
            assert "registration failed" in response.json()["error"].lower()

    def test_register_service_normalizes_path(self, test_client_admin, mock_server_service):
        """Test that service path is normalized to start with /."""
        # Arrange - register_server returns a dict now
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "New Server",
                    "description": "Test",
                    "path": "new-server",  # Missing leading slash
                    "proxy_pass_url": "http://localhost:9000",
                },
            )

            # Assert
            assert response.status_code == 201
            # Verify path was normalized
            call_args = mock_server_service.register_server.call_args[0][0]
            assert call_args["path"] == "/new-server"

    def test_register_service_metadata_omitted_defaults_to_empty_dict(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Test that omitting metadata persists an empty dict, not None."""
        # Arrange
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act - register without the metadata field
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "No Metadata Server",
                    "description": "Test",
                    "path": "/no-metadata",
                    "proxy_pass_url": "http://localhost:9000",
                },
            )

            # Assert - metadata is always a dict in the persisted entry
            assert response.status_code == 201
            server_entry = mock_server_service.register_server.call_args[0][0]
            assert server_entry["metadata"] == {}

    def test_register_service_empty_metadata_defaults_to_empty_dict(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Test that an empty metadata JSON object is accepted."""
        # Arrange
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act - register with an explicit empty metadata object
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Empty Metadata Server",
                    "description": "Test",
                    "path": "/empty-metadata",
                    "proxy_pass_url": "http://localhost:9000",
                    "metadata": "{}",
                },
            )

            # Assert
            assert response.status_code == 201
            server_entry = mock_server_service.register_server.call_args[0][0]
            assert server_entry["metadata"] == {}

    def test_register_service_metadata_preserved_when_provided(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Test that populated metadata is preserved."""
        # Arrange
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act - register with populated metadata
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Metadata Server",
                    "description": "Test",
                    "path": "/with-metadata",
                    "proxy_pass_url": "http://localhost:9000",
                    "metadata": '{"team": "platform", "tier": "gold"}',
                },
            )

            # Assert
            assert response.status_code == 201
            server_entry = mock_server_service.register_server.call_args[0][0]
            assert server_entry["metadata"] == {"team": "platform", "tier": "gold"}

    def test_register_service_persists_connect_config_overrides(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Per-server oauth_client_id + append_mcp_path are persisted on register."""
        # Arrange
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act - a root-endpoint server that drops the /mcp suffix and uses a
            # fixed public OAuth client for the IDE login flow.
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "AWS Knowledge",
                    "description": "Test",
                    "path": "/aws-knowledge",
                    "proxy_pass_url": "https://knowledge-mcp.example.com",
                    "oauth_client_id": "mcp-gateway",
                    "append_mcp_path": "false",
                },
            )

            # Assert
            assert response.status_code == 201
            server_entry = mock_server_service.register_server.call_args[0][0]
            assert server_entry["oauth_client_id"] == "mcp-gateway"
            assert server_entry["append_mcp_path"] is False

    def test_register_service_omits_connect_config_when_unset(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Absent overrides are not persisted (None = auto-detect / global default)."""
        # Arrange
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Plain Server",
                    "description": "Test",
                    "path": "/plain",
                    "proxy_pass_url": "http://localhost:9000",
                },
            )

            # Assert
            assert response.status_code == 201
            server_entry = mock_server_service.register_server.call_args[0][0]
            assert "oauth_client_id" not in server_entry
            assert "append_mcp_path" not in server_entry

    def test_register_service_metadata_json_null_defaults_to_empty_dict(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_nginx_reload_scheduler,
        mock_health_service,
    ):
        """Test that metadata sent as the JSON string 'null' coerces to {}."""
        # Arrange
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act - a truthy form value that parses to None must not persist None
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Null Metadata Server",
                    "description": "Test",
                    "path": "/null-metadata",
                    "proxy_pass_url": "http://localhost:9000",
                    "metadata": "null",
                },
            )

            # Assert
            assert response.status_code == 201
            server_entry = mock_server_service.register_server.call_args[0][0]
            assert server_entry["metadata"] == {}


# =============================================================================
# TEST POST /internal/register - Internal Registration
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestInternalRegister:
    """Tests for POST /internal/register endpoint."""

    def test_internal_register_success(
        self,
        test_client_no_auth,
        mock_server_service,
        mock_nginx_service,
        mock_health_service,
    ):
        """Test successful internal registration with valid JWT Bearer token."""
        # Arrange - register_server returns a dict now
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        def fake_encrypt(entry):
            entry["auth_credential_encrypted"] = "internal-registration-ciphertext"
            entry.pop("auth_credential", None)
            return entry

        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
            patch(
                "registry.api.server_routes.encrypt_credential_in_server_dict",
                side_effect=fake_encrypt,
            ),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Internal Server",
                    "description": "Registered internally",
                    "path": "/internal-server",
                    "proxy_pass_url": "http://localhost:9000",
                    "tags": "internal",
                    "num_tools": 3,
                    "auth_scheme": "bearer",
                    "auth_credential": "internal-registration-plaintext",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 201
            data = response.json()
            assert data["message"] == "Service registered successfully"
            persisted = mock_server_service.register_server.call_args.args[0]
            assert persisted["auth_credential_encrypted"] == "internal-registration-ciphertext"
            # An internal service records no registrant name and no account id,
            # so no user's login can match the record.
            assert persisted.get("registered_by") is None
            assert persisted["owner_id"] is None
            assert persisted["owner_provider"] is None
            serialized = str(data)
            assert "auth_credential_encrypted" not in serialized
            assert "internal-registration-ciphertext" not in serialized
            assert "internal-registration-plaintext" not in serialized
            mock_server_service.register_server.assert_called_once()

    def test_internal_register_does_not_log_proxy_url_at_info_or_warning(
        self,
        test_client_no_auth,
        mock_server_service,
        mock_nginx_service,
        mock_health_service,
        caplog,
    ):
        """The internal-register trace lines are DEBUG, and any URL is redacted.

        The developer trace lines (previously WARNING with a TODO marker) must
        not emit the backend proxy_pass_url at INFO/WARNING, and where the URL
        is logged at DEBUG its credential userinfo and query secret must be
        stripped.
        """
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        # userinfo credentials + a query-string secret that must never be logged.
        proxy_url = "http://user:s3cr3t@backend.internal:9000/mcp?token=leakme"

        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            caplog.set_level(logging.DEBUG, logger="registry.api.server_routes")
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Internal Server",
                    "description": "Registered internally",
                    "path": "/internal-server",
                    "proxy_pass_url": proxy_url,
                    "tags": "internal",
                    "num_tools": 3,
                },
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 201

        higher_records = [
            r
            for r in caplog.records
            if r.name == "registry.api.server_routes" and r.levelno >= logging.INFO
        ]
        higher_text = "\n".join(r.getMessage() for r in higher_records)
        # The raw URL, its userinfo, and its query secret must never surface at
        # INFO or WARNING.
        assert proxy_url not in higher_text
        assert "s3cr3t" not in higher_text
        assert "leakme" not in higher_text

        # At DEBUG the URL may appear, but only in redacted form: scheme://host/path,
        # with no credentials or query string.
        debug_records = [
            r
            for r in caplog.records
            if r.name == "registry.api.server_routes" and r.levelno == logging.DEBUG
        ]
        debug_text = "\n".join(r.getMessage() for r in debug_records)
        assert "s3cr3t" not in debug_text
        assert "leakme" not in debug_text
        assert "http://backend.internal:9000/mcp" in debug_text

    def test_internal_register_missing_auth_header(self, test_client_no_auth):
        """Test internal registration fails without Authorization header."""
        # Act
        response = test_client_no_auth.post(
            "/api/internal/register",
            data={
                "name": "Server",
                "description": "Test",
                "path": "/test",
                "proxy_pass_url": "http://localhost:9000",
            },
        )

        # Assert
        assert response.status_code == 401
        assert "authorization" in response.json()["detail"].lower()

    def test_internal_register_invalid_token(self, test_client_no_auth, mock_server_service):
        """Test internal registration fails with a token signed by a different key."""
        # Arrange - generate token with a different key than what the server expects
        with patch.dict("os.environ", {"SECRET_KEY": "wrong-secret-key"}):
            token = generate_internal_token(subject="test-service", purpose="test")

        with patch.dict("os.environ", {"SECRET_KEY": "correct-secret-key"}):
            # Act
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Server",
                    "description": "Test",
                    "path": "/test",
                    "proxy_pass_url": "http://localhost:9000",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 401
            assert "Invalid token" in response.json()["detail"]

    def test_internal_register_secret_key_not_set(self, test_client_no_auth):
        """Test internal registration fails when SECRET_KEY is not set on server."""
        # Arrange - generate a token with some key, but the server won't have SECRET_KEY set
        with patch.dict("os.environ", {"SECRET_KEY": "some-key"}):
            token = generate_internal_token(subject="test-service", purpose="test")

        # Ensure SECRET_KEY is not set in the server's environment
        with patch.dict("os.environ", {}, clear=True):
            # Act
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Server",
                    "description": "Test",
                    "path": "/test",
                    "proxy_pass_url": "http://localhost:9000",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 500
            assert "Internal server configuration error" in response.json()["detail"]

    def test_internal_register_overwrite_existing_service(
        self, test_client_no_auth, mock_server_service, sample_server_info
    ):
        """Test internal registration can overwrite existing service."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.update_server.return_value = True

        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Updated Server",
                    "description": "Updated",
                    "path": "/test-server",
                    "proxy_pass_url": "http://localhost:9001",
                    "overwrite": "true",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 201
            mock_server_service.update_server.assert_called_once()

    def test_internal_register_no_overwrite_existing_service(
        self, test_client_no_auth, mock_server_service, sample_server_info
    ):
        """Test internal registration fails without overwrite flag for existing service."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info

        with patch.dict("os.environ", {"SECRET_KEY": "testpass"}):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Server",
                    "description": "Test",
                    "path": "/test-server",
                    "proxy_pass_url": "http://localhost:9000",
                    "overwrite": "false",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 409
            assert "already exists" in response.json()["reason"].lower()

    def test_internal_register_auto_enables_service(
        self, test_client_no_auth, mock_server_service, mock_nginx_service
    ):
        """Test that internal registration auto-enables the service."""
        # Arrange - register_server returns a dict now
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }
        mock_server_service.toggle_service.return_value = True
        mock_server_service.is_service_enabled.return_value = True

        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Auto-Enabled Server",
                    "description": "Test",
                    "path": "/auto-enabled",
                    "proxy_pass_url": "http://localhost:9000",
                },
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 201
            mock_server_service.toggle_service.assert_called_once_with("/auto-enabled", True)


# =============================================================================
# TEST POST /internal/remove - Internal Removal
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestInternalRemove:
    """Tests for POST /internal/remove endpoint."""

    def test_internal_remove_success(
        self, test_client_no_auth, mock_server_service, sample_server_info
    ):
        """Test successful internal service removal."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.remove_server.return_value = True

        with patch.dict("os.environ", {"SECRET_KEY": "testpass"}):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/remove",
                data={"service_path": "/test-server"},
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 200
            mock_server_service.remove_server.assert_called_once_with("/test-server")

    def test_internal_remove_service_not_found(self, test_client_no_auth, mock_server_service):
        """Test internal removal fails when service not found."""
        # Arrange
        mock_server_service.get_server_info.return_value = None

        with patch.dict("os.environ", {"SECRET_KEY": "testpass"}):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/remove",
                data={"service_path": "/nonexistent"},
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 404
            assert "not found" in response.json()["error"].lower()

    def test_internal_remove_missing_auth(self, test_client_no_auth):
        """Test internal removal requires authentication."""
        # Act
        response = test_client_no_auth.post("/api/internal/remove", data={"service_path": "/test"})

        # Assert
        assert response.status_code == 401
        assert "authorization" in response.json()["detail"].lower()

    def test_internal_remove_normalizes_path(
        self, test_client_no_auth, mock_server_service, sample_server_info
    ):
        """Test that service path is normalized in removal."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.remove_server.return_value = True

        with patch.dict("os.environ", {"SECRET_KEY": "testpass"}):
            token = generate_internal_token(subject="test-service", purpose="test")
            # Act
            response = test_client_no_auth.post(
                "/api/internal/remove",
                data={"service_path": "test-server"},  # Missing leading slash
                headers={"Authorization": f"Bearer {token}"},
            )

            # Assert
            assert response.status_code == 200
            mock_server_service.remove_server.assert_called_once_with("/test-server")


# =============================================================================
# TEST POST /servers/remove - Ownership guard
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestRemoveServiceOwnership:
    """Deleting a server must require ownership (or admin) in addition to the
    delete_service permission, matching the update family. Permission alone is
    not sufficient, and a missing owner fails closed for a non-admin."""

    def _owned_server(self, owner: str) -> dict[str, Any]:
        return {
            "server_name": "test-server",
            "path": "/test-server",
            "proxy_pass_url": "http://localhost:8080",
            "registered_by": owner,
        }

    def test_non_owner_non_admin_denied(self, test_client_regular, mock_server_service):
        # regular user is "testuser"; server owned by someone else.
        mock_server_service.get_server_info.return_value = self._owned_server("someoneelse")

        with patch("registry.api.server_routes.user_has_asset_permission", return_value=True):
            response = test_client_regular.post(
                "/api/servers/remove", data={"path": "/test-server"}
            )

        assert response.status_code == 403
        assert "registered" in response.json()["reason"].lower()
        mock_server_service.remove_server.assert_not_called()

    def test_owner_allowed(self, test_client_regular, mock_server_service):
        mock_server_service.get_server_info.return_value = self._owned_server("testuser")
        mock_server_service.remove_server.return_value = True

        with patch("registry.api.server_routes.user_has_asset_permission", return_value=True):
            response = test_client_regular.post(
                "/api/servers/remove", data={"path": "/test-server"}
            )

        assert response.status_code == 200
        mock_server_service.remove_server.assert_called_once_with("/test-server")

    def test_admin_non_owner_allowed(self, test_client_admin, mock_server_service):
        # admin bypasses both permission and ownership.
        mock_server_service.get_server_info.return_value = self._owned_server("someoneelse")
        mock_server_service.remove_server.return_value = True

        response = test_client_admin.post("/api/servers/remove", data={"path": "/test-server"})

        assert response.status_code == 200
        mock_server_service.remove_server.assert_called_once_with("/test-server")

    def test_missing_registered_by_denied_for_non_admin(
        self, test_client_regular, mock_server_service
    ):
        # Fail closed: no registered_by means ownership cannot be established.
        server = self._owned_server("testuser")
        del server["registered_by"]
        mock_server_service.get_server_info.return_value = server

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_regular.post(
                "/api/servers/remove", data={"path": "/test-server"}
            )

        assert response.status_code == 403
        mock_server_service.remove_server.assert_not_called()


# =============================================================================
# ADDITIONAL HELPER TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestHelperFunctions:
    """Tests for helper functions and edge cases."""

    def test_path_normalization_in_toggle(
        self, test_client_admin, mock_server_service, sample_server_info
    ):
        """Test that paths without leading slash are normalized in toggle endpoint."""
        # Arrange
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.toggle_service.return_value = True

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post(
                "/api/toggle/test-server",  # Path in URL
                data={"enabled": "on"},
            )

            # Assert
            assert response.status_code == 200
            # Verify the path was normalized
            mock_server_service.get_server_info.assert_called_with("/test-server")

    def test_tags_parsing_in_register(self, test_client_admin, mock_server_service):
        """Test that tags are properly parsed from comma-separated string."""
        # Arrange - register_server returns a dict now
        mock_server_service.register_server.return_value = {
            "success": True,
            "message": "Server registered successfully",
            "is_new_version": False,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            # Act
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Tagged Server",
                    "description": "Test",
                    "path": "/tagged",
                    "proxy_pass_url": "http://localhost:9000",
                    "tags": "tag1, tag2, tag3",  # Comma-separated with spaces
                },
            )

            # Assert
            assert response.status_code == 201
            call_args = mock_server_service.register_server.call_args[0][0]
            assert call_args["tags"] == ["tag1", "tag2", "tag3"]


# ==================================================================
# TEST POST /register - Local server support on the unified endpoint
# ==================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestRegisterLocalServer:
    """Tests for local (stdio) server registration on /api/register."""

    def test_register_local_server_admin(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
        mock_security_scanner_service,
    ):
        """Admin can register a local (stdio) server via form-encoded data.

        Also asserts the automated security scanner is NOT invoked for local
        servers — the registry can't probe a stdio launch recipe — so the
        skip-when-deployment==local branch is locked in by behavior.
        """
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Local Weather",
                    "description": "stdio",
                    "path": "/local-weather",
                    "deployment": "local",
                    "local_runtime": json.dumps(
                        {
                            "type": "npx",
                            "package": "@acme/weather-mcp",
                            "version": "1.0.0",
                        }
                    ),
                },
            )
        assert response.status_code == 201
        entry = response.json()["service"]
        assert entry["deployment"] == "local"
        assert entry["local_runtime"]["type"] == "npx"
        assert entry["registered_by"] == "admin"
        # Tagged for manual security review (no automated scan ran).
        assert "security-pending-local" in entry["tags"]
        # The scanner must NOT have been called.
        mock_security_scanner_service.scan_server.assert_not_called()

    def test_register_local_server_non_admin_rejected(
        self,
        test_client_regular,
    ):
        """Non-admin users cannot register local servers."""
        response = test_client_regular.post(
            "/api/register",
            data={
                "name": "Local",
                "description": "x",
                "path": "/local",
                "deployment": "local",
                "local_runtime": json.dumps({"type": "npx", "package": "@acme/mcp"}),
            },
        )
        assert response.status_code == 403
        assert "admin" in response.json()["detail"].lower()

    def test_register_local_with_leaked_secret_rejected(
        self,
        test_client_admin,
    ):
        """An obvious literal secret in env values is rejected."""
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Bad",
                    "description": "x",
                    "path": "/bad",
                    "deployment": "local",
                    "local_runtime": json.dumps(
                        {
                            "type": "npx",
                            "package": "@acme/mcp",
                            "env": {"OPENAI_KEY": "sk-proj-realsecretvalue123"},
                        }
                    ),
                },
            )
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "OPENAI_KEY" in detail.get("env_keys", [])

    def test_register_local_with_unpinned_npx_gets_warning_tag(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Unpinned npx package gets the 'unpinned-version' soft warning tag."""
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Unpinned",
                    "description": "x",
                    "path": "/unpinned",
                    "deployment": "local",
                    "local_runtime": json.dumps({"type": "npx", "package": "@acme/mcp"}),
                },
            )
        assert response.status_code == 201
        assert "unpinned-version" in response.json()["service"]["tags"]

    def test_register_local_rejects_proxy_pass_url(
        self,
        test_client_admin,
    ):
        """Local deployment must not include proxy_pass_url."""
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Confused",
                    "description": "x",
                    "path": "/confused",
                    "deployment": "local",
                    "proxy_pass_url": "http://nope",
                    "local_runtime": json.dumps({"type": "npx", "package": "@acme/mcp"}),
                },
            )
        assert response.status_code == 400
        assert "must not set proxy_pass_url" in response.json()["detail"]

    def test_register_remote_unaffected(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Remote registration without explicit deployment still works (default)."""
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Remote Server",
                    "description": "test",
                    "path": "/remote-srv",
                    "proxy_pass_url": "http://upstream:9000",
                },
            )
        assert response.status_code == 201
        entry = response.json()["service"]
        assert entry["deployment"] == "remote"
        assert entry["registered_by"] == "admin"


# =============================================================================
# TEST POST /edit/{path} - Local server edit support
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestEditLocalServer:
    """Edit endpoint must accept deployment + local_runtime fields and gate
    local edits to admins (mirrors the registration flow)."""

    LOCAL_SERVER_INFO = {
        "server_name": "Existing Local",
        "description": "stdio",
        "path": "/local-srv",
        "deployment": "local",
        "local_runtime": {"type": "npx", "package": "@acme/mcp", "version": "1.0.0"},
        "tags": ["security-pending-local"],
        "auth_scheme": "none",
        "registered_by": "admin",
    }

    REMOTE_SERVER_INFO = {
        "server_name": "Existing Remote",
        "description": "http",
        "path": "/remote-srv",
        "deployment": "remote",
        "proxy_pass_url": "http://upstream:9000",
        "tags": [],
        "auth_scheme": "none",
        "registered_by": "admin",
    }

    def test_edit_local_server_admin(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Admin can edit a local server's launch recipe."""
        mock_server_service.get_server_info.return_value = self.LOCAL_SERVER_INFO
        mock_server_service.is_service_enabled.return_value = True

        response = test_client_admin.post(
            "/api/edit/local-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Existing Local",
                "description": "updated",
                "deployment": "local",
                "tags": "team:weather",
                "local_runtime": json.dumps(
                    {
                        "type": "npx",
                        "package": "@acme/mcp",
                        "version": "1.1.0",
                    }
                ),
            },
        )
        assert response.status_code == 200
        # Verify update_server was called with merged entry
        call_args = mock_server_service.update_server.call_args
        assert call_args is not None
        updated_entry = call_args[0][1]
        assert updated_entry["deployment"] == "local"
        assert updated_entry["local_runtime"]["version"] == "1.1.0"
        # Audit trail is preserved across edits
        assert updated_entry["registered_by"] == "admin"
        # Recipe content changed (1.0.0 → 1.1.0) so security-pending-local is
        # re-added — the prior review was for the OLD recipe.
        assert "security-pending-local" in updated_entry["tags"]

    def test_edit_local_server_non_admin_rejected(
        self,
        test_client_regular,
        mock_server_service,
    ):
        """Non-admin cannot edit local servers (executable recipe)."""
        mock_server_service.get_server_info.return_value = self.LOCAL_SERVER_INFO

        response = test_client_regular.post(
            "/api/edit/local-srv",
            data={
                "name": "Existing Local",
                "deployment": "local",
                "local_runtime": json.dumps({"type": "npx", "package": "@acme/mcp"}),
            },
        )
        assert response.status_code == 403
        assert "admin" in response.json()["detail"].lower()

    def test_edit_local_rejects_proxy_pass_url(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """Local edit must not include proxy_pass_url."""
        mock_server_service.get_server_info.return_value = self.LOCAL_SERVER_INFO

        response = test_client_admin.post(
            "/api/edit/local-srv",
            data={
                "name": "Existing Local",
                "deployment": "local",
                "proxy_pass_url": "http://nope",
                "local_runtime": json.dumps({"type": "npx", "package": "@acme/mcp"}),
            },
        )
        assert response.status_code == 400
        assert "must not set proxy_pass_url" in response.json()["detail"]

    def test_edit_local_with_leaked_secret_rejected(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """Edit-time secret-leak guard works the same as registration."""
        mock_server_service.get_server_info.return_value = self.LOCAL_SERVER_INFO

        response = test_client_admin.post(
            "/api/edit/local-srv",
            data={
                "name": "Existing Local",
                "deployment": "local",
                "local_runtime": json.dumps(
                    {
                        "type": "npx",
                        "package": "@acme/mcp",
                        "env": {"OPENAI_KEY": "sk-proj-realsecretvalue123"},
                    }
                ),
            },
        )
        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "OPENAI_KEY" in detail.get("env_keys", [])

    def test_edit_remote_unaffected_by_new_fields(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Remote edit still works when deployment field is omitted (preserves existing)."""
        mock_server_service.get_server_info.return_value = self.REMOTE_SERVER_INFO
        mock_server_service.is_service_enabled.return_value = True

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/edit/remote-srv",
                headers={"accept": "application/json"},
                data={
                    "name": "Existing Remote",
                    "description": "updated",
                    "proxy_pass_url": "http://upstream:9001",
                    "tags": "",
                },
            )
        assert response.status_code == 200
        call_args = mock_server_service.update_server.call_args
        updated_entry = call_args[0][1]
        assert updated_entry["deployment"] == "remote"
        assert updated_entry["proxy_pass_url"] == "http://upstream:9001"

    def test_edit_remote_persists_connect_config_overrides(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Per-server oauth_client_id + append_mcp_path are persisted on edit."""
        mock_server_service.get_server_info.return_value = self.REMOTE_SERVER_INFO
        mock_server_service.is_service_enabled.return_value = True

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/edit/remote-srv",
                headers={"accept": "application/json"},
                data={
                    "name": "Existing Remote",
                    "description": "updated",
                    "proxy_pass_url": "https://knowledge-mcp.example.com",
                    "tags": "",
                    "oauth_client_id": "mcp-gateway",
                    "append_mcp_path": "false",
                },
            )
        assert response.status_code == 200
        updated_entry = mock_server_service.update_server.call_args[0][1]
        assert updated_entry["oauth_client_id"] == "mcp-gateway"
        assert updated_entry["append_mcp_path"] is False

    def test_edit_remote_without_proxy_pass_url_keeps_stored_url(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """A missing proxy_pass_url keeps the stored one.

        A non-admin in with-gateway mode never sees the backend URL, so the edit
        modal posts it blank; that must mean "unchanged", not an error.
        """
        mock_server_service.get_server_info.return_value = self.REMOTE_SERVER_INFO
        mock_server_service.update_server.return_value = True

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/edit/remote-srv",
                headers={"accept": "application/json"},
                data={
                    "name": "Existing Remote",
                    "description": "edited without the URL",
                },
            )
        assert response.status_code == 200, response.text
        written = mock_server_service.update_server.call_args.args[1]
        assert written["proxy_pass_url"] == "http://upstream:9000"

    def test_edit_remote_requires_proxy_pass_url_when_none_stored(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """With no stored URL to keep, a remote edit without one is still rejected."""
        mock_server_service.get_server_info.return_value = {
            **self.REMOTE_SERVER_INFO,
            "proxy_pass_url": None,
        }

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/edit/remote-srv",
                data={
                    "name": "Existing Remote",
                    "description": "broken",
                },
            )
        assert response.status_code == 400
        assert "proxy_pass_url is required" in response.json()["detail"]


# =============================================================================
# TEST POST /register and /edit input validation
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestDeploymentValidation:
    """Hardening: explicit deployment value validation + edit-time type lock."""

    def test_register_rejects_invalid_deployment_value(self, test_client_admin):
        """Garbage deployment value must be rejected before persist (else
        ServerInfo's Literal validator only catches it on read)."""
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Bad",
                    "description": "x",
                    "path": "/bad",
                    "deployment": "banana",
                    "proxy_pass_url": "http://upstream:9000",
                },
            )
        assert response.status_code == 400
        assert "deployment must be" in response.json()["detail"]

    def test_edit_rejects_remote_to_local_change(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """Switching deployment type via edit is blocked: it would strip the
        nginx route, change auth semantics, and break the audit trail."""
        mock_server_service.get_server_info.return_value = {
            "server_name": "Remote",
            "path": "/remote-srv",
            "deployment": "remote",
            "proxy_pass_url": "http://upstream:9000",
            "tags": [],
        }

        response = test_client_admin.post(
            "/api/edit/remote-srv",
            data={
                "name": "Remote",
                "deployment": "local",
                "local_runtime": json.dumps({"type": "npx", "package": "@acme/mcp"}),
            },
        )
        assert response.status_code == 400
        assert "Cannot change deployment" in response.json()["detail"]

    def test_edit_rejects_local_to_remote_change(
        self,
        test_client_admin,
        mock_server_service,
    ):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Local",
            "path": "/local-srv",
            "deployment": "local",
            "local_runtime": {"type": "npx", "package": "@acme/mcp"},
            "tags": ["security-pending-local"],
        }

        response = test_client_admin.post(
            "/api/edit/local-srv",
            data={
                "name": "Local",
                "deployment": "remote",
                "proxy_pass_url": "http://upstream:9000",
            },
        )
        assert response.status_code == 400
        assert "Cannot change deployment" in response.json()["detail"]

    def test_edit_rejects_invalid_deployment_value(
        self,
        test_client_admin,
        mock_server_service,
    ):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Remote",
            "path": "/remote-srv",
            "deployment": "remote",
            "proxy_pass_url": "http://upstream:9000",
            "tags": [],
        }
        response = test_client_admin.post(
            "/api/edit/remote-srv",
            data={"name": "Remote", "deployment": "banana"},
        )
        assert response.status_code == 400
        assert "deployment must be" in response.json()["detail"]


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestEditLocalSecurityReviewReset:
    """When the launch recipe materially changes on edit, the prior security
    review is invalidated — the admin approved the OLD recipe. Cosmetic edits
    (description, tags, status) preserve the existing review state."""

    REVIEWED_LOCAL = {
        "server_name": "Reviewed",
        "path": "/local-srv",
        "deployment": "local",
        "local_runtime": {
            "type": "npx",
            "package": "@acme/mcp",
            "version": "1.0.0",
            "args": [],
            "env": {},
            "required_env": [],
        },
        # Tag previously cleared by an admin via /clear-security-pending-local.
        "tags": ["team:weather"],
        "auth_scheme": "none",
        "registered_by": "admin",
    }

    def test_cosmetic_edit_preserves_cleared_review(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Identical recipe → tag stays cleared (review preserved)."""
        mock_server_service.get_server_info.return_value = self.REVIEWED_LOCAL
        mock_server_service.is_service_enabled.return_value = True

        response = test_client_admin.post(
            "/api/edit/local-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Reviewed",
                "description": "updated copy",  # cosmetic change
                "deployment": "local",
                "tags": "team:weather",
                "local_runtime": json.dumps(
                    {
                        "type": "npx",
                        "package": "@acme/mcp",
                        "version": "1.0.0",
                        "args": [],
                        "env": {},
                        "required_env": [],
                    }
                ),
            },
        )
        assert response.status_code == 200
        updated = mock_server_service.update_server.call_args[0][1]
        assert "security-pending-local" not in updated["tags"]

    def test_recipe_change_resets_review(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """Different recipe (version bump) → tag re-added even though it had
        been cleared. Admin must re-review the new recipe."""
        mock_server_service.get_server_info.return_value = self.REVIEWED_LOCAL
        mock_server_service.is_service_enabled.return_value = True

        response = test_client_admin.post(
            "/api/edit/local-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Reviewed",
                "deployment": "local",
                "tags": "team:weather",
                "local_runtime": json.dumps(
                    {
                        "type": "npx",
                        "package": "@acme/mcp",
                        "version": "2.0.0",  # ← recipe change
                        "args": [],
                        "env": {},
                        "required_env": [],
                    }
                ),
            },
        )
        assert response.status_code == 200
        updated = mock_server_service.update_server.call_args[0][1]
        assert "security-pending-local" in updated["tags"]

    def test_args_change_resets_review(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        """args list change (e.g. swapping a flag) is also a material change."""
        mock_server_service.get_server_info.return_value = self.REVIEWED_LOCAL
        mock_server_service.is_service_enabled.return_value = True

        response = test_client_admin.post(
            "/api/edit/local-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Reviewed",
                "deployment": "local",
                "tags": "team:weather",
                "local_runtime": json.dumps(
                    {
                        "type": "npx",
                        "package": "@acme/mcp",
                        "version": "1.0.0",
                        "args": ["--unsafe-flag"],  # ← args change
                        "env": {},
                        "required_env": [],
                    }
                ),
            },
        )
        assert response.status_code == 200
        updated = mock_server_service.update_server.call_args[0][1]
        assert "security-pending-local" in updated["tags"]


# =============================================================================
# TEST POST /refresh/{path} - Local server refresh path
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestRefreshLocalServer:
    """clicking Refresh Health on a local server card must NOT
    return a 500 'no proxy URL' error. The endpoint should short-circuit
    identically to the toggle path."""

    def test_refresh_local_server_returns_local_status(
        self,
        test_client_admin,
        mock_server_service,
        mock_nginx_service,
    ):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Local",
            "path": "/local-srv",
            "deployment": "local",
            "local_runtime": {"type": "npx", "package": "@acme/mcp"},
            "num_tools": 3,
        }
        mock_server_service.is_service_enabled.return_value = True

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post("/api/refresh/local-srv")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "local"
        assert body["last_checked_iso"] is None
        assert body["num_tools"] == 3


# =============================================================================
# TEST POST /clear-security-pending-local/{path}
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestClearSecurityPendingLocal:
    """Admin action that removes the security-pending-local tag — gives admins
    a discoverable way to mark a local server as reviewed without editing the
    tags string by hand."""

    LOCAL_PENDING = {
        "server_name": "Local",
        "path": "/local-srv",
        "deployment": "local",
        "local_runtime": {"type": "npx", "package": "@acme/mcp"},
        "tags": ["security-pending-local", "team:weather"],
    }

    def test_clears_tag_for_admin(
        self,
        test_client_admin,
        mock_server_service,
    ):
        mock_server_service.get_server_info.return_value = self.LOCAL_PENDING
        mock_server_service.is_service_enabled.return_value = True

        response = test_client_admin.post("/api/clear-security-pending-local/local-srv")
        assert response.status_code == 200
        body = response.json()
        assert "security-pending-local" not in body["tags"]
        assert "team:weather" in body["tags"]

        # update_server called with tag removed
        call_args = mock_server_service.update_server.call_args
        updated = call_args[0][1]
        assert "security-pending-local" not in updated["tags"]

    def test_non_admin_rejected(self, test_client_regular, mock_server_service):
        mock_server_service.get_server_info.return_value = self.LOCAL_PENDING
        response = test_client_regular.post("/api/clear-security-pending-local/local-srv")
        assert response.status_code == 403

    def test_404_for_unknown_server(self, test_client_admin, mock_server_service):
        mock_server_service.get_server_info.return_value = None
        response = test_client_admin.post("/api/clear-security-pending-local/nope")
        assert response.status_code == 404

    def test_400_for_remote_server(self, test_client_admin, mock_server_service):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Remote",
            "path": "/remote",
            "deployment": "remote",
            "proxy_pass_url": "http://upstream",
            "tags": [],
        }
        response = test_client_admin.post("/api/clear-security-pending-local/remote")
        assert response.status_code == 400

    def test_idempotent_when_tag_absent(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """Calling on a local server that's already been cleared is a no-op."""
        mock_server_service.get_server_info.return_value = {
            **self.LOCAL_PENDING,
            "tags": ["team:weather"],  # already cleared
        }
        response = test_client_admin.post("/api/clear-security-pending-local/local-srv")
        assert response.status_code == 200
        # update_server NOT called — we short-circuit.
        mock_server_service.update_server.assert_not_called()


# =============================================================================
# TESTS — POST /api/servers/register visibility round-trip (Issue #1181)
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServerRegisterVisibility:
    """Regression coverage for #1181.

    The newer POST /api/servers/register handler previously dropped
    visibility="public" entirely (never persisted), skipped validation,
    and the matching GET responses surfaced absent visibility as null.
    These tests pin the corrected behaviour.
    """

    _BASE_FORM = {
        "name": "Vis Server",
        "description": "Visibility round-trip test",
        "path": "/vis-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    def test_register_persists_visibility_public(self, test_client_admin, mock_server_service):
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "visibility": "public"},
        )
        assert response.status_code == 201
        # The handler builds a server_entry dict and passes it to register_server.
        # That dict must carry visibility="public" — never omitted.
        call_args = mock_server_service.register_server.call_args
        server_entry = call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")
        assert server_entry["visibility"] == "public"

    def test_register_persists_connect_config_overrides(
        self, test_client_admin, mock_server_service
    ):
        """oauth_client_id + append_mcp_path round-trip through the API register handler."""
        response = test_client_admin.post(
            "/api/servers/register",
            data={
                **self._BASE_FORM,
                "oauth_client_id": "mcp-gateway",
                "append_mcp_path": "false",
            },
        )
        assert response.status_code == 201
        call_args = mock_server_service.register_server.call_args
        server_entry = call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")
        assert server_entry["oauth_client_id"] == "mcp-gateway"
        assert server_entry["append_mcp_path"] is False

    def test_register_rejects_invalid_visibility(self, test_client_admin, mock_server_service):
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "visibility": "garbage"},
        )
        assert response.status_code == 400
        assert "visibility" in response.json()["detail"].lower()
        mock_server_service.register_server.assert_not_called()

    def test_register_rejects_group_restricted_without_groups(
        self, test_client_admin, mock_server_service
    ):
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "visibility": "group-restricted"},
        )
        assert response.status_code == 400
        assert "allowed_group" in response.json()["detail"].lower()
        mock_server_service.register_server.assert_not_called()

    def test_register_persists_group_restricted_with_groups(
        self, test_client_admin, mock_server_service
    ):
        response = test_client_admin.post(
            "/api/servers/register",
            data={
                **self._BASE_FORM,
                "visibility": "group-restricted",
                "allowed_groups": "engineering,platform-team",
            },
        )
        assert response.status_code == 201
        call_args = mock_server_service.register_server.call_args
        server_entry = call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")
        assert server_entry["visibility"] == "group-restricted"
        assert server_entry["allowed_groups"] == ["engineering", "platform-team"]


# =============================================================================
# TESTS — GET endpoints normalize absent visibility to "public" (Issue #1181)
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServerGetVisibilityNormalization:
    """Servers stored before #1181's write-side fix have no visibility key.

    GET responses must default the field to "public" so clients never see
    a misleading null. The list endpoint historically did not include the
    field at all; #1181 adds it.
    """

    _LEGACY_DOC = {
        "server_name": "Legacy Server",
        "description": "Pre-#1181 row with no visibility key",
        "path": "/legacy",
        "proxy_pass_url": "http://localhost:9000",
        "is_enabled": True,
        # Note: no 'visibility' key — this is the legacy shape under test.
    }

    def test_get_server_defaults_absent_visibility_to_public(
        self, test_client_admin, mock_server_service
    ):
        mock_server_service.get_server_info.return_value = {**self._LEGACY_DOC}

        response = test_client_admin.get("/api/servers/legacy")
        assert response.status_code == 200
        assert response.json()["visibility"] == "public"

    def test_list_servers_defaults_absent_visibility_to_public(
        self, test_client_admin, mock_server_service
    ):
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=({"/legacy": {**self._LEGACY_DOC}}, 1)
        )

        response = test_client_admin.get("/api/servers")
        assert response.status_code == 200
        servers = response.json()["servers"]
        assert len(servers) == 1
        assert servers[0]["visibility"] == "public"


# =============================================================================
# TESTS — Metadata round-trip on POST /api/servers/register (Issue #1165 follow-up)
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServersRegisterAPIMetadata:
    """Mirrors the metadata matrix that PR #1175 added for POST /api/register
    onto the newer POST /api/servers/register. The fix in #1175 lands in
    three handlers but only the legacy one was covered; this class closes
    that gap and also pins the non-dict guard added as a #1165 follow-up.
    """

    _BASE_FORM = {
        "name": "Meta Server",
        "description": "Metadata round-trip test",
        "path": "/meta-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    @staticmethod
    def _stored(mock_server_service):
        call_args = mock_server_service.register_server.call_args
        return call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")

    def test_register_metadata_omitted_defaults_to_empty_dict(
        self, test_client_admin, mock_server_service
    ):
        response = test_client_admin.post("/api/servers/register", data=self._BASE_FORM)
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}

    def test_register_metadata_empty_json_object_defaults_to_empty_dict(
        self, test_client_admin, mock_server_service
    ):
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "metadata": "{}"},
        )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}

    def test_register_metadata_preserved_when_provided(
        self, test_client_admin, mock_server_service
    ):
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "metadata": '{"team": "platform", "tier": "gold"}'},
        )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {
            "team": "platform",
            "tier": "gold",
        }

    def test_register_metadata_json_null_defaults_to_empty_dict(
        self, test_client_admin, mock_server_service
    ):
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "metadata": "null"},
        )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}

    def test_register_metadata_array_coerced_to_empty_dict(
        self, test_client_admin, mock_server_service, caplog
    ):
        with caplog.at_level("WARNING", logger="registry.api.server_routes"):
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "metadata": "[]"},
            )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}
        assert any("coerced to {}" in rec.message for rec in caplog.records)

    def test_register_metadata_scalar_coerced_to_empty_dict(
        self, test_client_admin, mock_server_service, caplog
    ):
        with caplog.at_level("WARNING", logger="registry.api.server_routes"):
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "metadata": "42"},
            )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}
        assert any("coerced to {}" in rec.message for rec in caplog.records)


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServersRegisterAPIGateMetadata:
    """Admission control must see the metadata that registration will persist."""

    _BASE_FORM = {
        "name": "Gate Metadata Server",
        "description": "Registration gate metadata test",
        "path": "/gate-metadata-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            (None, {}),
            ("", {}),
            ("{}", {}),
            ("null", {}),
            ("[]", {}),
            ("42", {}),
            (
                '{"team":"platform","deployment":{"environment":"staging"}}',
                {"team": "platform", "deployment": {"environment": "staging"}},
            ),
        ],
        ids=["omitted", "empty", "object", "null", "array", "scalar", "nested"],
    )
    def test_gate_receives_normalized_metadata_before_registration(
        self,
        test_client_admin,
        mock_server_service,
        metadata: str | None,
        expected: dict[str, Any],
    ):
        observed_payloads = []

        async def _check_gate(**kwargs):
            # The route mutates this dict later; snapshot it at the gate call.
            observed_payloads.append(deepcopy(kwargs["registration_payload"]))
            return RegistrationGateResult(allowed=True)

        form = dict(self._BASE_FORM)
        if metadata is not None:
            form["metadata"] = metadata
        with patch(
            "registry.api.server_routes.check_registration_gate",
            side_effect=_check_gate,
        ) as gate:
            response = test_client_admin.post("/api/servers/register", data=form)

        assert response.status_code == 201
        gate.assert_awaited_once()
        assert observed_payloads[0]["metadata"] == expected
        assert mock_server_service.register_server.call_args.args[0]["metadata"] == expected

    def test_invalid_metadata_is_rejected_before_gate_or_persistence(
        self,
        test_client_admin,
        mock_server_service,
    ):
        with patch(
            "registry.api.server_routes.check_registration_gate",
            return_value=RegistrationGateResult(allowed=True),
        ) as gate:
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "metadata": '{"team":'},
            )

        assert response.status_code == 400
        assert response.json()["error"] == "Invalid metadata"
        gate.assert_not_awaited()
        mock_server_service.register_server.assert_not_awaited()
        mock_server_service.update_server.assert_not_awaited()

    @pytest.mark.parametrize("overwrite", [False, True], ids=["create", "overwrite"])
    def test_metadata_gate_denial_prevents_persistence(
        self,
        test_client_admin,
        mock_server_service,
        overwrite: bool,
    ):
        if overwrite:
            mock_server_service.get_server_info.return_value = {
                "path": self._BASE_FORM["path"],
                "registered_by": "admin",
            }
        observed_payloads = []

        async def _deny_gate(**kwargs):
            observed_payloads.append(deepcopy(kwargs["registration_payload"]))
            return RegistrationGateResult(allowed=False, error_message="Team is not approved")

        with patch(
            "registry.api.server_routes.check_registration_gate",
            side_effect=_deny_gate,
        ) as gate:
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "metadata": '{"team":"unapproved"}'},
            )

        assert response.status_code == 403
        gate.assert_awaited_once()
        assert observed_payloads[0]["metadata"] == {"team": "unapproved"}
        mock_server_service.register_server.assert_not_awaited()
        mock_server_service.update_server.assert_not_awaited()


# =============================================================================
# TESTS — Metadata round-trip on POST /api/internal/register (#1165 follow-up)
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestInternalRegisterMetadata:
    """Same metadata matrix for the internal register endpoint."""

    _BASE_FORM = {
        "name": "Internal Meta Server",
        "description": "Internal metadata test",
        "path": "/internal-meta-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    @staticmethod
    def _stored(mock_server_service):
        call_args = mock_server_service.register_server.call_args
        return call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")

    def _post(self, client, payload):
        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            return client.post(
                "/api/internal/register",
                data=payload,
                headers={"Authorization": f"Bearer {token}"},
            )

    def test_internal_register_metadata_omitted_defaults_to_empty_dict(
        self, test_client_no_auth, mock_server_service
    ):
        response = self._post(test_client_no_auth, self._BASE_FORM)
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}

    def test_internal_register_metadata_preserved_when_provided(
        self, test_client_no_auth, mock_server_service
    ):
        response = self._post(
            test_client_no_auth,
            {**self._BASE_FORM, "metadata": '{"owner": "ops"}'},
        )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {"owner": "ops"}

    def test_internal_register_metadata_json_null_defaults_to_empty_dict(
        self, test_client_no_auth, mock_server_service
    ):
        response = self._post(test_client_no_auth, {**self._BASE_FORM, "metadata": "null"})
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}

    def test_internal_register_metadata_array_coerced_to_empty_dict(
        self, test_client_no_auth, mock_server_service, caplog
    ):
        with caplog.at_level("WARNING", logger="registry.api.server_routes"):
            response = self._post(test_client_no_auth, {**self._BASE_FORM, "metadata": "[]"})
        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == {}
        assert any("coerced to {}" in rec.message for rec in caplog.records)


class TestServersRegisterAPISuppliedId:
    """POST /api/servers/register honoring a caller-supplied asset id (#1276).

    This JSON route has no Pydantic model guarding it, so resolve_asset_id is
    the only id validation — a supplied id flows through verbatim and a blank
    one is mapped to 422 by the route's explicit InvalidAssetIdError handler.
    """

    _BASE_FORM = {
        "name": "Id Server",
        "description": "Supplied-id round-trip test",
        "path": "/id-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    @staticmethod
    def _stored(mock_server_service):
        call_args = mock_server_service.register_server.call_args
        return call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")

    def test_register_honors_supplied_id(self, test_client_admin, mock_server_service):
        supplied_id = "arn:aws:bedrock:us-east-1:123456789012:server/my-server"
        with patch("registry.api.server_routes.settings.allow_caller_supplied_asset_id", True):
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "id": supplied_id},
            )
        assert response.status_code == 201
        assert self._stored(mock_server_service)["id"] == supplied_id

    def test_register_omitted_id_autogenerates_uuid(self, test_client_admin, mock_server_service):
        # Omitting the id is always allowed even with the flag off (default).
        response = test_client_admin.post("/api/servers/register", data=self._BASE_FORM)
        assert response.status_code == 201
        # No id supplied -> a uuid4 string is generated (preserves old behavior)
        from uuid import UUID

        generated = self._stored(mock_server_service)["id"]
        assert UUID(generated).version == 4

    def test_register_rejects_blank_id(self, test_client_admin, mock_server_service):
        with patch("registry.api.server_routes.settings.allow_caller_supplied_asset_id", True):
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "id": "   "},
            )
        assert response.status_code == 422
        mock_server_service.register_server.assert_not_called()

    def test_register_rejects_supplied_id_when_flag_disabled(
        self, test_client_admin, mock_server_service
    ):
        # Fail-closed (#1276): a supplied id is a 422 while the flag is off,
        # and the service is never called.
        supplied_id = "arn:aws:bedrock:us-east-1:123456789012:server/my-server"
        with patch("registry.api.server_routes.settings.allow_caller_supplied_asset_id", False):
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._BASE_FORM, "id": supplied_id},
            )
        assert response.status_code == 422
        mock_server_service.register_server.assert_not_called()


# =============================================================================
# TESTS — Read-side metadata normalization on GET /api/servers/{path} (#1165 follow-up)
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServerGetMetadataNormalization:
    """Single-GET on a legacy doc with no metadata key historically omitted
    the field entirely, while the list endpoint emitted metadata: {}. The
    read-side default closes that contract gap. Mirrors the visibility
    normalization pattern from #1181/#1186.
    """

    _LEGACY_DOC = {
        "server_name": "Legacy Server",
        "description": "Pre-#1165 row with no metadata key",
        "path": "/legacy-meta",
        "proxy_pass_url": "http://localhost:9000",
        "is_enabled": True,
        # No 'metadata' key — this is the legacy shape under test.
    }

    def test_get_server_defaults_absent_metadata_to_empty_dict(
        self, test_client_admin, mock_server_service
    ):
        mock_server_service.get_server_info.return_value = {**self._LEGACY_DOC}

        response = test_client_admin.get("/api/servers/legacy-meta")
        assert response.status_code == 200
        body = response.json()
        assert "metadata" in body
        assert body["metadata"] == {}

    def test_get_server_coerces_non_dict_metadata_to_empty_dict(
        self, test_client_admin, mock_server_service
    ):
        """A stored row with metadata=[] or metadata=42 must not leak the bad
        shape into the response — the read path coerces to {} to match the
        ServerInfo type invariant."""
        mock_server_service.get_server_info.return_value = {
            **self._LEGACY_DOC,
            "metadata": [],
        }

        response = test_client_admin.get("/api/servers/legacy-meta")
        assert response.status_code == 200
        assert response.json()["metadata"] == {}


# =============================================================================
# TEST GET /servers/groups/{group_name} — datetime serialization (#573)
# =============================================================================


class TestGetGroupApi:
    """Tests for GET /api/servers/groups/{group_name}.

    Verifies that the endpoint correctly serializes datetime objects
    returned by the DocumentDB scope repository instead of raising a
    500 Internal Server Error (#573).
    """

    @pytest.fixture
    def test_client_admin(self, mock_auth_admin):
        """Test client authenticated as admin."""
        from registry.main import app

        return TestClient(app, cookies={"mcp_gateway_session": "test-session"})

    def test_get_group_with_datetime_fields(self, test_client_admin):
        """Datetime objects in group_data must be serialized to strings (#573)."""
        from datetime import datetime

        group_data = {
            "scope_name": "test-group",
            "scope_type": "server_scope",
            "description": "A test group",
            "server_access": [{"server": "test-server", "permissions": ["read"]}],
            "group_mappings": ["test-group"],
            "ui_permissions": {"list_service": ["test-server"]},
            "created_at": datetime(2026, 1, 15, 10, 30, 0),
            "updated_at": datetime(2026, 6, 1, 14, 0, 0),
        }

        with patch(
            "registry.services.scope_service.get_group",
            new_callable=AsyncMock,
            return_value=group_data,
        ):
            response = test_client_admin.get("/api/servers/groups/test-group")

        assert response.status_code == 200
        data = response.json()
        assert data["scope_name"] == "test-group"
        # datetime objects must be converted to strings, not cause a 500
        assert isinstance(data["created_at"], str)
        assert isinstance(data["updated_at"], str)
        assert "2026" in data["created_at"]

    def test_get_group_not_found(self, test_client_admin):
        """Non-existent group returns 404."""
        with patch(
            "registry.services.scope_service.get_group",
            new_callable=AsyncMock,
            return_value=None,
        ):
            response = test_client_admin.get("/api/servers/groups/nonexistent")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

    def test_get_group_without_datetime_fields(self, test_client_admin):
        """File-backend groups (string timestamps) still serialize correctly."""
        group_data = {
            "scope_name": "file-group",
            "scope_type": "server_scope",
            "description": "",
            "server_access": [],
            "group_mappings": ["file-group"],
            "ui_permissions": {},
            "created_at": "",
            "updated_at": "",
        }

        with patch(
            "registry.services.scope_service.get_group",
            new_callable=AsyncMock,
            return_value=group_data,
        ):
            response = test_client_admin.get("/api/servers/groups/file-group")

        assert response.status_code == 200
        assert response.json()["scope_name"] == "file-group"


# =============================================================================
# TESTS — Authorization on /api/servers/* (privilege-escalation fix)
#
# Verifies the guards added in fix/servers-api-authz:
#   - All five /api/servers/groups/* routes require admin.
#   - POST /api/servers/toggle requires toggle_service permission + access.
#   - POST /api/servers/register (remote) requires register_service permission.
#   - PATCH /servers/{path}/auth-credential + version routes require
#     modify_service permission.
# See .scratchpad/cve/design-privesc-fix-servers-api.md.
# =============================================================================


class TestServersGroupsAdminGate:
    """All /api/servers/groups/* routes must reject non-admin callers."""

    def test_import_group_rejects_non_admin(
        self,
        test_client_regular,
    ):
        """Non-admin import is blocked BEFORE import_group is called."""
        with patch(
            "registry.services.scope_service.import_group", new_callable=AsyncMock
        ) as mock_import:
            response = test_client_regular.post(
                "/api/servers/groups/import",
                json={
                    "scope_name": "attacker-group",
                    "ui_permissions": {"register_service": ["all"]},
                },
            )

        assert response.status_code == 403
        mock_import.assert_not_called()

    def test_create_group_rejects_non_admin(
        self,
        test_client_regular,
    ):
        """Non-admin group create is blocked before the service is called."""
        with patch(
            "registry.services.scope_service.create_group", new_callable=AsyncMock
        ) as mock_create:
            response = test_client_regular.post(
                "/api/servers/groups/create",
                data={"group_name": "attacker-group"},
            )

        assert response.status_code == 403
        mock_create.assert_not_called()

    def test_add_to_groups_rejects_non_admin(
        self,
        test_client_regular,
    ):
        """Non-admin add-to-groups is blocked."""
        response = test_client_regular.post(
            "/api/servers/groups/add",
            data={"server_name": "test-server", "group_names": "mcp-registry-admin"},
        )
        assert response.status_code == 403

    def test_remove_from_groups_rejects_non_admin(
        self,
        test_client_regular,
    ):
        """Non-admin remove-from-groups is blocked."""
        response = test_client_regular.post(
            "/api/servers/groups/remove",
            data={"server_name": "test-server", "group_names": "some-group"},
        )
        assert response.status_code == 403

    def test_delete_group_rejects_non_admin(
        self,
        test_client_regular,
    ):
        """Non-admin group delete is blocked."""
        response = test_client_regular.post(
            "/api/servers/groups/delete",
            data={"group_name": "some-group"},
        )
        assert response.status_code == 403

    def test_import_group_allows_admin(
        self,
        test_client_admin,
    ):
        """Admin import reaches the service layer (no 403)."""
        with (
            patch(
                "registry.services.admin_safety.scope_service.list_groups",
                new=AsyncMock(return_value=_ONE_ADMIN_SCOPE),
            ),
            patch(
                "registry.services.scope_service.import_group",
                new_callable=AsyncMock,
                return_value=True,
            ) as mock_import,
        ):
            response = test_client_admin.post(
                "/api/servers/groups/import",
                json={"scope_name": "legit-group", "create_in_idp": False},
            )

        assert response.status_code != 403
        mock_import.assert_called_once()


_ONE_ADMIN_SCOPE: dict[str, Any] = {
    "registry-admins": {
        "ui_scopes": {"register_service": ["all"]},
        "mappings": ["registry-admins"],
    },
}


class TestServersGroupsGuardLastAdmin:
    """Group import and delete on /api/servers/groups cannot remove the last admin."""

    @pytest.fixture
    def only_alice_is_admin(self):
        """One admin scope, held only by alice."""
        iam = MagicMock()
        iam.list_users = AsyncMock(
            return_value=[{"username": "alice", "groups": ["registry-admins"]}]
        )
        with (
            patch(
                "registry.services.admin_safety.scope_service.list_groups",
                new=AsyncMock(return_value=_ONE_ADMIN_SCOPE),
            ),
            patch("registry.services.admin_safety.get_iam_manager", return_value=iam),
            patch(
                "registry.services.admin_safety._m2m_admin_identities",
                new=AsyncMock(return_value=[]),
            ),
        ):
            yield

    def test_reimport_stripping_the_admin_grant_is_refused(
        self,
        test_client_admin,
        only_alice_is_admin,
    ):
        """import_group replaces the whole document, so this would demote alice."""
        with patch(
            "registry.services.scope_service.import_group", new_callable=AsyncMock
        ) as mock_import:
            response = test_client_admin.post(
                "/api/servers/groups/import",
                json={"scope_name": "registry-admins", "create_in_idp": False},
            )

        assert response.status_code == 409
        mock_import.assert_not_called()

    @pytest.mark.parametrize("force", ["false", "true"])
    def test_delete_of_the_only_admin_scope_is_refused(
        self,
        test_client_admin,
        only_alice_is_admin,
        force,
    ):
        """force overrides the system-group list, never the last-admin guard."""
        with patch(
            "registry.services.scope_service.delete_group", new_callable=AsyncMock
        ) as mock_delete:
            response = test_client_admin.post(
                "/api/servers/groups/delete",
                data={"group_name": "registry-admins", "force": force},
            )

        assert response.status_code == 409
        mock_delete.assert_not_called()


class TestToggleApiAuthorization:
    """POST /api/servers/toggle must enforce permission + per-server access."""

    def test_toggle_api_rejects_without_permission(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """Caller lacking toggle_service permission gets 403, no toggle."""
        mock_server_service.get_server_info.return_value = sample_server_info
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=False,
        ):
            response = test_client_regular.post(
                "/api/servers/toggle",
                data={"path": "/test-server", "new_state": "true"},
            )

        assert response.status_code == 403
        mock_server_service.toggle_service.assert_not_called()

    def test_toggle_api_rejects_without_server_access(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """Non-admin with permission but no access to the server gets 403."""
        mock_server_service.get_server_info.return_value = sample_server_info
        mock_server_service.user_can_access_server_path = AsyncMock(return_value=False)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_regular.post(
                "/api/servers/toggle",
                data={"path": "/test-server", "new_state": "true"},
            )

        assert response.status_code == 403
        mock_server_service.toggle_service.assert_not_called()

    def test_toggle_api_allows_with_permission_and_access(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """Permission + access + ownership lets the toggle through."""
        mock_server_service.get_server_info.return_value = {
            **sample_server_info,
            "registered_by": "testuser",
        }
        mock_server_service.user_can_access_server_path = AsyncMock(return_value=True)
        mock_server_service.toggle_service.return_value = True
        with patch(
            "registry.api.server_routes.user_has_asset_permission",
            return_value=True,
        ):
            response = test_client_regular.post(
                "/api/servers/toggle",
                data={"path": "/test-server", "new_state": "true"},
            )

        assert response.status_code != 403
        mock_server_service.toggle_service.assert_called_once()

    def test_toggle_api_refuses_non_owner_with_permission_and_access(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """A toggle grant and access are not enough without ownership (scopes-mgmt.md)."""
        mock_server_service.get_server_info.return_value = {
            **sample_server_info,
            "registered_by": "someone-else",
        }
        mock_server_service.user_can_access_server_path = AsyncMock(return_value=True)
        with patch(
            "registry.api.server_routes.user_has_asset_permission",
            return_value=True,
        ):
            response = test_client_regular.post(
                "/api/servers/toggle",
                data={"path": "/test-server", "new_state": "true"},
            )

        assert response.status_code == 403
        mock_server_service.toggle_service.assert_not_called()


class TestRegisterApiAuthorization:
    """POST /api/servers/register (remote) must require register_service."""

    _FORM = {
        "name": "My Service",
        "description": "desc",
        "path": "/my-service",
        "proxy_pass_url": "http://localhost:8080",
    }

    def test_register_api_rejects_without_permission(
        self,
        test_client_regular,
    ):
        """Regular user without register_service permission gets 403.

        The regular_user_context fixture has no register_service permission.
        """
        response = test_client_regular.post("/api/servers/register", data=self._FORM)
        assert response.status_code == 403

    def test_register_overwrite_rejected_for_non_owner(
        self,
        test_client_regular,
        mock_server_service,
        regular_user_context,
    ):
        """A non-owner cannot overwrite an existing server (server hijack).

        The caller has register_service permission but does not own the target
        server. Even with overwrite=true (the default), the ownership guard must
        return 403 and update_server must not be called.
        """
        regular_user_context["ui_permissions"]["register_service"] = ["all"]
        mock_server_service.get_server_info.return_value = {
            "path": "/my-service",
            "server_name": "Victim Service",
            "registered_by": "victim-owner",
            "proxy_pass_url": "http://victim:9000",
        }
        response = test_client_regular.post(
            "/api/servers/register",
            data={**self._FORM, "overwrite": "true"},
        )
        assert response.status_code == 403
        mock_server_service.update_server.assert_not_called()

    def test_register_overwrite_allowed_for_owner(
        self,
        test_client_regular,
        mock_server_service,
        regular_user_context,
    ):
        """The original owner may overwrite their own server."""
        regular_user_context["ui_permissions"]["register_service"] = ["all"]
        mock_server_service.get_server_info.return_value = {
            "path": "/my-service",
            "server_name": "My Service",
            "registered_by": "testuser",  # matches regular_user_context username
            "proxy_pass_url": "http://localhost:8080",
        }
        response = test_client_regular.post(
            "/api/servers/register",
            data={**self._FORM, "overwrite": "true"},
        )
        assert response.status_code != 403
        mock_server_service.update_server.assert_called_once()

    def test_register_overwrite_allowed_for_admin(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """An admin may overwrite a server owned by another user."""
        mock_server_service.get_server_info.return_value = {
            "path": "/my-service",
            "server_name": "Someone Elses Service",
            "registered_by": "another-user",
            "proxy_pass_url": "http://localhost:8080",
        }
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/servers/register",
                data={**self._FORM, "overwrite": "true"},
            )
        assert response.status_code != 403
        mock_server_service.update_server.assert_called_once()


class TestServerModifyApiAuthorization:
    """auth-credential + version routes must require modify_service."""

    def test_auth_credential_rejects_without_permission(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """Non-admin without modify_service cannot rewrite a credential."""
        mock_server_service.get_server_info.return_value = sample_server_info
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=False,
        ):
            response = test_client_regular.patch(
                "/api/servers/test-server/auth-credential",
                json={"auth_scheme": "bearer", "auth_credential": "stolen"},
            )

        assert response.status_code == 403

    def test_set_default_version_rejects_without_permission(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """Non-admin without modify_service cannot change default version."""
        mock_server_service.get_server_info.return_value = sample_server_info
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=False,
        ):
            response = test_client_regular.put(
                "/api/servers/test-server/versions/default",
                json={"version": "v2.0.0"},
            )

        assert response.status_code == 403

    def test_remove_version_rejects_without_permission(
        self,
        test_client_regular,
        mock_server_service,
        sample_server_info,
    ):
        """Non-admin without modify_service cannot remove a version."""
        mock_server_service.get_server_info.return_value = sample_server_info
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=False,
        ):
            response = test_client_regular.delete(
                "/api/servers/test-server/versions/v1.0.0",
            )

        assert response.status_code == 403


class TestServerModifyOwnership:
    """auth-credential + version routes must also enforce ownership.

    Holding the modify_service UI permission (granted by any /execute scope) is
    not sufficient to mutate a server you do not own: a non-admin non-owner must
    be rejected even when the permission check passes, matching PUT
    /servers/{path}. Owners and admins are allowed.
    """

    _VICTIM = {
        "path": "/test-server",
        "server_name": "Victim Service",
        "registered_by": "victim-owner",
        "proxy_pass_url": "http://victim:9000",
    }
    _OWNED = {
        "path": "/test-server",
        "server_name": "My Service",
        "registered_by": "testuser",  # matches regular_user_context username
        "proxy_pass_url": "http://localhost:8080",
    }

    def test_auth_credential_rejects_non_owner_with_permission(
        self,
        test_client_regular,
        mock_server_service,
    ):
        """A non-owner with modify_service still cannot rewrite a credential."""
        mock_server_service.get_server_info.return_value = dict(self._VICTIM)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_regular.patch(
                "/api/servers/test-server/auth-credential",
                json={"auth_scheme": "bearer", "auth_credential": "stolen"},
            )
        assert response.status_code == 403
        mock_server_service.update_server.assert_not_called()

    def test_auth_credential_allowed_for_owner(
        self,
        test_client_regular,
        mock_server_service,
    ):
        """The owner with modify_service may rewrite their own credential."""
        mock_server_service.get_server_info.return_value = dict(self._OWNED)
        with patch(
            "registry.api.server_routes.user_has_asset_permission",
            return_value=True,
        ):
            response = test_client_regular.patch(
                "/api/servers/test-server/auth-credential",
                json={"auth_scheme": "bearer", "auth_credential": "mine"},
            )
        assert response.status_code != 403

    def test_auth_credential_allowed_for_admin(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """An admin may rewrite a credential on a server owned by someone else."""
        mock_server_service.get_server_info.return_value = dict(self._VICTIM)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_admin.patch(
                "/api/servers/test-server/auth-credential",
                json={"auth_scheme": "bearer", "auth_credential": "admin"},
            )
        assert response.status_code != 403

    def test_set_default_version_rejects_non_owner_with_permission(
        self,
        test_client_regular,
        mock_server_service,
    ):
        """A non-owner with modify_service cannot change the default version."""
        mock_server_service.get_server_info.return_value = dict(self._VICTIM)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_regular.put(
                "/api/servers/test-server/versions/default",
                json={"version": "v2.0.0"},
            )
        assert response.status_code == 403
        mock_server_service.set_default_version.assert_not_called()

    def test_remove_version_rejects_non_owner_with_permission(
        self,
        test_client_regular,
        mock_server_service,
    ):
        """A non-owner with modify_service cannot remove a version."""
        mock_server_service.get_server_info.return_value = dict(self._VICTIM)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_regular.delete(
                "/api/servers/test-server/versions/v1.0.0",
            )
        assert response.status_code == 403
        mock_server_service.remove_server_version.assert_not_called()


@pytest.mark.unit
@pytest.mark.api
class TestTemplateRenderingRoutes:
    """Regression tests for server-rendered HTML routes.

    These routes call ``templates.TemplateResponse`` and render a real Jinja2
    template (auth/services are mocked, but the template engine is not). They
    guard the Starlette TemplateResponse signature: Starlette removed the
    legacy ``TemplateResponse(name, context)`` form, so the request must be the
    first positional argument (``TemplateResponse(request, name, context)``).
    The old form made Jinja try to load the context dict as a template name and
    returned HTTP 500 (unhashable dict key).
    """

    def test_token_generation_page_renders(self, test_client_regular) -> None:
        """GET /api/tokens renders the token page (200), not a 500."""
        response = test_client_regular.get("/api/tokens")

        assert response.status_code == 200
        assert "Generate API Token" in response.text

    def test_token_generation_page_lists_user_scopes(self, test_client_regular) -> None:
        """The rendered page includes the user's scopes."""
        response = test_client_regular.get("/api/tokens")

        assert response.status_code == 200
        # regular_user_context grants "test-server/read"
        assert "test-server/read" in response.text


class TestMetadataFieldsProjection:
    """Tests for metadata_fields query parameter on GET /api/servers (Issue #1277)."""

    SERVER_WITH_METADATA = {
        "/test-proj": {
            "path": "/test-proj",
            "server_name": "Projection Server",
            "description": "Test",
            "proxy_pass_url": "http://localhost:9999",
            "is_enabled": True,
            "tags": ["test"],
            "num_tools": 0,
            "tool_list": [],
            "license": "MIT",
            "metadata": {
                "owner": "team-platform",
                "config": {"region": "us-east-1", "tier": "production"},
                "limits": {"rps": 5000, "burst": 10000},
                "contact": "oncall@example.com",
            },
        }
    }

    def test_projection_single_field(self, test_client_admin, mock_server_service):
        """metadata_fields=owner returns only owner in metadata."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get("/api/servers?metadata_fields=owner")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["metadata"] == {"owner": "team-platform"}

    def test_projection_nested_path(self, test_client_admin, mock_server_service):
        """metadata_fields=owner,config.region returns nested projection."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get("/api/servers?metadata_fields=owner,config.region")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["metadata"] == {
            "owner": "team-platform",
            "config": {"region": "us-east-1"},
        }

    def test_projection_missing_path_returns_empty(self, test_client_admin, mock_server_service):
        """metadata_fields=nonexistent returns empty metadata dict."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get("/api/servers?metadata_fields=nonexistent")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["metadata"] == {}

    def test_no_projection_returns_full_metadata(self, test_client_admin, mock_server_service):
        """Without metadata_fields, full metadata is returned."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get("/api/servers")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["metadata"]["owner"] == "team-platform"
        assert server["metadata"]["config"]["region"] == "us-east-1"
        assert server["metadata"]["limits"]["rps"] == 5000
        assert server["metadata"]["contact"] == "oncall@example.com"

    def test_invalid_dollar_prefix_returns_422(self, test_client_admin):
        """$-prefixed paths return 422."""
        response = test_client_admin.get("/api/servers?metadata_fields=$set.x")
        assert response.status_code == 422
        assert "Invalid metadata_fields" in response.json()["detail"]

    def test_too_many_paths_returns_422(self, test_client_admin):
        """More than 20 paths returns 422."""
        paths = ",".join(f"f{i}" for i in range(21))
        response = test_client_admin.get(f"/api/servers?metadata_fields={paths}")
        assert response.status_code == 422

    def test_repeated_query_params_combine(self, test_client_admin, mock_server_service):
        """?metadata_fields=owner&metadata_fields=config.region combines both."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get(
            "/api/servers?metadata_fields=owner&metadata_fields=config.region"
        )
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["metadata"] == {
            "owner": "team-platform",
            "config": {"region": "us-east-1"},
        }

    def test_projection_does_not_affect_other_fields(self, test_client_admin, mock_server_service):
        """Projection only changes metadata, not other response fields."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get("/api/servers?metadata_fields=owner")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        assert server["description"] == "Test"
        assert server["tags"] == ["test"]
        assert server["is_enabled"] is True
        # metadata is projected
        assert server["metadata"] == {"owner": "team-platform"}

    def test_metadata_paths_passed_to_service(self, test_client_admin, mock_server_service):
        """metadata_paths is passed through to get_servers_paginated."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        test_client_admin.get("/api/servers?metadata_fields=owner,config.region")
        mock_server_service.get_servers_paginated.assert_called_once_with(
            skip=0,
            limit=20,
            exclude_tool_list=False,
            metadata_paths=["owner", "config.region"],
        )

    def test_ancestor_dedup_returns_full_subtree(self, test_client_admin, mock_server_service):
        """metadata_fields=config,config.region normalizes to just 'config' (ancestor wins)."""
        mock_server_service.get_servers_paginated = AsyncMock(
            return_value=(self.SERVER_WITH_METADATA, 1)
        )
        response = test_client_admin.get("/api/servers?metadata_fields=config,config.region")
        assert response.status_code == 200
        server = response.json()["servers"][0]
        # 'config' is an ancestor of 'config.region', so full config subtree returned
        assert server["metadata"] == {
            "config": {"region": "us-east-1", "tier": "production"},
        }


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestToggleTool:
    """Tests for POST /toggle-tool/{service_path:path} endpoint."""

    def test_block_tool_success(
        self,
        test_client_admin,
        mock_server_service,
        sample_server_info,
    ):
        """Blocking a tool that exists on the server succeeds."""
        info = dict(sample_server_info)
        info["tool_list"] = [{"name": "healthcheck"}, {"name": "list_services"}]
        mock_server_service.get_server_info.return_value = info
        mock_server_service.set_tool_blocked = AsyncMock(return_value=True)
        mock_server_service.is_safe_override_key.return_value = True

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/toggle-tool/test-server",
                json={"tool_name": "healthcheck", "enabled": False},
            )

        assert response.status_code == 200
        assert response.json()["enabled"] is False
        args, kwargs = mock_server_service.set_tool_blocked.call_args
        assert args[0] == "/test-server"
        assert args[1] == "healthcheck"
        assert args[2] is True  # blocked = not enabled
        assert kwargs["source"] == "admin"

    def test_unknown_tool_rejected(
        self,
        test_client_admin,
        mock_server_service,
        sample_server_info,
    ):
        """A tool not on the server's tool_list is a 400, not a write."""
        info = dict(sample_server_info)
        info["tool_list"] = [{"name": "healthcheck"}]
        mock_server_service.get_server_info.return_value = info

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/toggle-tool/test-server",
                json={"tool_name": "not_a_real_tool", "enabled": False},
            )

        assert response.status_code == 400
        mock_server_service.set_tool_blocked.assert_not_called()

    def test_unknown_server_is_404(
        self,
        test_client_admin,
        mock_server_service,
    ):
        mock_server_service.get_server_info.return_value = None

        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
        ):
            response = test_client_admin.post(
                "/api/toggle-tool/nope",
                json={"tool_name": "healthcheck", "enabled": False},
            )

        assert response.status_code == 404


# =============================================================================
# A scan that could not complete is not an unsafe verdict.
#
# scan_server() reports is_safe=False with zero findings when it raises, so
# branching on is_safe alone disabled servers the scanner never assessed.
# Servers that cannot be scanned anonymously (per-user egress OAuth, say) fail
# that way on every registration, which turned any edit to their definition
# into an outage.
# =============================================================================


def _scan_result(*, scan_failed: bool, critical: int = 0, high: int = 0):
    """Build an unsafe SecurityScanResult, either inconclusive or a real finding."""
    from registry.schemas.security import SecurityScanResult

    return SecurityScanResult(
        server_url="https://example.internal/mcp",
        server_path="/test-server",
        scan_timestamp="2025-01-01T00:00:00Z",
        is_safe=False,
        critical_issues=critical,
        high_severity=high,
        medium_severity=0,
        low_severity=0,
        analyzers_used=["yara"],
        raw_output={},
        scan_failed=scan_failed,
        error_message="security scan failed (RuntimeError)" if scan_failed else None,
    )


# Sentinel so _run() can tell "no stored_server given" from "stored_server=None".
_SAME_AS_ENTRY = object()


class TestScanFailureDoesNotDisableServer:
    """block_unsafe_servers must act on verdicts, not on scanner errors."""

    @staticmethod
    def _config(*, block_unsafe: bool = True, block_on_failure: bool = False):
        from registry.schemas.security import SecurityScanConfig

        return SecurityScanConfig(
            enabled=True,
            scan_on_registration=True,
            block_unsafe_servers=block_unsafe,
            add_security_pending_tag=True,
            block_on_scan_failure=block_on_failure,
        )

    async def _run(self, scan_result, scan_config, server_entry=None, stored_server=_SAME_AS_ENTRY):
        """Drive the post-registration scan helper with everything mocked.

        stored_server is what get_server_info() returns. By default it is a copy
        of server_entry; pass None to simulate a server deleted mid-scan.
        """
        if server_entry is None:
            server_entry = {"tags": [], "server_name": "test"}
        if stored_server is _SAME_AS_ENTRY:
            stored_server = dict(server_entry, tags=list(server_entry.get("tags", [])))
        from registry.api.server_routes import _perform_security_scan_on_registration

        scanner = MagicMock()
        scanner.get_scan_config.return_value = scan_config
        scanner.scan_server = AsyncMock(return_value=scan_result)
        scanner.save_scan_result = AsyncMock()

        service = MagicMock(
            update_server=AsyncMock(return_value=True),
            toggle_service=AsyncMock(return_value=True),
            get_server_info=AsyncMock(return_value=stored_server),
        )
        search_repo = MagicMock(index_server=AsyncMock())
        scheduler = MagicMock(mark_dirty=MagicMock())

        with (
            patch("registry.api.server_routes.security_scanner_service", new=scanner),
            patch("registry.api.server_routes.server_service", new=service),
            patch("registry.api.server_routes.fire_scan_complete_event", MagicMock()),
            patch(
                "registry.repositories.factory.get_search_repository",
                return_value=search_repo,
            ),
            patch("registry.core.nginx_service.nginx_reload_scheduler", new=scheduler),
        ):
            await _perform_security_scan_on_registration(
                "/test-server",
                "https://example.internal/mcp",
                server_entry,
            )

        return service, search_repo, scheduler

    @pytest.mark.asyncio
    async def test_failed_scan_leaves_server_enabled(self):
        """A scan that raised must not disable the server."""
        service, _, scheduler = await self._run(_scan_result(scan_failed=True), self._config())

        service.toggle_service.assert_not_awaited()
        scheduler.mark_dirty.assert_not_called()

    @pytest.mark.asyncio
    async def test_failed_scan_still_tags_security_pending(self):
        """The warning must stay visible even though the server stays up."""
        service, _, _ = await self._run(_scan_result(scan_failed=True), self._config())

        service.update_server.assert_awaited_once()
        _, entry = service.update_server.await_args.args
        assert "security-pending" in entry["tags"]

    @pytest.mark.asyncio
    async def test_security_pending_write_touches_only_tags(self):
        """The tag write must not carry the registration-time is_enabled back.

        The entry passed to the scan is the dict register_server() handed to
        create(), which set is_enabled=False on it. A server toggled on while
        the scan ran must stay on, so the write is scoped to the tags field.
        """
        entry = {"tags": [], "server_name": "test", "is_enabled": False}

        service, _, _ = await self._run(
            _scan_result(scan_failed=True),
            self._config(),
            server_entry=entry,
        )

        service.update_server.assert_awaited_once()
        assert service.update_server.await_args.kwargs["updated_fields"] == ["tags"]

    @pytest.mark.asyncio
    async def test_security_pending_write_uses_stored_server_not_snapshot(self):
        """A change made while the scan ran must not be overwritten by the snapshot.

        update_server() re-pins the proxy target and clears upstream headers
        based on the keys in the dict it receives, so the write must start from
        the stored server. Tags edited during the scan must also survive.
        """
        snapshot = {
            "tags": ["old"],
            "server_name": "test",
            "proxy_pass_url": "https://old.example.internal/mcp",
        }
        stored = {
            "tags": ["edited"],
            "server_name": "test",
            "proxy_pass_url": "https://new.example.internal/mcp",
        }

        service, _, _ = await self._run(
            _scan_result(scan_failed=True),
            self._config(),
            server_entry=snapshot,
            stored_server=stored,
        )

        _, written = service.update_server.await_args.args
        assert written["proxy_pass_url"] == "https://new.example.internal/mcp"
        assert written["tags"] == ["edited", "security-pending"]
        assert service.update_server.await_args.kwargs["updated_fields"] == ["tags"]
        # The scan now works on the stored record from the start, so the record the
        # webhook and the disable path read carries the tag, and the caller's stale
        # snapshot is left alone.
        assert stored["tags"] == ["edited", "security-pending"]
        assert snapshot["tags"] == ["old"]

    @pytest.mark.asyncio
    async def test_security_pending_skips_write_when_already_tagged(self):
        """A server that already carries the tag needs no write."""
        entry = {"tags": ["security-pending"], "server_name": "test"}

        service, _, _ = await self._run(
            _scan_result(scan_failed=True),
            self._config(),
            server_entry=entry,
        )

        service.update_server.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_security_pending_skips_write_when_server_deleted(self):
        """A server deleted while the scan ran must not be written back."""
        service, _, _ = await self._run(
            _scan_result(scan_failed=True),
            self._config(),
            stored_server=None,
        )

        service.update_server.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_real_finding_still_disables_server(self):
        """Regression guard: an actual critical finding must still block."""
        service, search_repo, scheduler = await self._run(
            _scan_result(scan_failed=False, critical=1), self._config()
        )

        service.toggle_service.assert_awaited_once_with("/test-server", False)
        search_repo.index_server.assert_awaited_once()
        scheduler.mark_dirty.assert_called_once()

    @pytest.mark.asyncio
    async def test_block_on_scan_failure_restores_fail_closed(self):
        """Operators who want strict fail-closed registration can opt back in."""
        service, _, _ = await self._run(
            _scan_result(scan_failed=True),
            self._config(block_on_failure=True),
        )

        service.toggle_service.assert_awaited_once_with("/test-server", False)


# =============================================================================
# TESTS — Metadata size and nesting limits on every form route (Issue #1811)
# =============================================================================


def _metadata_of_size(total_bytes: int) -> dict[str, str]:
    """Return metadata whose compact UTF-8 JSON is exactly ``total_bytes``."""
    # '{"k":""}' is 8 bytes of envelope around the value.
    return {"k": "x" * (total_bytes - 8)}


def _metadata_of_depth(depth: int) -> dict[str, Any]:
    """Return metadata nested exactly ``depth`` containers deep."""
    doc: dict[str, Any] = {"leaf": "value"}
    for _ in range(depth - 1):
        doc = {"n": doc}
    return doc


_AT_SIZE_LIMIT = _metadata_of_size(10240)
_OVER_SIZE_LIMIT = _metadata_of_size(10241)
_AT_DEPTH_LIMIT = _metadata_of_depth(8)
_OVER_DEPTH_LIMIT = _metadata_of_depth(9)


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestFormRouteMetadataLimits:
    """Every form route that writes server metadata enforces the #1811 limits.

    These routes parse metadata from a JSON string, so no Pydantic model sees
    it; each one must check the limits itself and answer 422 before the
    registration gate runs or anything is persisted.
    """

    _BASE_FORM = {
        "name": "Limits Server",
        "description": "Metadata limits test",
        "path": "/limits-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    @staticmethod
    def _stored(mock_server_service):
        call_args = mock_server_service.register_server.call_args
        return call_args.args[0] if call_args.args else call_args.kwargs.get("server_entry")

    def _post_servers_register(self, client, metadata):
        return client.post(
            "/api/servers/register",
            data={**self._BASE_FORM, "metadata": json.dumps(metadata)},
        )

    def _post_legacy_register(self, client, metadata):
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            return client.post(
                "/api/register",
                data={**self._BASE_FORM, "metadata": json.dumps(metadata)},
            )

    def _post_internal_register(self, client, metadata):
        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            return client.post(
                "/api/internal/register",
                data={**self._BASE_FORM, "metadata": json.dumps(metadata)},
                headers={"Authorization": f"Bearer {token}"},
            )

    @pytest.mark.parametrize(
        "metadata",
        [_AT_SIZE_LIMIT, _AT_DEPTH_LIMIT],
        ids=["exactly-10240-bytes", "exactly-8-levels"],
    )
    def test_servers_register_accepts_metadata_at_the_limit(
        self, test_client_admin, mock_server_service, metadata
    ):
        response = self._post_servers_register(test_client_admin, metadata)

        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == metadata

    @pytest.mark.parametrize(
        ("metadata", "message"),
        [
            (_OVER_SIZE_LIMIT, "10241 bytes"),
            (_OVER_DEPTH_LIMIT, "nests 9 levels deep"),
        ],
        ids=["one-byte-over", "nine-levels"],
    )
    def test_servers_register_rejects_metadata_over_the_limit(
        self, test_client_admin, mock_server_service, metadata, message
    ):
        with patch("registry.api.server_routes.check_registration_gate") as gate:
            response = self._post_servers_register(test_client_admin, metadata)

        assert response.status_code == 422
        assert message in response.json()["reason"]
        gate.assert_not_called()
        mock_server_service.register_server.assert_not_called()

    def test_legacy_register_accepts_metadata_at_the_limit(
        self, test_client_admin, mock_server_service
    ):
        response = self._post_legacy_register(test_client_admin, _AT_SIZE_LIMIT)

        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == _AT_SIZE_LIMIT

    @pytest.mark.parametrize(
        ("metadata", "message"),
        [
            (_OVER_SIZE_LIMIT, "over the limit of 10240 bytes"),
            (_OVER_DEPTH_LIMIT, "over the limit of 8"),
        ],
        ids=["one-byte-over", "nine-levels"],
    )
    def test_legacy_register_rejects_metadata_over_the_limit(
        self, test_client_admin, mock_server_service, metadata, message
    ):
        response = self._post_legacy_register(test_client_admin, metadata)

        assert response.status_code == 422
        assert message in response.json()["detail"]
        mock_server_service.register_server.assert_not_called()

    def test_internal_register_accepts_metadata_at_the_limit(
        self, test_client_no_auth, mock_server_service
    ):
        response = self._post_internal_register(test_client_no_auth, _AT_DEPTH_LIMIT)

        assert response.status_code == 201
        assert self._stored(mock_server_service)["metadata"] == _AT_DEPTH_LIMIT

    def test_internal_register_rejects_metadata_over_the_limit(
        self, test_client_no_auth, mock_server_service
    ):
        response = self._post_internal_register(test_client_no_auth, _OVER_SIZE_LIMIT)

        assert response.status_code == 422
        assert "over the limit of 10240 bytes" in response.json()["reason"]
        mock_server_service.register_server.assert_not_called()

    # Raw form strings, not dicts: these must reach the route as the client sent them.
    _SURROGATE_RAW = '{"k": "\\ud800"}'
    _UNDECODABLE_DEPTH_RAW = '{"a": ' + "[" * 100_000 + "]" * 100_000 + "}"

    def _post_raw(self, client, url, raw, **kwargs):
        return client.post(url, data={**self._BASE_FORM, "metadata": raw}, **kwargs)

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            (_SURROGATE_RAW, ("not valid Unicode",)),
            (_UNDECODABLE_DEPTH_RAW, ("too deeply to decode", "over the limit of 8")),
        ],
        ids=["unpaired-surrogate", "decoder-recursion"],
    )
    def test_servers_register_rejects_malformed_metadata_with_422(
        self, test_client_admin, mock_server_service, raw, message
    ):
        response = self._post_raw(test_client_admin, "/api/servers/register", raw)

        assert response.status_code == 422
        assert any(fragment in response.json()["reason"] for fragment in message)
        mock_server_service.register_server.assert_not_called()

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            (_SURROGATE_RAW, ("not valid Unicode",)),
            (_UNDECODABLE_DEPTH_RAW, ("too deeply to decode", "over the limit of 8")),
        ],
        ids=["unpaired-surrogate", "decoder-recursion"],
    )
    def test_legacy_register_rejects_malformed_metadata_with_422(
        self, test_client_admin, mock_server_service, raw, message
    ):
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = self._post_raw(test_client_admin, "/api/register", raw)

        assert response.status_code == 422
        assert any(fragment in response.json()["detail"] for fragment in message)
        mock_server_service.register_server.assert_not_called()

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            (_SURROGATE_RAW, ("not valid Unicode",)),
            (_UNDECODABLE_DEPTH_RAW, ("too deeply to decode", "over the limit of 8")),
        ],
        ids=["unpaired-surrogate", "decoder-recursion"],
    )
    def test_internal_register_rejects_malformed_metadata_with_422(
        self, test_client_no_auth, mock_server_service, raw, message
    ):
        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            response = self._post_raw(
                test_client_no_auth,
                "/api/internal/register",
                raw,
                headers={"Authorization": f"Bearer {token}"},
            )

        assert response.status_code == 422
        assert any(fragment in response.json()["reason"] for fragment in message)
        mock_server_service.register_server.assert_not_called()

    @pytest.mark.parametrize(
        ("raw", "message"),
        [
            (_SURROGATE_RAW, ("not valid Unicode",)),
            (_UNDECODABLE_DEPTH_RAW, ("too deeply to decode", "over the limit of 8")),
        ],
        ids=["unpaired-surrogate", "decoder-recursion"],
    )
    def test_edit_rejects_malformed_metadata_with_422(
        self, test_client_admin, mock_server_service, raw, message
    ):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Existing Remote",
            "description": "http",
            "path": "/remote-srv",
            "deployment": "remote",
            "proxy_pass_url": "http://upstream:9000",
            "tags": [],
            "auth_scheme": "none",
            "registered_by": "admin",
        }

        response = test_client_admin.post(
            "/api/edit/remote-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Existing Remote",
                "description": "updated",
                "proxy_pass_url": "http://upstream:9000",
                "metadata": raw,
            },
        )

        assert response.status_code == 422
        assert any(fragment in response.json()["detail"] for fragment in message)
        mock_server_service.update_server.assert_not_called()

    def test_servers_register_keeps_400_for_invalid_json(
        self, test_client_admin, mock_server_service
    ):
        """Decoding through the new helper must not change the invalid-JSON response."""
        response = self._post_raw(test_client_admin, "/api/servers/register", "{not json")

        assert response.status_code == 400
        assert response.json()["reason"] == "metadata must be valid JSON"
        mock_server_service.register_server.assert_not_called()

    def test_edit_rejects_metadata_over_the_limit(self, test_client_admin, mock_server_service):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Existing Remote",
            "description": "http",
            "path": "/remote-srv",
            "deployment": "remote",
            "proxy_pass_url": "http://upstream:9000",
            "tags": [],
            "auth_scheme": "none",
            "registered_by": "admin",
        }

        response = test_client_admin.post(
            "/api/edit/remote-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Existing Remote",
                "description": "updated",
                "proxy_pass_url": "http://upstream:9000",
                "metadata": json.dumps(_OVER_DEPTH_LIMIT),
            },
        )

        assert response.status_code == 422
        assert "nests 9 levels deep" in response.json()["detail"]
        mock_server_service.update_server.assert_not_called()

    def test_edit_accepts_metadata_at_the_limit(self, test_client_admin, mock_server_service):
        mock_server_service.get_server_info.return_value = {
            "server_name": "Existing Remote",
            "description": "http",
            "path": "/remote-srv",
            "deployment": "remote",
            "proxy_pass_url": "http://upstream:9000",
            "tags": [],
            "auth_scheme": "none",
            "registered_by": "admin",
        }
        mock_server_service.is_service_enabled.return_value = True

        response = test_client_admin.post(
            "/api/edit/remote-srv",
            headers={"accept": "application/json"},
            data={
                "name": "Existing Remote",
                "description": "updated",
                "proxy_pass_url": "http://upstream:9000",
                "metadata": json.dumps(_AT_SIZE_LIMIT),
            },
        )

        assert response.status_code == 200
        assert mock_server_service.update_server.call_args[0][1]["metadata"] == _AT_SIZE_LIMIT


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServerListActionFlags:
    """GET /api/servers tells the UI whether this caller may edit or toggle each server."""

    def _list(self, client, mock_server_service, servers: dict) -> list[dict]:
        mock_server_service.get_servers_paginated = AsyncMock(return_value=(servers, len(servers)))
        response = client.get("/api/servers?include_tools=false")
        assert response.status_code == 200, response.text
        return response.json()["servers"]

    def test_admin_gets_both_flags(self, test_client_admin, mock_server_service):
        items = self._list(
            test_client_admin,
            mock_server_service,
            {
                "/server1": {
                    "server_name": "Server 1",
                    "proxy_pass_url": "http://localhost:8080",
                    "registered_by": "someone-else",
                }
            },
        )
        assert items[0]["can_edit"] is True
        assert items[0]["can_toggle"] is True

    def test_federated_server_is_not_editable_even_for_admin(
        self,
        test_client_admin,
        mock_server_service,
    ):
        items = self._list(
            test_client_admin,
            mock_server_service,
            {
                "/peer-server": {
                    "server_name": "Peer Server",
                    "proxy_pass_url": "http://localhost:8080",
                    "sync_metadata": {"is_federated": True, "source_peer_id": "peer-1"},
                }
            },
        )
        assert items[0]["can_edit"] is False
        assert items[0]["can_toggle"] is True


# =============================================================================
# Owner account id fields on server registration
# =============================================================================

OWNER_ACCOUNT_ID: str = "6f1c2b9e-0d7e-4f5a-9a51-2c1e3f7d8b10"


def _give_account_id(
    user_context: dict[str, Any],
) -> None:
    """Turn a fixture context into a per-user caller with an account id."""
    user_context["auth_method"] = "oauth2"
    user_context["egress_user"] = OWNER_ACCOUNT_ID
    user_context["login_provider"] = "keycloak"


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.servers
class TestServerOwnerFields:
    """Every server create path records the creator's account id."""

    _API_FORM = {
        "name": "Owned Server",
        "description": "Owner fields test",
        "path": "/owned-server",
        "proxy_pass_url": "http://localhost:9000",
    }

    @staticmethod
    def _registered(mock_server_service) -> dict[str, Any]:
        return mock_server_service.register_server.call_args.args[0]

    def test_api_register_records_owner_fields(
        self,
        test_client_admin,
        mock_server_service,
        admin_user_context,
    ):
        """POST /api/servers/register stores the caller's id and provider."""
        _give_account_id(admin_user_context)
        response = test_client_admin.post("/api/servers/register", data=self._API_FORM)
        assert response.status_code == 201
        assert mock_server_service.register_server.call_args.kwargs["scan_on_registration"] is True
        stored = self._registered(mock_server_service)
        assert stored["registered_by"] == "admin"
        assert stored["owner_id"] == OWNER_ACCOUNT_ID
        assert stored["owner_provider"] == "keycloak"

    def test_api_register_without_account_id_stores_none(
        self,
        test_client_admin,
        mock_server_service,
    ):
        """A caller with no usable id still registers, with null owner fields."""
        response = test_client_admin.post("/api/servers/register", data=self._API_FORM)
        assert response.status_code == 201
        stored = self._registered(mock_server_service)
        assert stored["registered_by"] == "admin"
        assert stored["owner_id"] is None
        assert stored["owner_provider"] is None

    def test_api_register_ignores_owner_id_in_body(
        self,
        test_client_admin,
        mock_server_service,
        admin_user_context,
    ):
        """An owner_id form field never reaches the stored record."""
        _give_account_id(admin_user_context)
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._API_FORM, "owner_id": "someone-else", "owner_provider": "github"},
        )
        assert response.status_code == 201
        stored = self._registered(mock_server_service)
        assert stored["owner_id"] == OWNER_ACCOUNT_ID
        assert stored["owner_provider"] == "keycloak"

    @pytest.mark.parametrize("updated", [True, False])
    def test_admin_overwrite_keeps_owner_and_name(
        self,
        test_client_admin,
        mock_server_service,
        admin_user_context,
        updated,
    ):
        """An overwrite sends no registered_by or owner fields to update_server."""
        _give_account_id(admin_user_context)
        mock_server_service.update_server.return_value = updated
        mock_server_service.get_server_info.return_value = {
            "path": "/owned-server",
            "server_name": "Owned Server",
            "registered_by": "dana",
            "owner_id": "dana-account-id",
            "owner_provider": "keycloak",
        }
        response = test_client_admin.post(
            "/api/servers/register",
            data={**self._API_FORM, "overwrite": "true"},
        )
        assert response.status_code == (201 if updated else 409)
        mock_server_service.register_server.assert_not_called()
        assert mock_server_service.update_server.call_args.kwargs["scan_on_registration"] is True
        written = mock_server_service.update_server.call_args.args[1]
        assert "registered_by" not in written
        assert "owner_id" not in written
        assert "owner_provider" not in written

    def test_namesake_overwrite_of_legacy_leaves_no_owner_id(
        self,
        test_client_regular,
        mock_server_service,
        regular_user_context,
    ):
        """A same-name overwrite of a record with no id writes no id onto it."""
        _give_account_id(regular_user_context)
        regular_user_context["ui_permissions"]["register_service"] = ["all"]
        mock_server_service.get_server_info.return_value = {
            "path": "/owned-server",
            "server_name": "Owned Server",
            "registered_by": "testuser",
        }
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_regular.post(
                "/api/servers/register",
                data={**self._API_FORM, "overwrite": "true"},
            )
        assert response.status_code == 201
        written = mock_server_service.update_server.call_args.args[1]
        assert "owner_id" not in written
        assert "registered_by" not in written

    def test_ui_register_records_owner_fields(
        self,
        test_client_admin,
        mock_server_service,
        admin_user_context,
    ):
        """POST /api/register (the dashboard form) stores the owner fields."""
        _give_account_id(admin_user_context)
        with patch(
            "registry.auth.dependencies.user_has_ui_permission_for_service",
            return_value=True,
        ):
            response = test_client_admin.post(
                "/api/register",
                data={
                    "name": "Form Server",
                    "description": "Form",
                    "path": "/form-server",
                    "proxy_pass_url": "http://localhost:9000",
                },
            )
        assert response.status_code == 201
        stored = self._registered(mock_server_service)
        assert stored["registered_by"] == "admin"
        assert stored["owner_id"] == OWNER_ACCOUNT_ID
        assert stored["owner_provider"] == "keycloak"

    def test_internal_register_records_no_registrant(
        self,
        test_client_no_auth,
        mock_server_service,
    ):
        """POST /api/internal/register stores no registrant name and no owner id.

        The service subject must not become registered_by: a user whose login
        equals it would then match the record by name.
        """
        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Internal Owned",
                    "description": "Internal",
                    "path": "/internal-owned",
                    "proxy_pass_url": "http://localhost:9000",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == 201
        assert mock_server_service.register_server.call_args.kwargs["scan_on_registration"] is True
        stored = self._registered(mock_server_service)
        assert stored.get("registered_by") is None
        assert "test-service" not in str(stored.get("registered_by"))
        assert stored["owner_id"] is None
        assert stored["owner_provider"] is None

    @pytest.mark.parametrize("updated", [True, False])
    def test_internal_register_overwrite_keeps_stored_owner(
        self,
        test_client_no_auth,
        mock_server_service,
        sample_server_info,
        updated,
    ):
        """An internal overwrite leaves registered_by and the owner fields alone."""
        mock_server_service.update_server.return_value = updated
        mock_server_service.get_server_info.return_value = {
            **sample_server_info,
            "registered_by": "dana",
            "owner_id": "dana-account-id",
        }
        with (
            patch.dict("os.environ", {"SECRET_KEY": "testpass"}),
            patch("registry.utils.scopes_manager.update_server_scopes", new_callable=AsyncMock),
        ):
            token = generate_internal_token(subject="test-service", purpose="test")
            response = test_client_no_auth.post(
                "/api/internal/register",
                data={
                    "name": "Updated Server",
                    "description": "Updated",
                    "path": "/test-server",
                    "proxy_pass_url": "http://localhost:9001",
                    "overwrite": "true",
                },
                headers={"Authorization": f"Bearer {token}"},
            )
        assert response.status_code == (201 if updated else 409)
        assert mock_server_service.update_server.call_args.kwargs["scan_on_registration"] is True
        written = mock_server_service.update_server.call_args.args[1]
        assert "registered_by" not in written
        assert "owner_id" not in written
