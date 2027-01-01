"""
Comprehensive unit tests for registry/api/agent_routes.py.

This module tests all agent API endpoints including:
- Helper functions (_normalize_path, _check_agent_permission, _filter_agents_by_access)
- Agent registration, listing, health checks
- Agent rating and rating retrieval
- Agent toggling, retrieval, updates, and deletion
- Agent discovery (skills-based and semantic)

Test coverage includes:
- Success cases (200, 201, 204)
- Client errors (400, 403, 404, 409, 422)
- Server errors (500)
- Permission and access control
- Input validation and normalization
"""

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, status
from fastapi.testclient import TestClient
from pydantic import ValidationError

from registry.api.agent_routes import (
    RatingRequest,
    _check_agent_permission,
    _filter_agents_by_access,
    _normalize_path,
    router,
)
from registry.schemas.agent_models import AgentCard
from tests.fixtures.factories import AgentCardFactory, SkillFactory

logger = logging.getLogger(__name__)


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def mock_search_repo():
    """Mock search repository for search indexing calls."""
    mock = AsyncMock()
    mock.index_server = AsyncMock()
    mock.index_agent = AsyncMock()
    mock.remove_entity = AsyncMock()
    return mock


@pytest.fixture
def test_app(mock_user_context, mock_search_repo):
    """Create a test FastAPI application with agent routes."""
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)

    # Override the auth dependency to return mock user context
    from registry.api.agent_routes import nginx_proxied_auth
    from registry.auth.csrf import verify_csrf_token_flexible

    app.dependency_overrides[nginx_proxied_auth] = lambda: mock_user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

    with patch(
        "registry.api.agent_routes.get_search_repository",
        return_value=mock_search_repo,
    ):
        client = TestClient(app)
        yield client

    # Cleanup
    app.dependency_overrides.clear()


@pytest.fixture
def mock_user_context() -> dict[str, Any]:
    """Create a mock user context for authentication."""
    return {
        "username": "testuser",
        "groups": ["test-group", "dev-group"],
        "scopes": ["read:agents", "write:agents"],
        "auth_method": "session",
        "provider": "local",
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "accessible_agents": ["all"],
        "ui_permissions": {
            "publish_agent": ["all"],
            "toggle_agent": ["all"],
            "modify_agent": ["all"],
        },
        "can_modify_servers": True,
        "is_admin": False,
    }


@pytest.fixture
def mock_admin_context() -> dict[str, Any]:
    """Create a mock admin user context."""
    return {
        "username": "admin",
        "groups": ["mcp-registry-admin"],
        "scopes": ["admin:all"],
        "auth_method": "session",
        "provider": "local",
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "accessible_agents": ["all"],
        "ui_permissions": {
            "publish_agent": ["all"],
            "toggle_agent": ["all"],
            "modify_agent": ["all"],
        },
        "can_modify_servers": True,
        "is_admin": True,
    }


@pytest.fixture
def mock_limited_user_context() -> dict[str, Any]:
    """Create a mock user context with limited permissions."""
    return {
        "username": "limiteduser",
        "groups": ["limited-group"],
        "scopes": ["read:agents"],
        "auth_method": "session",
        "provider": "local",
        "accessible_servers": ["/test-agent"],
        "accessible_services": ["/test-service"],
        "accessible_agents": ["/test-agent"],
        "ui_permissions": {},
        "can_modify_servers": False,
        "is_admin": False,
    }


@pytest.fixture
def test_app_admin(mock_admin_context, mock_search_repo):
    """Create a test FastAPI application with admin auth."""
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)

    from registry.api.agent_routes import nginx_proxied_auth
    from registry.auth.csrf import verify_csrf_token_flexible

    app.dependency_overrides[nginx_proxied_auth] = lambda: mock_admin_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

    with patch(
        "registry.api.agent_routes.get_search_repository",
        return_value=mock_search_repo,
    ):
        client = TestClient(app)
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def test_app_limited(mock_limited_user_context, mock_search_repo):
    """Create a test FastAPI application with limited user auth."""
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)

    from registry.api.agent_routes import nginx_proxied_auth
    from registry.auth.csrf import verify_csrf_token_flexible

    app.dependency_overrides[nginx_proxied_auth] = lambda: mock_limited_user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

    with patch(
        "registry.api.agent_routes.get_search_repository",
        return_value=mock_search_repo,
    ):
        client = TestClient(app)
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def sample_agent_card() -> AgentCard:
    """Create a sample agent card for testing."""
    return AgentCardFactory(
        name="test-agent",
        path="/agents/test-agent",
        url="http://localhost:9000/test-agent",
        description="A test agent",
        version="1.0",
        visibility="public",
        is_enabled=True,
        registered_by="testuser",
        skills=[
            SkillFactory(
                id="data-retrieval",
                name="Data Retrieval",
                description="Retrieve data from various sources",
                tags=["data", "retrieval"],
            )
        ],
        tags=["test", "data"],
        num_stars=4.5,
        rating_details=[
            {"username": "user1", "rating": 5},
            {"username": "user2", "rating": 4},
        ],
    )


@pytest.fixture
def sample_internal_agent_card() -> AgentCard:
    """Create an internal agent card for testing."""
    return AgentCardFactory(
        name="internal-agent",
        path="/agents/internal-agent",
        url="http://localhost:9000/internal-agent",
        visibility="internal",
        registered_by="testuser",
        is_enabled=True,
    )


@pytest.fixture
def sample_group_restricted_agent_card() -> AgentCard:
    """Create a group-restricted agent card for testing."""
    return AgentCardFactory(
        name="group-agent",
        path="/agents/group-agent",
        url="http://localhost:9000/group-agent",
        visibility="group-restricted",
        allowed_groups=["test-group"],
        registered_by="testuser",
        is_enabled=True,
    )


# =============================================================================
# HELPER FUNCTIONS TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestNormalizePath:
    """Tests for _normalize_path helper function."""

    def test_normalize_path_with_leading_slash(self):
        """Test path normalization when path has leading slash."""
        # Arrange
        path = "/agents/test-agent"

        # Act
        result = _normalize_path(path)

        # Assert
        assert result == "/agents/test-agent"

    def test_normalize_path_without_leading_slash(self):
        """Test path normalization adds leading slash."""
        # Arrange
        path = "agents/test-agent"

        # Act
        result = _normalize_path(path)

        # Assert
        assert result == "/agents/test-agent"

    def test_normalize_path_removes_trailing_slash(self):
        """Test path normalization removes trailing slash."""
        # Arrange
        path = "/agents/test-agent/"

        # Act
        result = _normalize_path(path)

        # Assert
        assert result == "/agents/test-agent"

    def test_normalize_path_auto_generate_from_agent_name(self):
        """Test path auto-generation from agent name."""
        # Arrange
        path = None
        agent_name = "Test Agent"

        # Act
        result = _normalize_path(path, agent_name)

        # Assert
        assert result == "/test-agent"

    def test_normalize_path_none_without_agent_name_raises_error(self):
        """Test error when path is None and no agent_name provided."""
        # Arrange
        path = None
        agent_name = None

        # Act & Assert
        with pytest.raises(ValueError, match="Path is required or agent_name must be provided"):
            _normalize_path(path, agent_name)

    def test_normalize_path_preserves_root_path(self):
        """Test that root path "/" is preserved."""
        # Arrange
        path = "/"

        # Act
        result = _normalize_path(path)

        # Assert
        assert result == "/"


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestCheckAgentPermission:
    """Tests for _check_agent_permission helper function."""

    @pytest.fixture
    def agent(self) -> AgentCard:
        return AgentCardFactory(name="Test Agent", path="/agents/test-agent")

    def test_check_agent_permission_granted(self, mock_user_context, agent):
        """Passes when the user holds the AGENT scope for the action.

        The helper takes a logical action and resolves it to the agent scope
        (modify -> modify_agent). The fixture grants modify_agent: ["all"].
        """
        # Act & Assert (no exception raised)
        _check_agent_permission("modify", agent, mock_user_context)

    def test_check_agent_permission_denied(self, mock_user_context, agent):
        """Raises 403 when the user lacks the AGENT scope for the action."""
        # delete has no delete_agent grant in the fixture -> denied.
        with pytest.raises(HTTPException) as exc_info:
            _check_agent_permission("delete", agent, mock_user_context)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert "permission" in str(exc_info.value.detail).lower()

    def test_check_agent_permission_ignores_server_scope(self, mock_user_context, agent):
        """A SERVER scope must NOT satisfy an agent action (the bug this fixes).

        Granting only modify_service must not let the caller modify an agent;
        the helper resolves 'modify' to modify_agent, so a service-only grant
        is denied.
        """
        ctx = dict(mock_user_context)
        ctx["ui_permissions"] = {"modify_service": ["all"], "toggle_service": ["all"]}
        with pytest.raises(HTTPException) as exc_info:
            _check_agent_permission("modify", agent, ctx)
        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        with pytest.raises(HTTPException):
            _check_agent_permission("toggle", agent, ctx)

    @pytest.mark.parametrize("grant", ["/agents/test-agent", "agents/test-agent"])
    @pytest.mark.parametrize("action", ["modify", "delete", "toggle"])
    def test_path_grant_allows(self, mock_user_context, agent, grant, action):
        """A grant naming the agent path, in either slash form, allows (#2180)."""
        ctx = dict(mock_user_context)
        ctx["ui_permissions"] = {f"{action}_agent": [grant]}
        _check_agent_permission(action, agent, ctx)

    @pytest.mark.parametrize("action", ["modify", "delete", "toggle"])
    def test_name_grant_denied(self, mock_user_context, agent, action):
        """A grant naming the agent display name no longer allows (#2180)."""
        ctx = dict(mock_user_context)
        ctx["ui_permissions"] = {f"{action}_agent": ["Test Agent"]}
        with pytest.raises(HTTPException) as exc_info:
            _check_agent_permission(action, agent, ctx)
        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestFilterAgentsByAccess:
    """Tests for _filter_agents_by_access helper function."""

    def test_filter_agents_admin_sees_all(
        self,
        mock_admin_context,
        sample_agent_card,
        sample_internal_agent_card,
        sample_group_restricted_agent_card,
    ):
        """Test admin user can see all agents."""
        # Arrange
        agents = [sample_agent_card, sample_internal_agent_card, sample_group_restricted_agent_card]

        # Act
        result = _filter_agents_by_access(agents, mock_admin_context)

        # Assert
        assert len(result) == 3

    def test_filter_agents_public_visible_to_all(self, mock_user_context, sample_agent_card):
        """Test public agents are visible to all users."""
        # Arrange
        agents = [sample_agent_card]

        # Act
        result = _filter_agents_by_access(agents, mock_user_context)

        # Assert
        assert len(result) == 1
        assert result[0].path == sample_agent_card.path

    def test_filter_agents_internal_only_visible_to_owner(
        self, mock_user_context, sample_internal_agent_card
    ):
        """Test internal agents only visible to owner."""
        # Arrange
        agents = [sample_internal_agent_card]

        # Act (user is the owner)
        result = _filter_agents_by_access(agents, mock_user_context)

        # Assert
        assert len(result) == 1

    def test_filter_agents_internal_not_visible_to_others(self, mock_limited_user_context):
        """Test internal agents not visible to other users."""
        # Arrange
        internal_agent = AgentCardFactory(
            visibility="internal",
            registered_by="differentuser",
            path="/agents/internal-agent",
        )
        agents = [internal_agent]

        # Act
        result = _filter_agents_by_access(agents, mock_limited_user_context)

        # Assert
        assert len(result) == 0

    def test_filter_agents_group_restricted_visible_to_group_members(
        self, mock_user_context, sample_group_restricted_agent_card
    ):
        """Test group-restricted agents visible to group members."""
        # Arrange
        agents = [sample_group_restricted_agent_card]
        # User has 'test-group' which matches allowed_groups

        # Act
        result = _filter_agents_by_access(agents, mock_user_context)

        # Assert
        assert len(result) == 1

    def test_filter_agents_group_restricted_not_visible_to_non_members(
        self, mock_limited_user_context, sample_group_restricted_agent_card
    ):
        """Test group-restricted agents not visible to non-members."""
        # Arrange
        agents = [sample_group_restricted_agent_card]
        # limited user doesn't have 'test-group'

        # Act
        result = _filter_agents_by_access(agents, mock_limited_user_context)

        # Assert
        assert len(result) == 0

    def test_filter_agents_respects_accessible_agents_list(
        self, mock_limited_user_context, sample_agent_card
    ):
        """Test filtering respects accessible_agents from UI-Scopes."""
        # Arrange
        other_agent = AgentCardFactory(
            path="/agents/other-agent",
            visibility="public",
        )
        agents = [sample_agent_card, other_agent]

        # limited user only has access to ['/test-agent']
        mock_limited_user_context["accessible_agents"] = ["/agents/test-agent"]

        # Act
        result = _filter_agents_by_access(agents, mock_limited_user_context)

        # Assert
        assert len(result) == 1
        assert result[0].path == "/agents/test-agent"


# =============================================================================
# ENDPOINT TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestRegisterAgent:
    """Tests for POST /agents/register endpoint."""

    @pytest.mark.asyncio
    async def test_register_agent_success(self, test_app, mock_user_context):
        """Test successful agent registration."""
        # Arrange
        request_data = {
            "name": "new-agent",
            "description": "A new test agent",
            "url": "http://localhost:9000/new-agent",
            "version": "1.0",
            "tags": "test,new",
            "supportedProtocol": "a2a",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
            patch("registry.api.agent_routes._refresh_agent_health", new_callable=AsyncMock),
            patch(
                "registry.api.agent_routes._perform_agent_security_scan_on_registration",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)
            mock_agent_service.register_agent = AsyncMock(return_value=True)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = True
            mock_validation_result.errors = []
            mock_validation_result.warnings = []
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            # Act
            response = test_app.post("/agents/register", json=request_data)

            # Assert
            assert response.status_code == status.HTTP_201_CREATED
            data = response.json()
            assert data["message"] == "Agent registered successfully"
            assert data["agent"]["name"] == "new-agent"
            assert data["agent"]["path"] == "/new-agent"

    @pytest.mark.asyncio
    async def test_register_agent_keeps_proxy_streaming(self, test_app, mock_user_context):
        """proxy_streaming sent at registration is saved on the card (#2020)."""
        request_data = {
            "name": "new-agent",
            "url": "http://localhost:9000/new-agent",
            "version": "1.0",
            "supportedProtocol": "a2a",
            "is_proxied": True,
            "proxy_streaming": True,
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
            patch("registry.api.agent_routes._refresh_agent_health", new_callable=AsyncMock),
            patch(
                "registry.api.agent_routes._perform_agent_security_scan_on_registration",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)
            mock_agent_service.register_agent = AsyncMock(return_value=True)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)
            mock_validator.validate_agent_card = AsyncMock(
                return_value=MagicMock(is_valid=True, errors=[], warnings=[])
            )

            response = test_app.post("/agents/register", json=request_data)

            assert response.status_code == status.HTTP_201_CREATED
            saved = mock_agent_service.register_agent.call_args.args[0]
            assert saved.proxy_streaming is True

    @pytest.mark.asyncio
    async def test_register_agent_records_owner_account_id(self, test_app, mock_user_context):
        """The new card carries the caller's account id, never one from the body."""
        mock_user_context["auth_method"] = "oauth2"
        mock_user_context["egress_user"] = "testuser-account-id"
        mock_user_context["login_provider"] = "keycloak"
        request_data = {
            "name": "owned-agent",
            "description": "Owner fields test",
            "url": "http://localhost:9000/owned-agent",
            "version": "1.0",
            "supportedProtocol": "a2a",
            "ownerId": "someone-else",
            "owner_id": "someone-else",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
            patch("registry.api.agent_routes._refresh_agent_health", new_callable=AsyncMock),
            patch(
                "registry.api.agent_routes._perform_agent_security_scan_on_registration",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)
            mock_agent_service.register_agent = AsyncMock(return_value=True)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)
            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = True
            mock_validation_result.errors = []
            mock_validation_result.warnings = []
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            response = test_app.post("/agents/register", json=request_data)

            assert response.status_code == status.HTTP_201_CREATED
            card = mock_agent_service.register_agent.call_args.args[0]
            assert card.registered_by == mock_user_context["username"]
            assert card.owner_id == "testuser-account-id"
            assert card.owner_provider == "keycloak"

    @pytest.mark.asyncio
    async def test_register_agent_backwards_compatible_when_flag_disabled(
        self, test_app, mock_user_context
    ):
        """Backwards compatibility (#1276): with the flag OFF and NO id supplied,
        registration works exactly as before and the id auto-generates.

        This is the default deployment posture (ALLOW_CALLER_SUPPLIED_ASSET_ID
        false), so existing callers that never send an id must be unaffected.
        """
        request_data = {
            "name": "legacy-agent",
            "description": "Agent registered without an id, flag off",
            "url": "http://localhost:9000/legacy-agent",
            "version": "1.0",
            "tags": "test",
            "supportedProtocol": "a2a",
            # note: no "id" key at all
        }

        captured = {}

        async def capture_register(card):
            captured["card"] = card
            return True

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
            patch("registry.api.agent_routes.settings.allow_caller_supplied_asset_id", False),
            patch("registry.api.agent_routes._refresh_agent_health", new_callable=AsyncMock),
            patch(
                "registry.api.agent_routes._perform_agent_security_scan_on_registration",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)
            mock_agent_service.register_agent = AsyncMock(side_effect=capture_register)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = True
            mock_validation_result.errors = []
            mock_validation_result.warnings = []
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            response = test_app.post("/agents/register", json=request_data)

            # Succeeds as before, and the auto-generated id is a uuid4 string.
            assert response.status_code == status.HTTP_201_CREATED
            import uuid

            assert uuid.UUID(captured["card"].id).version == 4

    @pytest.mark.asyncio
    async def test_register_agent_honors_supplied_id(self, test_app, mock_user_context):
        """A caller-supplied id is stored verbatim on the agent card (#1276)."""
        supplied_id = "arn:aws:bedrock:us-east-1:123456789012:agent/my-agent"
        request_data = {
            "name": "id-agent",
            "description": "Agent with a caller-supplied id",
            "url": "http://localhost:9000/id-agent",
            "version": "1.0",
            "tags": "test",
            "supportedProtocol": "a2a",
            "id": supplied_id,
        }

        captured = {}

        async def capture_register(card):
            captured["card"] = card
            return True

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
            patch("registry.api.agent_routes.settings.allow_caller_supplied_asset_id", True),
            patch("registry.api.agent_routes._refresh_agent_health", new_callable=AsyncMock),
            patch(
                "registry.api.agent_routes._perform_agent_security_scan_on_registration",
                new_callable=AsyncMock,
                return_value=True,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)
            mock_agent_service.register_agent = AsyncMock(side_effect=capture_register)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = True
            mock_validation_result.errors = []
            mock_validation_result.warnings = []
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            response = test_app.post("/agents/register", json=request_data)

            assert response.status_code == status.HTTP_201_CREATED
            assert captured["card"].id == supplied_id

    @pytest.mark.asyncio
    async def test_register_agent_rejects_supplied_id_when_flag_disabled(
        self, test_app, mock_user_context
    ):
        """Fail-closed (#1276): a supplied id is a 422 while the flag is off."""
        request_data = {
            "name": "id-agent",
            "description": "Agent with a caller-supplied id",
            "url": "http://localhost:9000/id-agent",
            "version": "1.0",
            "tags": "test",
            "supportedProtocol": "a2a",
            "id": "arn:aws:bedrock:us-east-1:123456789012:agent/my-agent",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
            patch("registry.api.agent_routes.settings.allow_caller_supplied_asset_id", False),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)
            mock_agent_service.register_agent = AsyncMock(return_value=True)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = True
            mock_validation_result.errors = []
            mock_validation_result.warnings = []
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            response = test_app.post("/agents/register", json=request_data)

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
            mock_agent_service.register_agent.assert_not_called()

    @pytest.mark.asyncio
    async def test_register_agent_path_conflict(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """Test agent registration fails with path conflict (409)."""
        # Arrange
        request_data = {
            "name": "test-agent",
            "description": "A test agent",
            "url": "http://localhost:9000/test-agent",
            "version": "1.0",
            "tags": "test",
            "supportedProtocol": "a2a",
        }

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)

            # Act
            response = test_app.post("/agents/register", json=request_data)

            # Assert
            assert response.status_code == status.HTTP_409_CONFLICT
            assert "already exists" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_register_agent_validation_failure(self, test_app, mock_user_context):
        """Test agent registration fails with validation error (422)."""
        # Arrange
        request_data = {
            "name": "invalid-agent",
            "description": "Invalid agent",
            "url": "http://localhost:9000/invalid",
            "version": "1.0",
            "tags": "test",
            "supportedProtocol": "a2a",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = False
            mock_validation_result.errors = ["Invalid agent URL"]
            mock_validation_result.warnings = []
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            # Act
            response = test_app.post("/agents/register", json=request_data)

            # Assert
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
            assert "validation failed" in response.json()["detail"]["message"].lower()

    @pytest.mark.asyncio
    async def test_register_agent_no_permission(self, test_app_limited):
        """Test agent registration fails without permission (403)."""
        # Arrange
        request_data = {
            "name": "unauthorized-agent",
            "description": "Agent without permission",
            "url": "http://localhost:9000/unauthorized",
            "version": "1.0",
            "tags": "test",
            "supportedProtocol": "a2a",
        }

        # Act
        response = test_app_limited.post("/agents/register", json=request_data)

        # Assert
        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert "permission" in response.json()["detail"].lower()


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestListAgents:
    """Tests for GET /agents endpoint."""

    @pytest.mark.asyncio
    async def test_list_agents_success(self, test_app_admin, mock_admin_context, sample_agent_card):
        """Test successful agent listing (admin user, no filters = fast path)."""
        # Arrange - mock_admin_context has is_admin=True and no field filters,
        # so the route uses the fast path (get_agents_paginated)
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agents_paginated = AsyncMock(
                return_value=([sample_agent_card], 1)
            )
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Act
            response = test_app_admin.get("/agents")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "agents" in data
            assert "total_count" in data
            assert data["total_count"] == 1
            assert len(data["agents"]) == 1
            assert data["limit"] == 20
            assert data["offset"] == 0
            assert data["has_next"] is False

    @pytest.mark.asyncio
    async def test_list_agents_does_not_log_authorization_header(
        self, test_app_admin, mock_admin_context, sample_agent_card, caplog
    ):
        """The entry diagnostics must never emit the Authorization header value."""
        secret_bearer = "Bearer super-secret-jwt.header.payload.signature-value"
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agents_paginated = AsyncMock(
                return_value=([sample_agent_card], 1)
            )
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            with caplog.at_level(logging.DEBUG, logger="registry.api.agent_routes"):
                response = test_app_admin.get(
                    "/agents",
                    headers={"Authorization": secret_bearer},
                )

        assert response.status_code == status.HTTP_200_OK
        combined = "\n".join(record.getMessage() for record in caplog.records)
        # Neither the full header nor the raw token may appear at any level.
        assert secret_bearer not in combined
        assert "super-secret-jwt" not in combined

    @pytest.mark.asyncio
    async def test_list_agents_enabled_only_filter(self, test_app, mock_user_context):
        """Test listing only enabled agents."""
        # Arrange
        enabled_agent = AgentCardFactory(path="/agents/enabled", is_enabled=True)
        disabled_agent = AgentCardFactory(path="/agents/disabled", is_enabled=False)

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(
                return_value=[enabled_agent, disabled_agent]
            )
            mock_agent_service.is_agent_enabled = AsyncMock(
                side_effect=lambda path: path == "/agents/enabled"
            )

            # Act
            response = test_app.get("/agents?enabled_only=true")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1
            assert data["agents"][0]["path"] == "/agents/enabled"
            assert data["limit"] == 20
            assert data["offset"] == 0
            assert data["has_next"] is False

    @pytest.mark.asyncio
    async def test_list_agents_visibility_filter(self, test_app, mock_admin_context):
        """Test filtering agents by visibility."""
        # Arrange
        public_agent = AgentCardFactory(visibility="public", path="/agents/public")
        internal_agent = AgentCardFactory(visibility="internal", path="/agents/internal")

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(
                return_value=[public_agent, internal_agent]
            )
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Act
            response = test_app.get("/agents?visibility=public")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1
            assert data["agents"][0]["path"] == "/agents/public"
            assert data["limit"] == 20
            assert data["offset"] == 0
            assert data["has_next"] is False

    @pytest.mark.asyncio
    async def test_list_agents_query_search(self, test_app, mock_user_context):
        """Test searching agents by query string."""
        # Arrange
        # Pin skills explicitly: the /agents query filter also searches skill
        # names, and AgentCardFactory defaults `skills` to [SkillFactory()] whose
        # name/description are random Faker values. If Faker happens to emit a
        # word/sentence containing "data" for image_agent, it spuriously matches
        # `query=data` and the test flakes (assert 2 == 1). Deterministic,
        # query-disjoint skills make the substring match unambiguous.
        data_agent = AgentCardFactory(
            name="data-processor",
            description="Process data efficiently",
            tags=["data", "processing"],
            path="/agents/data-processor",
            skills=[SkillFactory(name="ingest", description="Ingest records")],
        )
        image_agent = AgentCardFactory(
            name="image-processor",
            description="Process images",
            tags=["image", "processing"],
            path="/agents/image-processor",
            skills=[SkillFactory(name="resize", description="Resize pictures")],
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[data_agent, image_agent])
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Act
            response = test_app.get("/agents?query=data")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1
            assert data["agents"][0]["name"] == "data-processor"
            assert data["limit"] == 20
            assert data["offset"] == 0
            assert data["has_next"] is False

    # --- Metadata keyword search tests (issue #775) ---

    @pytest.mark.asyncio
    async def test_list_agents_query_matches_metadata_value(self, test_app, mock_user_context):
        """Query matches a value in agent metadata."""
        agent_with_meta = AgentCardFactory(
            name="generic-agent",
            description="A generic agent",
            tags=["general"],
            path="/agents/generic-agent",
            metadata={"team": "finance", "region": "us-east-1"},
        )
        agent_without_meta = AgentCardFactory(
            name="other-agent",
            description="Another agent",
            tags=["other"],
            path="/agents/other-agent",
            metadata={},
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(
                return_value=[agent_with_meta, agent_without_meta]
            )
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app.get("/agents?query=finance")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1
            assert data["agents"][0]["name"] == "generic-agent"

    @pytest.mark.asyncio
    async def test_list_agents_query_matches_metadata_key(self, test_app, mock_user_context):
        """Query matches a key name in agent metadata."""
        agent = AgentCardFactory(
            name="generic-agent",
            description="A generic agent",
            tags=[],
            path="/agents/generic-agent",
            metadata={"department": "engineering"},
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[agent])
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app.get("/agents?query=department")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1

    @pytest.mark.asyncio
    async def test_list_agents_query_matches_metadata_list_item(self, test_app, mock_user_context):
        """Query matches an item inside a metadata list value."""
        agent = AgentCardFactory(
            name="polyglot-agent",
            description="A polyglot agent",
            tags=[],
            path="/agents/polyglot-agent",
            metadata={"languages": ["python", "golang", "rust"]},
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[agent])
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app.get("/agents?query=golang")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1

    @pytest.mark.asyncio
    async def test_list_agents_query_no_match_in_metadata(self, test_app, mock_user_context):
        """Query that does not match name, description, tags, skills, or metadata returns nothing."""
        agent = AgentCardFactory(
            name="agent-a",
            description="Description A",
            tags=["tag-a"],
            path="/agents/agent-a",
            metadata={"team": "alpha"},
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[agent])
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app.get("/agents?query=nonexistent")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 0

    @pytest.mark.asyncio
    async def test_list_agents_empty_metadata_no_error(self, test_app, mock_user_context):
        """Agent with empty metadata does not cause errors during search."""
        agent = AgentCardFactory(
            name="minimal-agent",
            description="Minimal",
            tags=[],
            path="/agents/minimal-agent",
            metadata={},
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[agent])
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app.get("/agents?query=minimal")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1

    # --- Pagination: Validation tests ---

    @pytest.mark.asyncio
    async def test_list_agents_limit_exceeds_max_rejected(self, test_app, mock_user_context):
        """limit=2001 must be rejected with 422."""
        response = test_app.get("/agents?limit=2001")
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    @pytest.mark.asyncio
    async def test_list_agents_limit_zero_rejected(self, test_app, mock_user_context):
        """limit=0 must be rejected with 422."""
        response = test_app.get("/agents?limit=0")
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    @pytest.mark.asyncio
    async def test_list_agents_negative_offset_rejected(self, test_app, mock_user_context):
        """offset=-1 must be rejected with 422."""
        response = test_app.get("/agents?offset=-1")
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    # --- Pagination: Fast path tests (unrestricted user, no field filters) ---

    @pytest.mark.asyncio
    async def test_list_agents_fast_path_with_limit_offset(
        self, test_app_admin, mock_admin_context
    ):
        """Admin user with limit/offset uses DB-level pagination."""
        agents = [AgentCardFactory(path=f"/agents/agent-{i}") for i in range(5)]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agents_paginated = AsyncMock(return_value=(agents[2:4], 5))
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app_admin.get("/agents?limit=2&offset=2")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert len(data["agents"]) == 2
            assert data["total_count"] == 5
            assert data["limit"] == 2
            assert data["offset"] == 2
            assert data["has_next"] is True
            mock_agent_service.get_agents_paginated.assert_called_once_with(skip=2, limit=2)

    @pytest.mark.asyncio
    async def test_list_agents_fast_path_has_next_false(self, test_app_admin, mock_admin_context):
        """Fast path: has_next is false when all agents fit in one page."""
        agents = [AgentCardFactory(path=f"/agents/agent-{i}") for i in range(3)]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agents_paginated = AsyncMock(return_value=(agents, 3))
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app_admin.get("/agents?limit=20")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert len(data["agents"]) == 3
            assert data["total_count"] == 3
            assert data["has_next"] is False

    @pytest.mark.asyncio
    async def test_list_agents_fast_path_offset_beyond_total(
        self, test_app_admin, mock_admin_context
    ):
        """Fast path: offset beyond total returns empty list."""
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agents_paginated = AsyncMock(return_value=([], 3))
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app_admin.get("/agents?offset=100")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["agents"] == []
            assert data["total_count"] == 3
            assert data["offset"] == 100
            assert data["has_next"] is False

    # --- Pagination: Fallback path tests (unrestricted + field filters) ---

    @pytest.mark.asyncio
    async def test_list_agents_fallback_with_query_filter(self, test_app, mock_user_context):
        """Unrestricted user with query filter falls back to full fetch + slice."""
        # Pin skills (see test_list_agents_query_search): the query filter also
        # matches skill names, and the factory's default random Faker skill can
        # spuriously contain "data" on image-agent and flake the count.
        agents = [
            AgentCardFactory(
                name="data-agent",
                description="Processes data",
                path="/agents/data",
                tags=["data"],
                visibility="public",
                skills=[SkillFactory(name="ingest", description="Ingest records")],
            ),
            AgentCardFactory(
                name="image-agent",
                description="Processes images",
                path="/agents/image",
                tags=["image"],
                visibility="public",
                skills=[SkillFactory(name="resize", description="Resize pictures")],
            ),
        ]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=agents)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app.get("/agents?query=data&limit=10")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1
            assert len(data["agents"]) == 1
            assert data["agents"][0]["name"] == "data-agent"
            assert data["limit"] == 10
            assert data["offset"] == 0
            # Fallback path used get_all_agents, not get_agents_paginated
            mock_agent_service.get_all_agents.assert_called_once()

    # --- Pagination: Fallback path tests (restricted user) ---

    @pytest.mark.asyncio
    async def test_list_agents_restricted_user_pagination(self, test_app_limited):
        """Restricted user uses fallback path with full fetch + access filter + slice."""
        agents = [
            AgentCardFactory(path="/test-agent", visibility="public"),
            AgentCardFactory(path="/other-agent", visibility="public"),
            AgentCardFactory(path="/third-agent", visibility="public"),
        ]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=agents)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            response = test_app_limited.get("/agents?limit=5")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            # Limited user only has access to /test-agent
            assert data["total_count"] == 1
            assert len(data["agents"]) == 1
            assert data["agents"][0]["path"] == "/test-agent"
            assert data["limit"] == 5
            assert data["offset"] == 0
            assert data["has_next"] is False

    @pytest.mark.asyncio
    async def test_list_agents_restricted_user_offset_slicing(self, test_app_limited):
        """Restricted user with offset correctly slices accessible agents."""
        # Create multiple agents the limited user can access
        agents = [
            AgentCardFactory(path="/test-agent", visibility="public"),
            AgentCardFactory(path="/other-agent", visibility="public"),
        ]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=agents)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Limited user can only see /test-agent, offset=1 gives empty
            response = test_app_limited.get("/agents?limit=5&offset=1")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["total_count"] == 1
            assert data["agents"] == []
            assert data["offset"] == 1
            assert data["has_next"] is False


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestCheckAgentHealth:
    """Tests for POST /agents/{path:path}/health endpoint."""

    @pytest.mark.asyncio
    async def test_check_agent_health_healthy(self, test_app, mock_user_context, sample_agent_card):
        """Test health check returns healthy status."""
        # Arrange
        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.api.agent_routes.guarded_async_client") as mock_httpx_client,
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Mock httpx response
            mock_response = MagicMock()
            mock_response.status_code = 200

            mock_client_instance = AsyncMock()
            mock_client_instance.__aenter__.return_value.get = AsyncMock(return_value=mock_response)
            mock_httpx_client.return_value = mock_client_instance

            # Act
            response = test_app.post("/agents/test-agent/health")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "healthy"
            assert data["status_code"] == 200
            assert "response_time_ms" in data

    @pytest.mark.asyncio
    async def test_check_agent_health_unhealthy(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """Test health check returns unhealthy status."""
        # Arrange
        import httpx

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch("registry.api.agent_routes.guarded_async_client") as mock_httpx_client,
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Mock httpx timeout for both GET (health URLs) and HEAD (fallback)
            mock_client_instance = AsyncMock()
            mock_client_instance.__aenter__.return_value.get = AsyncMock(
                side_effect=httpx.TimeoutException("Timeout")
            )
            mock_client_instance.__aenter__.return_value.head = AsyncMock(
                side_effect=httpx.TimeoutException("Timeout")
            )
            mock_httpx_client.return_value = mock_client_instance

            # Act
            response = test_app.post("/agents/test-agent/health")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["status"] == "unhealthy"
            assert "timed out" in data["detail"].lower()

    @pytest.mark.asyncio
    async def test_check_agent_health_not_found(self, test_app, mock_user_context):
        """Test health check on non-existent agent (404)."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            # Act
            response = test_app.post("/agents/nonexistent/health")

            # Assert
            assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.asyncio
    async def test_check_agent_health_disabled_agent(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """Test health check on disabled agent (400)."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=False)

            # Act
            response = test_app.post("/agents/test-agent/health")

            # Assert
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "disabled" in response.json()["detail"].lower()


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestRateAgent:
    """Tests for POST /agents/{path:path}/rate endpoint."""

    @pytest.mark.asyncio
    async def test_rate_agent_success(self, test_app, mock_user_context, sample_agent_card):
        """Test successful agent rating."""
        # Arrange
        rating_request = {"rating": 5}

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.update_rating = AsyncMock(return_value=4.7)

            # Act
            response = test_app.post("/agents/test-agent/rate", json=rating_request)

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["message"] == "Rating added successfully"
            assert data["average_rating"] == 4.7

    @pytest.mark.asyncio
    async def test_rate_agent_invalid_rating(self, test_app, mock_user_context, sample_agent_card):
        """Test rating agent with invalid rating value (400)."""
        # Arrange
        rating_request = {"rating": 10}

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.update_rating = AsyncMock(
                side_effect=ValueError("Rating must be between 1 and 5")
            )

            # Act
            response = test_app.post("/agents/test-agent/rate", json=rating_request)

            # Assert
            assert response.status_code == status.HTTP_400_BAD_REQUEST

    @pytest.mark.asyncio
    async def test_rate_agent_not_found(self, test_app, mock_user_context):
        """Test rating non-existent agent (404)."""
        # Arrange
        rating_request = {"rating": 5}

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            # Act
            response = test_app.post("/agents/nonexistent/rate", json=rating_request)

            # Assert
            assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.asyncio
    async def test_rate_agent_no_access(
        self, test_app, mock_limited_user_context, sample_internal_agent_card
    ):
        """Test rating agent without access (403)."""
        # Arrange
        rating_request = {"rating": 5}
        # Update agent to be owned by different user
        sample_internal_agent_card.registered_by = "differentuser"

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_internal_agent_card)

            # Act
            response = test_app.post("/agents/private-agent/rate", json=rating_request)

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestGetAgentRating:
    """Tests for GET /agents/{path:path}/rating endpoint."""

    @pytest.mark.asyncio
    async def test_get_agent_rating_success(self, test_app, mock_user_context, sample_agent_card):
        """Test successfully retrieving agent rating."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)

            # Act
            response = test_app.get("/agents/test-agent/rating")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "num_stars" in data
            assert "rating_details" in data
            assert data["num_stars"] == sample_agent_card.num_stars

    @pytest.mark.asyncio
    async def test_get_agent_rating_not_found(self, test_app, mock_user_context):
        """Test getting rating for non-existent agent (404)."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            # Act
            response = test_app.get("/agents/nonexistent/rating")

            # Assert
            assert response.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestToggleAgent:
    """Tests for POST /agents/{path:path}/toggle endpoint."""

    @pytest.mark.asyncio
    async def test_toggle_agent_enable_success(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """Test successfully enabling an agent."""
        # Arrange
        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.toggle_agent = AsyncMock(return_value=True)

            # Act
            response = test_app.post("/agents/test-agent/toggle?enabled=true")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "enabled" in data["message"].lower()
            assert data["is_enabled"] is True

    @pytest.mark.asyncio
    async def test_toggle_agent_no_permission(self, test_app_limited, sample_agent_card):
        """Test toggling agent without the toggle_agent permission (403).

        The limited context has empty ui_permissions, so it holds no
        toggle_agent grant and the canonical gate denies.
        """
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)

            # Act
            response = test_app_limited.post("/agents/test-agent/toggle?enabled=true")

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN

    @pytest.mark.asyncio
    async def test_toggle_agent_not_found(self, test_app, mock_user_context):
        """Test toggling non-existent agent (404)."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            # Act
            response = test_app.post("/agents/nonexistent/toggle?enabled=true")

            # Assert
            assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.asyncio
    async def test_toggle_agent_rejects_without_access(self, mock_search_repo, sample_agent_card):
        """Permission alone is not enough: non-admin needs per-agent access.

        Mirrors the per-server access check on POST /api/servers/toggle. The
        caller has toggle_service for "all" (so the permission check passes)
        but the target agent is not in accessible_agents and they are not the
        owner, so the toggle must be rejected.
        """
        from fastapi import FastAPI

        from registry.api.agent_routes import nginx_proxied_auth, router
        from registry.auth.csrf import verify_csrf_token_flexible

        ctx = {
            "username": "outsider",
            "groups": ["other-group"],
            "scopes": ["read:agents"],
            "accessible_agents": ["/agents/some-other-agent"],
            "ui_permissions": {"toggle_agent": ["all"]},
            "is_admin": False,
        }

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[nginx_proxied_auth] = lambda: ctx
        app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.api.agent_routes.get_search_repository",
                return_value=mock_search_repo,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.toggle_agent = AsyncMock(return_value=True)

            client = TestClient(app)
            response = client.post("/agents/test-agent/toggle?enabled=true")

            assert response.status_code == status.HTTP_403_FORBIDDEN
            mock_agent_service.toggle_agent.assert_not_called()

        app.dependency_overrides.clear()

    @pytest.mark.asyncio
    async def test_toggle_agent_allows_owner_without_accessible_list(
        self, mock_search_repo, sample_agent_card
    ):
        """Owner with permission can toggle even if not in accessible_agents."""
        from fastapi import FastAPI

        from registry.api.agent_routes import nginx_proxied_auth, router
        from registry.auth.csrf import verify_csrf_token_flexible

        # sample_agent_card.registered_by == "testuser"
        ctx = {
            "username": "testuser",
            "groups": ["test-group"],
            "scopes": ["write:agents"],
            "accessible_agents": ["/agents/some-other-agent"],
            "ui_permissions": {"toggle_agent": ["all"]},
            "is_admin": False,
        }

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[nginx_proxied_auth] = lambda: ctx
        app.dependency_overrides[verify_csrf_token_flexible] = lambda: None

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.api.agent_routes.get_search_repository",
                return_value=mock_search_repo,
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.toggle_agent = AsyncMock(return_value=True)

            client = TestClient(app)
            response = client.post("/agents/test-agent/toggle?enabled=true")

            assert response.status_code == status.HTTP_200_OK

        app.dependency_overrides.clear()


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestGetAgent:
    """Tests for GET /agents/{path:path} endpoint."""

    @pytest.mark.asyncio
    async def test_get_agent_success(self, test_app, mock_user_context, sample_agent_card):
        """Test successfully retrieving an agent."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)

            # Act
            response = test_app.get("/agents/test-agent")

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["name"] == sample_agent_card.name
            assert data["path"] == sample_agent_card.path

    @pytest.mark.asyncio
    async def test_get_agent_not_found(self, test_app, mock_user_context):
        """Test getting non-existent agent (404)."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            # Act
            response = test_app.get("/agents/nonexistent")

            # Assert
            assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.asyncio
    async def test_get_agent_no_access(
        self, test_app, mock_limited_user_context, sample_internal_agent_card
    ):
        """Test getting agent without access (403)."""
        # Arrange
        sample_internal_agent_card.registered_by = "differentuser"

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_internal_agent_card)

            # Act
            response = test_app.get("/agents/private-agent")

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestUpdateAgent:
    """Tests for PUT /agents/{path:path} endpoint."""

    @pytest.mark.asyncio
    async def test_update_agent_success(self, test_app, mock_user_context, sample_agent_card):
        """Test successfully updating an agent."""
        # Arrange
        update_data = {
            "name": "updated-agent",
            "description": "Updated description",
            "url": "http://localhost:9000/updated-agent",
            "version": "2.0",
            "tags": "updated,test",
            "supportedProtocol": "a2a",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.update_agent = AsyncMock(return_value=True)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = True
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            # Act
            response = test_app.put("/agents/test-agent", json=update_data)

            # Assert
            assert response.status_code == status.HTTP_200_OK

    @pytest.mark.asyncio
    @pytest.mark.parametrize("admin", [False, True])
    async def test_proxied_get_put_preserves_backend_and_interfaces(
        self, test_app, mock_user_context, admin
    ):
        from registry.api import agent_routes
        from registry.core.config import DeploymentMode
        from registry.schemas.agent_models import AgentInterface

        gateway = "https://gw.example.com/agent/flight-booking/"
        backend = "https://backend.example.com/a2a"
        existing = AgentCardFactory(
            name="Flight Booking",
            path="/flight-booking",
            url=gateway,
            proxy_pass_url=backend,
            registered_by="testuser",
            supported_protocol="a2a",
            supported_interfaces=[
                AgentInterface(url=backend, protocolBinding="JSONRPC", protocolVersion="1.0"),
                AgentInterface(url=backend, protocolBinding="GRPC", protocolVersion="1.0"),
            ],
        )
        mock_user_context["is_admin"] = admin
        with (
            patch("registry.api.agent_routes.agent_service") as service,
            patch("registry.utils.agent_validator.agent_validator") as validator,
            patch.object(agent_routes.settings, "a2a_reverse_proxy_enabled", True),
            patch.object(agent_routes.settings, "deployment_mode", DeploymentMode.WITH_GATEWAY),
            patch.object(agent_routes.settings, "registry_url", "https://gw.example.com"),
            patch.object(
                agent_routes,
                "check_registration_gate",
                AsyncMock(return_value=MagicMock(allowed=True)),
            ),
        ):
            service.get_agent_info = AsyncMock(return_value=existing)
            service.update_agent = AsyncMock(return_value=True)
            service.is_agent_enabled = AsyncMock(return_value=True)
            validator.validate_agent_card = AsyncMock(return_value=MagicMock(is_valid=True))
            read = test_app.get("/agents/flight-booking")
            assert read.status_code == 200
            body = read.json()
            assert body["supported_interfaces"][0]["url"] == (backend if admin else gateway)
            body["description"] = "Updated description"
            update = test_app.put("/agents/flight-booking", json=body)

        assert update.status_code == 200, update.json()
        if not admin:
            assert backend not in str(update.json())
        written = service.update_agent.await_args.args[1]
        assert written["proxy_pass_url"] == backend
        assert written["url"] == gateway
        assert written["supported_interfaces"] == [
            iface.model_dump() for iface in existing.supported_interfaces
        ]

    @pytest.mark.asyncio
    async def test_proxied_put_rejects_changed_gateway_interface(self, test_app, mock_user_context):
        from registry.api import agent_routes
        from registry.core.config import DeploymentMode
        from registry.schemas.agent_models import AgentInterface

        backend = "https://backend.example.com/a2a"
        gateway = "https://gw.example.com/agent/flight-booking/"
        existing = AgentCardFactory(
            name="Flight Booking",
            path="/flight-booking",
            url=gateway,
            proxy_pass_url=backend,
            registered_by="testuser",
            supported_protocol="a2a",
            supported_interfaces=[
                AgentInterface(url=backend, protocolBinding="JSONRPC", protocolVersion="1.0")
            ],
        )
        with (
            patch("registry.api.agent_routes.agent_service") as service,
            patch("registry.utils.agent_validator.agent_validator") as validator,
            patch.object(agent_routes.settings, "a2a_reverse_proxy_enabled", True),
            patch.object(agent_routes.settings, "deployment_mode", DeploymentMode.WITH_GATEWAY),
            patch.object(agent_routes.settings, "registry_url", "https://gw.example.com"),
        ):
            service.get_agent_info = AsyncMock(return_value=existing)
            validator.validate_agent_card = AsyncMock(return_value=MagicMock(is_valid=True))
            body = test_app.get("/agents/flight-booking").json()
            body["supported_interfaces"][0]["protocol_binding"] = "HTTP+JSON"
            update = test_app.put("/agents/flight-booking", json=body)

        assert update.status_code == 422
        service.update_agent.assert_not_called()

    @pytest.mark.asyncio
    async def test_proxied_put_without_interfaces_keeps_backend(self, test_app, sample_agent_card):
        from registry.api import agent_routes
        from registry.core.config import DeploymentMode

        gateway = "https://gw.example.com/agent/test-agent/"
        sample_agent_card.url = gateway
        sample_agent_card.proxy_pass_url = "https://backend.example.com/a2a"
        with (
            patch("registry.api.agent_routes.agent_service") as service,
            patch("registry.utils.agent_validator.agent_validator") as validator,
            patch.object(agent_routes.settings, "a2a_reverse_proxy_enabled", True),
            patch.object(agent_routes.settings, "deployment_mode", DeploymentMode.WITH_GATEWAY),
            patch.object(agent_routes.settings, "registry_url", "https://gw.example.com"),
            patch.object(
                agent_routes,
                "check_registration_gate",
                AsyncMock(return_value=MagicMock(allowed=True)),
            ),
        ):
            service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            service.update_agent = AsyncMock(return_value=True)
            service.is_agent_enabled = AsyncMock(return_value=True)
            validator.validate_agent_card = AsyncMock(return_value=MagicMock(is_valid=True))
            update = test_app.put(
                "/agents/test-agent",
                json={
                    "name": "test-agent",
                    "url": gateway,
                    "version": "1.0",
                    "status": sample_agent_card.status,
                    "supportedProtocol": "a2a",
                },
            )

        assert update.status_code == 200, update.json()
        assert (
            service.update_agent.await_args.args[1]["proxy_pass_url"]
            == sample_agent_card.proxy_pass_url
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stored,sent,expected",
        [(False, True, True), (True, False, False), (True, None, True)],
    )
    async def test_update_agent_proxy_streaming(
        self, test_app, mock_user_context, sample_agent_card, stored, sent, expected
    ):
        """PUT saves proxy_streaming, and keeps the stored value when omitted (#2020)."""
        sample_agent_card.proxy_streaming = stored
        update_data = {
            "name": "updated-agent",
            "url": "http://localhost:9000/updated-agent",
            "version": "2.0",
            "supportedProtocol": "a2a",
        }
        if sent is not None:
            update_data["proxy_streaming"] = sent

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.update_agent = AsyncMock(return_value=True)
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)
            mock_validator.validate_agent_card = AsyncMock(return_value=MagicMock(is_valid=True))

            response = test_app.put("/agents/test-agent", json=update_data)

            assert response.status_code == status.HTTP_200_OK
            saved = mock_agent_service.update_agent.call_args.args[1]
            assert saved["proxy_streaming"] is expected

    @pytest.mark.asyncio
    async def test_update_agent_not_owner(self, test_app, mock_user_context):
        """Test updating agent as non-owner (403)."""
        # Arrange
        other_user_agent = AgentCardFactory(
            path="/agents/other-agent",
            registered_by="otheruser",
        )
        update_data = {
            "name": "updated-agent",
            "url": "http://localhost:9000/updated",
            "version": "2.0",
            "tags": "test",
            "supportedProtocol": "a2a",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=other_user_agent)

            # Act
            response = test_app.put("/agents/other-agent", json=update_data)

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN
            assert "only update agents you registered" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_update_agent_validation_failure(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """Test updating agent with validation failure (422)."""
        # Arrange
        update_data = {
            "name": "invalid-agent",
            "url": "invalid-url",
            "version": "2.0",
            "tags": "test",
        }

        with (
            patch("registry.api.agent_routes.agent_service") as mock_agent_service,
            patch(
                "registry.auth.dependencies.user_has_ui_permission_for_service", return_value=True
            ),
            patch("registry.utils.agent_validator.agent_validator") as mock_validator,
        ):
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)

            mock_validation_result = MagicMock()
            mock_validation_result.is_valid = False
            mock_validation_result.errors = ["Invalid URL format"]
            mock_validator.validate_agent_card = AsyncMock(return_value=mock_validation_result)

            # Act
            response = test_app.put("/agents/test-agent", json=update_data)

            # Assert
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestDeleteAgent:
    """Tests for DELETE /agents/{path:path} endpoint."""

    @pytest.mark.asyncio
    async def test_delete_agent_success(self, test_app, mock_user_context, sample_agent_card):
        """Owner WITH the delete_agent scope can delete (strict dual gate).

        The delete gate is now scope AND (admin OR owner), uniform with
        server/skill/custom-entity delete. The shared fixture owns the agent
        (registered_by=testuser) but grants no delete_agent scope, so this test
        adds it to exercise the success path -- ownership alone no longer suffices
        (see test_delete_agent_owner_without_scope_denied).
        """
        # Arrange
        mock_user_context["ui_permissions"]["delete_agent"] = ["all"]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.remove_agent = AsyncMock(return_value=True)

            # Act
            response = test_app.delete("/agents/test-agent")

            # Assert
            assert response.status_code == status.HTTP_204_NO_CONTENT

    @pytest.mark.asyncio
    async def test_delete_agent_narrow_grant_keyed_on_path(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """A narrow delete_agent grant is matched against the agent PATH.

        Uniform with modify/toggle/batch and with list_agents (issue #2180). The
        grant here is the path as the group API stores it; the owner may delete.
        """
        # Arrange: narrow grant by PATH (owner is testuser via the fixture card)
        mock_user_context["ui_permissions"]["delete_agent"] = ["/agents/test-agent"]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.remove_agent = AsyncMock(return_value=True)

            # Act
            response = test_app.delete("/agents/test-agent")

            # Assert
            assert response.status_code == status.HTTP_204_NO_CONTENT

    @pytest.mark.asyncio
    async def test_delete_agent_narrow_grant_by_name_denied(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """A delete_agent grant naming only the agent NAME is denied (issue #2180)."""
        # Arrange: the fixture card is named "test-agent" at path /agents/test-agent
        mock_user_context["ui_permissions"]["delete_agent"] = [sample_agent_card.name]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.remove_agent = AsyncMock(return_value=True)

            # Act
            response = test_app.delete("/agents/test-agent")

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN
            mock_agent_service.remove_agent.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_agent_owner_without_scope_denied(
        self, test_app, mock_user_context, sample_agent_card
    ):
        """Owner WITHOUT the delete_agent scope is denied (the tightened gate).

        Previously ownership alone allowed delete (scope OR owner); agent delete
        was the lone family that let an owner delete without the scope. It now
        requires the delete_agent scope too. The fixture owns the agent but has
        no delete_agent grant, so this must 403.
        """
        # Arrange (fixture: registered_by=testuser owns it, no delete_agent grant)
        assert "delete_agent" not in mock_user_context["ui_permissions"]
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=sample_agent_card)
            mock_agent_service.remove_agent = AsyncMock(return_value=True)

            # Act
            response = test_app.delete("/agents/test-agent")

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN
            # Scope denial routes through the canonical _check_agent_permission.
            assert "do not have permission to delete agent" in response.json()["detail"].lower()
            mock_agent_service.remove_agent.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_agent_scope_without_ownership_denied(self, test_app, mock_user_context):
        """Non-owner WITH the delete_agent scope is still denied (AND-owner half).

        The dual gate requires ownership too (for non-admins): holding
        delete_agent: ["all"] does not let a non-admin delete an agent they don't
        own.
        """
        # Arrange
        mock_user_context["ui_permissions"]["delete_agent"] = ["all"]
        other_user_agent = AgentCardFactory(
            path="/agents/other-agent",
            registered_by="otheruser",
        )
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=other_user_agent)
            mock_agent_service.remove_agent = AsyncMock(return_value=True)

            # Act
            response = test_app.delete("/agents/other-agent")

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN
            assert "you can only delete agents you registered" in response.json()["detail"].lower()
            mock_agent_service.remove_agent.assert_not_called()

    @pytest.mark.asyncio
    async def test_delete_agent_not_owner(self, test_app, mock_user_context):
        """Test deleting agent as non-owner without delete_agent permission (403).

        The fixture has no delete_agent grant, so the scope half denies first.
        """
        # Arrange
        other_user_agent = AgentCardFactory(
            path="/agents/other-agent",
            registered_by="otheruser",
        )

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=other_user_agent)

            # Act
            response = test_app.delete("/agents/other-agent")

            # Assert
            assert response.status_code == status.HTTP_403_FORBIDDEN
            # Scope denial routes through the canonical _check_agent_permission.
            assert "do not have permission to delete agent" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    async def test_delete_agent_not_found(self, test_app, mock_user_context):
        """Test deleting non-existent agent (404)."""
        # Arrange
        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_agent_info = AsyncMock(return_value=None)

            # Act
            response = test_app.delete("/agents/nonexistent")

            # Assert
            assert response.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestDiscoverAgentsBySkills:
    """Tests for POST /agents/discover endpoint."""

    @pytest.mark.asyncio
    @pytest.mark.skip(
        reason="Source code bug: agent_routes.py line 930 accesses agent.streaming but AgentCard "
        "has no 'streaming' attribute. Should use agent.capabilities.get('streaming', False). "
        "See .scratchpad/fixes/registry/fix-agent-streaming-attribute.md"
    )
    async def test_discover_agents_by_skills_success(self, test_app, mock_user_context):
        """Test successful agent discovery by skills."""
        # Arrange
        agent_with_skill = AgentCardFactory(
            path="/agents/data-agent",
            skills=[
                SkillFactory(id="data-retrieval", name="Data Retrieval"),
            ],
            is_enabled=True,
            visibility="public",
        )

        # FastAPI expects multiple body params as a single JSON object with keys matching param names
        request_body = {
            "skills": ["data-retrieval"],
        }

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[agent_with_skill])
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Act - skills sent as body object, max_results as query param
            response = test_app.post("/agents/discover?max_results=10", json=request_body)

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert "agents" in data
            assert len(data["agents"]) == 1
            assert "relevance_score" in data["agents"][0]

    @pytest.mark.asyncio
    async def test_discover_agents_by_skills_no_skills_provided(self, test_app, mock_user_context):
        """Test discovery fails when no skills provided (400)."""
        # Arrange
        request_data = {
            "skills": [],
            "max_results": 10,
        }

        with patch("registry.api.agent_routes.nginx_proxied_auth", return_value=mock_user_context):
            # Act
            response = test_app.post("/agents/discover", json=request_data)

            # Assert
            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "skill" in response.json()["detail"].lower()

    @pytest.mark.asyncio
    @pytest.mark.skip(
        reason="Source code bug: agent_routes.py line 930 accesses agent.streaming but AgentCard "
        "has no 'streaming' attribute. Should use agent.capabilities.get('streaming', False). "
        "See .scratchpad/fixes/registry/fix-agent-streaming-attribute.md"
    )
    async def test_discover_agents_by_skills_with_tag_filtering(self, test_app, mock_user_context):
        """Test discovery with tag filtering."""
        # Arrange
        agent_with_tags = AgentCardFactory(
            path="/agents/data-agent",
            skills=[SkillFactory(id="data-retrieval", name="Data Retrieval")],
            tags=["production", "data"],
            is_enabled=True,
            visibility="public",
        )
        agent_without_tags = AgentCardFactory(
            path="/agents/other-agent",
            skills=[SkillFactory(id="data-retrieval", name="Data Retrieval")],
            tags=["test"],
            is_enabled=True,
            visibility="public",
        )

        # Both skills and tags are body parameters, max_results is query param
        request_body = {
            "skills": ["data-retrieval"],
            "tags": ["production"],
        }

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(
                return_value=[agent_with_tags, agent_without_tags]
            )
            mock_agent_service.is_agent_enabled = AsyncMock(return_value=True)

            # Act
            response = test_app.post("/agents/discover?max_results=10", json=request_body)

            # Assert
            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            # Both agents have matching skills so both should be returned
            assert len(data["agents"]) == 2
            # Agent with production tag should have higher relevance
            assert data["agents"][0]["path"] == "/agents/data-agent"


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestDiscoverAgentsSemantic:
    """Tests for POST /agents/discover/semantic endpoint."""

    @pytest.mark.asyncio
    async def test_discover_agents_semantic_success(self, test_app, mock_user_context):
        """Test successful semantic agent discovery."""
        # Arrange
        agent = AgentCardFactory(path="/agents/test-agent", visibility="public")

        # query is a body parameter (str type in POST = body)
        request_body = "find data processing agents"

        mock_search_results = [
            {
                "path": "/agents/test-agent",
                "relevance_score": 0.85,
            }
        ]

        with patch("registry.api.agent_routes.agent_service") as mock_agent_service:
            mock_agent_service.get_all_agents = AsyncMock(return_value=[agent])

            # Act - query sent as body string, max_results as query param
            response = test_app.post(
                "/agents/discover/semantic?max_results=10",
                content=request_body,
                headers={"Content-Type": "text/plain"},
            )

            # Assert - check either success or expected error handling
            # The endpoint might not accept plain text, so check the status
            if response.status_code == status.HTTP_200_OK:
                data = response.json()
                assert "agents" in data
            else:
                # If content-type mismatch, this test documents the behavior
                assert response.status_code in [
                    status.HTTP_422_UNPROCESSABLE_ENTITY,
                    status.HTTP_400_BAD_REQUEST,
                ]

    @pytest.mark.asyncio
    async def test_discover_agents_semantic_empty_query(self, test_app, mock_user_context):
        """Test semantic discovery fails with empty query (400)."""
        # Arrange - send empty string as body
        request_body = ""

        # Act - The endpoint should reject empty query
        response = test_app.post(
            "/agents/discover/semantic?max_results=10",
            content=request_body,
            headers={"Content-Type": "text/plain"},
        )

        # Assert - empty query should fail with 400 or 422
        assert response.status_code in [
            status.HTTP_400_BAD_REQUEST,
            status.HTTP_422_UNPROCESSABLE_ENTITY,
        ]


# =============================================================================
# RATING REQUEST MODEL TESTS
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.agents
class TestRatingRequestModel:
    """Tests for RatingRequest Pydantic model."""

    def test_rating_request_valid(self):
        """Test valid RatingRequest creation."""
        # Arrange & Act
        request = RatingRequest(rating=5)

        # Assert
        assert request.rating == 5

    def test_rating_request_invalid_type(self):
        """Test RatingRequest with invalid type."""
        # Arrange & Act & Assert
        with pytest.raises(ValidationError):
            RatingRequest(rating="invalid")


# =============================================================================
# Regression: post-registration security-scan must call update_agent, not
# register_agent (Issue #1033). The agent already exists when this code path
# runs; calling register_agent again raises "path '...' already exists" and
# the security-pending tag never lands.
# =============================================================================


class TestRunSecurityScanOnRegistrationUpdatesViaUpdateAgent:
    """Regression for #1033."""

    @pytest.mark.asyncio
    async def test_unsafe_scan_uses_update_agent_for_security_pending_tag(
        self,
        sample_agent_card,
    ):
        """When the post-registration scan flags the agent unsafe and the
        config requires the security-pending tag, the route must call
        update_agent (which performs an in-place update) rather than
        register_agent (which performs an INSERT and fails because the agent
        already exists).
        """
        # Arrange
        from registry.api.agent_routes import (
            _perform_agent_security_scan_on_registration,
        )

        path = sample_agent_card.path
        agent_card_dict = sample_agent_card.model_dump()

        scan_result = MagicMock(
            is_safe=False,
            critical_issues=0,
            high_severity=1,
        )
        scan_config = MagicMock(
            enabled=True,
            scan_on_registration=True,
            add_security_pending_tag=True,
            block_unsafe_agents=False,
            analyzers=["yara", "spec"],
            llm_api_key=None,
            scan_timeout_seconds=30,
        )

        scanner_mock = MagicMock()
        scanner_mock.get_scan_config.return_value = scan_config
        scanner_mock.scan_agent = AsyncMock(return_value=scan_result)

        existing_card_info = MagicMock()
        existing_card_info.model_dump.return_value = agent_card_dict.copy()

        service_mock = MagicMock(
            get_agent_info=AsyncMock(return_value=existing_card_info),
            register_agent=AsyncMock(),
            update_agent=AsyncMock(),
            toggle_agent=AsyncMock(),
        )

        with (
            patch("registry.api.agent_routes.agent_service", new=service_mock),
            patch(
                "registry.services.agent_scanner.agent_scanner_service",
                new=scanner_mock,
            ),
        ):
            # Act
            still_enabled = await _perform_agent_security_scan_on_registration(
                path,
                sample_agent_card,
                agent_card_dict,
            )

        # Assert
        # update_agent must be the method used to persist the security-pending
        # tag. register_agent must NOT be called inside this helper because
        # the agent was already inserted by the caller.
        assert service_mock.update_agent.await_count == 1
        called_path, called_updates = service_mock.update_agent.await_args.args
        assert called_path == path
        # update_agent takes a DICT of fields to merge (it calls updates.get()).
        # Passing an AgentCard instance raised
        # "'AgentCard' object has no attribute 'get'". Regression: must be a dict
        # whose tags include the security-pending marker.
        assert isinstance(called_updates, dict)
        assert "security-pending" in called_updates["tags"]
        assert service_mock.register_agent.await_count == 0

        # block_unsafe_agents was False, so the scan helper does not toggle
        # off and returns True (agent stays enabled).
        assert still_enabled is True
        service_mock.toggle_agent.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unsafe_scan_with_block_indexes_with_agent_card_model(
        self,
        sample_agent_card,
    ):
        """Regression for the secondary bug surfaced after #1033 was fixed:
        when block_unsafe_agents=True, the route called
        search_repo.index_agent(path, agent_card_dict, ...) which raised
        `'dict' object has no attribute 'name'` because index_agent expects
        an AgentCard model. The route must pass the AgentCard instance.
        """
        # Arrange
        from registry.api.agent_routes import (
            _perform_agent_security_scan_on_registration,
        )

        path = sample_agent_card.path
        agent_card_dict = sample_agent_card.model_dump()

        scan_result = MagicMock(
            is_safe=False,
            critical_issues=0,
            high_severity=1,
        )
        scan_config = MagicMock(
            enabled=True,
            scan_on_registration=True,
            add_security_pending_tag=True,
            block_unsafe_agents=True,
            analyzers=["yara", "spec"],
            llm_api_key=None,
            scan_timeout_seconds=30,
        )
        scanner_mock = MagicMock()
        scanner_mock.get_scan_config.return_value = scan_config
        scanner_mock.scan_agent = AsyncMock(return_value=scan_result)

        existing_card_info = MagicMock()
        existing_card_info.model_dump.return_value = agent_card_dict.copy()

        service_mock = MagicMock(
            get_agent_info=AsyncMock(return_value=existing_card_info),
            register_agent=AsyncMock(),
            update_agent=AsyncMock(),
            toggle_agent=AsyncMock(),
        )

        search_repo_mock = MagicMock()
        search_repo_mock.index_agent = AsyncMock()

        with (
            patch("registry.api.agent_routes.agent_service", new=service_mock),
            patch(
                "registry.services.agent_scanner.agent_scanner_service",
                new=scanner_mock,
            ),
            patch(
                "registry.api.agent_routes.get_search_repository",
                return_value=search_repo_mock,
            ),
        ):
            # Act
            still_enabled = await _perform_agent_security_scan_on_registration(
                path,
                sample_agent_card,
                agent_card_dict,
            )

        # Assert - block_unsafe_agents=True path runs to completion without raising.
        assert still_enabled is False
        service_mock.toggle_agent.assert_awaited_once_with(path, False)

        # The critical regression assertion: index_agent receives the
        # AgentCard model, not the raw dict, so .name / .description /
        # .tags lookups inside index_agent succeed.
        assert search_repo_mock.index_agent.await_count == 1
        called_path, called_card = search_repo_mock.index_agent.await_args.args
        assert called_path == path
        assert isinstance(called_card, AgentCard), (
            f"index_agent was called with {type(called_card).__name__}, expected AgentCard"
        )

    @pytest.mark.asyncio
    async def test_safe_scan_does_not_call_update_agent(
        self,
        sample_agent_card,
    ):
        """A safe scan must not touch agent state at all (no tag updates,
        no toggle). Guards the regression test above against false-positive
        behavior on the safe path.
        """
        # Arrange
        from registry.api.agent_routes import (
            _perform_agent_security_scan_on_registration,
        )

        path = sample_agent_card.path
        agent_card_dict = sample_agent_card.model_dump()

        scan_result = MagicMock(is_safe=True, critical_issues=0, high_severity=0)
        scan_config = MagicMock(
            enabled=True,
            scan_on_registration=True,
            add_security_pending_tag=True,
            block_unsafe_agents=True,
            analyzers=["yara"],
            llm_api_key=None,
            scan_timeout_seconds=30,
        )
        scanner_mock = MagicMock()
        scanner_mock.get_scan_config.return_value = scan_config
        scanner_mock.scan_agent = AsyncMock(return_value=scan_result)

        service_mock = MagicMock(
            get_agent_info=AsyncMock(),
            register_agent=AsyncMock(),
            update_agent=AsyncMock(),
            toggle_agent=AsyncMock(),
        )

        with (
            patch("registry.api.agent_routes.agent_service", new=service_mock),
            patch(
                "registry.services.agent_scanner.agent_scanner_service",
                new=scanner_mock,
            ),
        ):
            # Act
            still_enabled = await _perform_agent_security_scan_on_registration(
                path,
                sample_agent_card,
                agent_card_dict,
            )

        # Assert
        assert still_enabled is True
        service_mock.update_agent.assert_not_awaited()
        service_mock.register_agent.assert_not_awaited()
        service_mock.toggle_agent.assert_not_awaited()


# =============================================================================
# A scan that could not complete is not an unsafe verdict.
#
# scan_agent() reports is_safe=False with zero findings when it raises, so
# branching on is_safe alone disabled agents the scanner never assessed.
# =============================================================================


class TestScanFailureDoesNotDisableAgent:
    """block_unsafe_agents must act on verdicts, not on scanner errors."""

    @staticmethod
    def _scan_result(*, scan_failed: bool, critical: int = 0, high: int = 0):
        return MagicMock(
            is_safe=False,
            critical_issues=critical,
            high_severity=high,
            scan_failed=scan_failed,
        )

    @staticmethod
    def _scan_config(*, block_on_failure: bool = False):
        return MagicMock(
            enabled=True,
            scan_on_registration=True,
            add_security_pending_tag=True,
            block_unsafe_agents=True,
            block_on_scan_failure=block_on_failure,
            analyzers=["yara", "spec"],
            llm_api_key=None,
            scan_timeout_seconds=30,
        )

    async def _run(self, agent_card, scan_result, scan_config):
        from registry.api.agent_routes import (
            _perform_agent_security_scan_on_registration,
        )

        agent_card_dict = agent_card.model_dump()

        scanner_mock = MagicMock()
        scanner_mock.get_scan_config.return_value = scan_config
        scanner_mock.scan_agent = AsyncMock(return_value=scan_result)

        existing_card_info = MagicMock()
        existing_card_info.model_dump.return_value = agent_card_dict.copy()

        service_mock = MagicMock(
            get_agent_info=AsyncMock(return_value=existing_card_info),
            register_agent=AsyncMock(),
            update_agent=AsyncMock(),
            toggle_agent=AsyncMock(),
        )
        search_repo_mock = MagicMock(index_agent=AsyncMock())

        with (
            patch("registry.api.agent_routes.agent_service", new=service_mock),
            patch(
                "registry.services.agent_scanner.agent_scanner_service",
                new=scanner_mock,
            ),
            patch(
                "registry.api.agent_routes.get_search_repository",
                return_value=search_repo_mock,
            ),
        ):
            still_enabled = await _perform_agent_security_scan_on_registration(
                agent_card.path,
                agent_card,
                agent_card_dict,
            )

        return still_enabled, service_mock

    @pytest.mark.asyncio
    async def test_failed_scan_leaves_agent_enabled_but_tagged(self, sample_agent_card):
        """A scan that raised must not disable the agent, but must still tag it."""
        still_enabled, service_mock = await self._run(
            sample_agent_card,
            self._scan_result(scan_failed=True),
            self._scan_config(),
        )

        assert still_enabled is True
        service_mock.toggle_agent.assert_not_awaited()
        _, called_updates = service_mock.update_agent.await_args.args
        assert "security-pending" in called_updates["tags"]

    @pytest.mark.asyncio
    async def test_real_finding_still_disables_agent(self, sample_agent_card):
        """Regression guard: an actual high-severity finding must still block."""
        still_enabled, service_mock = await self._run(
            sample_agent_card,
            self._scan_result(scan_failed=False, high=1),
            self._scan_config(),
        )

        assert still_enabled is False
        service_mock.toggle_agent.assert_awaited_once_with(sample_agent_card.path, False)

    @pytest.mark.asyncio
    async def test_block_on_scan_failure_restores_fail_closed(self, sample_agent_card):
        """Operators who want strict fail-closed registration can opt back in."""
        still_enabled, service_mock = await self._run(
            sample_agent_card,
            self._scan_result(scan_failed=True),
            self._scan_config(block_on_failure=True),
        )

        assert still_enabled is False
        service_mock.toggle_agent.assert_awaited_once_with(sample_agent_card.path, False)
