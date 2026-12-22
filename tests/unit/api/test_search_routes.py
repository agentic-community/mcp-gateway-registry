"""
Unit tests for registry/api/search_routes.py

Tests all components of the semantic search API including:
- Pydantic model validation
- User access control helper functions
- Semantic search endpoint with various scenarios
- Error handling and edge cases
"""

import logging
import re
from typing import Any
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlparse

import pytest
from fastapi import HTTPException, Request
from pydantic import ValidationError

from common.config import RegistryMode
from registry.api.search_routes import (
    AgentSearchResult,
    MatchingToolResult,
    SemanticSearchRequest,
    SemanticSearchResponse,
    ServerSearchResult,
    ToolSearchResult,
    _compute_endpoint_url,
    _user_can_access_server,
    semantic_search,
)
from registry.services.visibility import user_can_access_agent as _user_can_access_agent
from tests.fixtures.factories import AgentCardFactory

logger = logging.getLogger(__name__)


# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def mock_http_request():
    """Mock HTTP request for testing."""
    mock_request = Mock(spec=Request)
    mock_request.state = Mock()
    return mock_request


@pytest.fixture
def mock_search_repo():
    """Mock search repository for testing."""
    mock = AsyncMock()
    yield mock


@pytest.fixture
def mock_server_service():
    """Mock server service for testing.

    The visibility helpers (registry.services.visibility) lazy-import
    server_service from its canonical module, while the search route
    re-imports it under registry.api.search_routes.server_service.
    Both bindings need to be patched to point at the same mock so
    the test sees consistent state regardless of which code path is
    exercised.
    """
    with (
        patch("registry.api.search_routes.server_service") as mock,
        patch("registry.services.server_service.server_service", mock),
    ):
        yield mock


@pytest.fixture
def mock_agent_service():
    """Mock agent service for testing.

    Same rationale as ``mock_server_service``: patch both the
    search_routes alias and the canonical singleton binding.
    """
    with (
        patch("registry.api.search_routes.agent_service") as mock,
        patch("registry.services.agent_service.agent_service", mock),
    ):
        yield mock


@pytest.fixture(autouse=True)
def mock_server_and_agent_service_db_calls():
    """Mock server_service and agent_service to avoid MongoDB connections in unit tests.

    This is an autouse fixture that automatically patches both services
    for ALL tests in this file to prevent slow MongoDB connection attempts.
    """

    # Mock get_server_info method to return server info based on path
    async def get_server_info(path: str, *, raise_on_error: bool = False):
        # Return mock server info for known paths
        if "currenttime" in path or "Time Server" in path:
            return {
                "path": path,
                "server_name": "Time Server",
                "description": "Time utilities",
                "tags": ["time"],
                "num_tools": 1,
            }
        elif "restricted" in path:
            return {
                "path": path,
                "server_name": "restricted",
                "description": "Restricted server",
                "tags": [],
                "num_tools": 0,
            }
        elif "mcpgw" in path:
            return {
                "path": path,
                "server_name": "mcpgw",
                "description": "MCP Gateway",
                "tags": ["gateway"],
                "num_tools": 5,
            }
        elif "weather" in path:
            return {"path": path, "server_name": "weather"}
        return None

    # Mock get_agent_info method to return agent info based on path
    async def get_agent_info(path: str, *, raise_on_error: bool = False):
        # Return mock agent card for known paths
        from tests.fixtures.factories import AgentCardFactory

        if "code-reviewer" in path:
            return AgentCardFactory(path=path, name="code-reviewer", visibility="public")
        elif "test-agent" in path:
            return AgentCardFactory(path=path, name="test-agent", visibility="public")
        elif "data-analyst" in path:
            return AgentCardFactory(path=path, name="data-analyst", visibility="public")
        return None

    # Patch the singleton method bindings at the canonical sites so
    # both the search route's direct calls and the visibility helpers'
    # lazy imports see the mocks.
    with (
        patch(
            "registry.services.server_service.server_service.get_server_info",
            new=AsyncMock(side_effect=get_server_info),
        ),
        patch(
            "registry.services.agent_service.agent_service.get_agent_info",
            new=AsyncMock(side_effect=get_agent_info),
        ),
    ):
        yield


@pytest.fixture
def admin_user_context() -> dict[str, Any]:
    """Create admin user context for testing."""
    return {
        "username": "admin",
        "is_admin": True,
        "groups": ["mcp-registry-admin"],
        "scopes": ["mcp-servers-unrestricted/read"],
        "accessible_servers": ["*"],
        "accessible_tools": {"*": {"*"}},
        "accessible_agents": ["all"],
    }


@pytest.fixture
def regular_user_context() -> dict[str, Any]:
    """Create regular user context with specific access.

    Issue #1026: tool-level filter requires `accessible_tools` to be
    populated alongside `accessible_servers`. This fixture grants the
    per-server wildcard so tests that exercise pre-#1026 behavior keep
    seeing every tool on the servers the user can access.
    """
    return {
        "username": "regular_user",
        "is_admin": False,
        "groups": ["registry-users-lob1"],
        "scopes": ["registry-users-lob1"],
        "accessible_servers": ["currenttime", "mcpgw"],
        "accessible_tools": {
            "currenttime": {"*"},
            "mcpgw": {"*"},
        },
        "accessible_agents": ["/agents/code-reviewer", "/agents/test-agent"],
    }


@pytest.fixture
def restricted_user_context() -> dict[str, Any]:
    """Create user context with no access."""
    return {
        "username": "restricted_user",
        "is_admin": False,
        "groups": [],
        "scopes": [],
        "accessible_servers": [],
        "accessible_tools": {},
        "accessible_agents": [],
    }


@pytest.fixture
def user_with_all_servers_context() -> dict[str, Any]:
    """Create user context with 'all' access to servers."""
    return {
        "username": "all_servers_user",
        "is_admin": False,
        "groups": ["registry-users"],
        "scopes": ["registry-users"],
        "accessible_servers": ["all"],
        "accessible_tools": {"*": {"*"}},
        "accessible_agents": [],
    }


@pytest.fixture
def sample_search_results() -> dict[str, list[dict[str, Any]]]:
    """Create sample search results."""
    return {
        "servers": [
            {
                "path": "/servers/currenttime",
                "server_name": "currenttime",
                "description": "Get current time in various timezones",
                "tags": ["time", "timezone"],
                "num_tools": 1,
                "is_enabled": True,
                "relevance_score": 0.95,
                "match_context": "time timezone utilities",
                "matching_tools": [
                    {
                        "tool_name": "get_current_time",
                        "description": "Get current time for timezone",
                        "relevance_score": 0.92,
                        "match_context": "current time timezone",
                    }
                ],
            },
            {
                "path": "/servers/weather",
                "server_name": "weather",
                "description": "Get weather information",
                "tags": ["weather", "forecast"],
                "num_tools": 2,
                "is_enabled": True,
                "relevance_score": 0.75,
                "match_context": "weather data",
                "matching_tools": [],
            },
        ],
        "tools": [
            {
                "server_path": "/servers/currenttime",
                "server_name": "currenttime",
                "tool_name": "get_current_time",
                "description": "Get current time for timezone",
                "relevance_score": 0.92,
                "match_context": "current time timezone",
            },
            {
                "server_path": "/servers/weather",
                "server_name": "weather",
                "tool_name": "get_forecast",
                "description": "Get weather forecast",
                "relevance_score": 0.85,
                "match_context": "weather forecast data",
            },
        ],
        "agents": [
            {
                "path": "/agents/code-reviewer",
                "relevance_score": 0.88,
                "match_context": "code review analysis",
                "agent_card": {
                    "name": "code-reviewer",
                    "description": "Review code for best practices",
                    "tags": ["code", "review"],
                    "skills": [{"name": "Code Review"}],
                    "visibility": "public",
                    "is_enabled": True,
                },
            },
            {
                "path": "/agents/test-agent",
                "relevance_score": 0.82,
                "match_context": "test automation",
                "agent_card": {
                    "name": "test-agent",
                    "description": "Test automation agent",
                    "tags": ["test", "automation"],
                    "skills": [{"name": "Test Generation"}],
                    "visibility": "public",
                    "is_enabled": True,
                },
            },
        ],
    }


# =============================================================================
# TEST: Pydantic Model Validation
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestPydanticModels:
    """Tests for Pydantic model validation."""

    def test_matching_tool_result_valid(self):
        """Test MatchingToolResult with valid data."""
        # Arrange & Act
        tool = MatchingToolResult(
            tool_name="test_tool",
            description="A test tool",
            relevance_score=0.85,
            match_context="test context",
        )

        # Assert
        assert tool.tool_name == "test_tool"
        assert tool.description == "A test tool"
        assert tool.relevance_score == 0.85
        assert tool.match_context == "test context"

    def test_matching_tool_result_defaults(self):
        """Test MatchingToolResult with default values.

        relevance_score has no default since issue #1752: every search path grades
        its tools, so a missing score means a path stopped grading and must fail
        loudly rather than report 0.0 for a tool that matched.
        """
        # Arrange & Act
        tool = MatchingToolResult(tool_name="test_tool", relevance_score=0.31)

        # Assert
        assert tool.tool_name == "test_tool"
        assert tool.description is None
        assert tool.relevance_score == 0.31
        assert tool.match_context is None

    def test_matching_tool_result_requires_a_score(self):
        """A tool with no graded score is a bug, not a zero (issue #1752)."""
        with pytest.raises(ValidationError):
            MatchingToolResult(tool_name="test_tool")

    def test_matching_tool_result_score_validation(self):
        """Test MatchingToolResult score must be between 0 and 1."""
        # Act & Assert - score too high
        with pytest.raises(ValidationError) as exc_info:
            MatchingToolResult(tool_name="test", relevance_score=1.5)
        assert "relevance_score" in str(exc_info.value)

        # Act & Assert - negative score
        with pytest.raises(ValidationError) as exc_info:
            MatchingToolResult(tool_name="test", relevance_score=-0.1)
        assert "relevance_score" in str(exc_info.value)

    def test_server_search_result_valid(self):
        """Test ServerSearchResult with valid data."""
        # Arrange & Act
        server = ServerSearchResult(
            path="/servers/test",
            server_name="test-server",
            description="Test server",
            tags=["test"],
            num_tools=5,
            is_enabled=True,
            relevance_score=0.9,
            match_context="test context",
            matching_tools=[MatchingToolResult(tool_name="tool1", relevance_score=0.8)],
        )

        # Assert
        assert server.path == "/servers/test"
        assert server.server_name == "test-server"
        assert server.num_tools == 5
        assert len(server.matching_tools) == 1

    def test_server_search_result_defaults(self):
        """Test ServerSearchResult with default values."""
        # Arrange & Act
        server = ServerSearchResult(
            path="/servers/test",
            server_name="test-server",
            relevance_score=0.9,
        )

        # Assert
        assert server.tags == []
        assert server.num_tools == 0
        assert server.is_enabled is False
        assert server.matching_tools == []

    def test_tool_search_result_valid(self):
        """Test ToolSearchResult with valid data."""
        # Arrange & Act
        tool = ToolSearchResult(
            server_path="/servers/test",
            server_name="test-server",
            tool_name="test_tool",
            description="Test tool",
            relevance_score=0.85,
            match_context="test context",
        )

        # Assert
        assert tool.server_path == "/servers/test"
        assert tool.server_name == "test-server"
        assert tool.tool_name == "test_tool"

    def test_agent_search_result_valid(self):
        """Test AgentSearchResult with valid data."""
        # Arrange & Act
        agent = AgentSearchResult(
            path="/agents/test",
            relevance_score=0.88,
            match_context="test context",
            agent_card={
                "name": "test-agent",
                "description": "Test agent",
                "tags": ["test"],
                "skills": [{"name": "skill1"}, {"name": "skill2"}],
                "trust_level": "verified",
                "visibility": "public",
                "is_enabled": True,
            },
        )

        # Assert
        assert agent.path == "/agents/test"
        assert agent.agent_card["name"] == "test-agent"
        assert len(agent.agent_card["skills"]) == 2

    def test_agent_search_result_defaults(self):
        """Test AgentSearchResult with default values."""
        # Arrange & Act
        agent = AgentSearchResult(
            path="/agents/test",
            relevance_score=0.8,
            agent_card={
                "name": "test-agent",
                "tags": [],
                "skills": [],
                "is_enabled": False,
            },
        )

        # Assert
        assert agent.agent_card["tags"] == []
        assert agent.agent_card["skills"] == []
        assert agent.agent_card["is_enabled"] is False

    def test_semantic_search_request_valid(self):
        """Test SemanticSearchRequest with valid data."""
        # Arrange & Act
        request = SemanticSearchRequest(
            query="test query",
            entity_types=["mcp_server", "tool"],
            max_results=20,
        )

        # Assert
        assert request.query == "test query"
        assert len(request.entity_types) == 2
        assert request.max_results == 20

    def test_semantic_search_request_defaults(self):
        """Test SemanticSearchRequest with default values."""
        # Arrange & Act
        request = SemanticSearchRequest(query="test query")

        # Assert
        assert request.query == "test query"
        assert request.entity_types is None
        assert request.max_results == 10

    def test_semantic_search_request_query_length_validation(self):
        """Test SemanticSearchRequest query length constraints."""
        # Act & Assert - empty query is allowed (for tag-only searches)
        req = SemanticSearchRequest(query="", tags=["production"])
        assert req.query == ""
        assert req.tags == ["production"]

        # Act & Assert - query too long
        with pytest.raises(ValidationError) as exc_info:
            SemanticSearchRequest(query="x" * 513)
        assert "query" in str(exc_info.value)

    def test_semantic_search_request_max_results_validation(self):
        """Test SemanticSearchRequest max_results constraints."""
        # Act & Assert - max_results too low
        with pytest.raises(ValidationError) as exc_info:
            SemanticSearchRequest(query="test", max_results=0)
        assert "max_results" in str(exc_info.value)

        # Act & Assert - max_results too high
        with pytest.raises(ValidationError) as exc_info:
            SemanticSearchRequest(query="test", max_results=51)
        assert "max_results" in str(exc_info.value)

    def test_semantic_search_request_entity_types_accepts_builtin_and_custom(self):
        """entity_types accepts built-in names and custom type names.

        Custom entity type names are dynamic (admin-defined), so the field is a
        list[str] rather than a fixed Literal. Restricting it would 422 any
        custom-type search and break the custom-resource tab.
        """
        # Built-in types
        builtin = SemanticSearchRequest(query="test", entity_types=["mcp_server", "skill"])
        assert builtin.entity_types == ["mcp_server", "skill"]

        # Custom type name (e.g. an admin-defined "prompt_template")
        custom = SemanticSearchRequest(query="test", entity_types=["prompt_template"])
        assert custom.entity_types == ["prompt_template"]

    def test_semantic_search_response_valid(self):
        """Test SemanticSearchResponse with valid data."""
        # Arrange & Act
        response = SemanticSearchResponse(
            query="test query",
            servers=[
                ServerSearchResult(
                    path="/servers/test",
                    server_name="test",
                    relevance_score=0.9,
                )
            ],
            tools=[],
            agents=[],
            total_servers=1,
            total_tools=0,
            total_agents=0,
        )

        # Assert
        assert response.query == "test query"
        assert len(response.servers) == 1
        assert response.total_servers == 1

    def test_semantic_search_response_defaults(self):
        """Test SemanticSearchResponse with default values."""
        # Arrange & Act
        response = SemanticSearchResponse(query="test query")

        # Assert
        assert response.servers == []
        assert response.tools == []
        assert response.agents == []
        assert response.total_servers == 0
        assert response.total_tools == 0
        assert response.total_agents == 0


# =============================================================================
# TEST: _user_can_access_server Helper Function
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestUserCanAccessServer:
    """Tests for _user_can_access_server helper function."""

    @pytest.mark.asyncio
    async def test_admin_user_can_access_any_server(self):
        """Test admin user can access any server."""
        # Arrange
        user_context = {"is_admin": True}

        # Act
        result = await _user_can_access_server("/servers/test", "test-server", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_user_with_all_accessible_servers(self):
        """Test user with 'all' in accessible_servers can access any server."""
        # Arrange
        user_context = {
            "is_admin": False,
            "accessible_servers": ["all"],
        }

        # Act
        result = await _user_can_access_server("/servers/test", "test-server", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_user_with_no_accessible_servers(self):
        """Test user with empty accessible_servers cannot access."""
        # Arrange
        user_context = {
            "is_admin": False,
            "accessible_servers": [],
        }

        # Act
        result = await _user_can_access_server("/servers/test", "test-server", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_user_with_none_accessible_servers(self):
        """Test user with None accessible_servers cannot access."""
        # Arrange
        user_context = {
            "is_admin": False,
            "accessible_servers": None,
        }

        # Act
        result = await _user_can_access_server("/servers/test", "test-server", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_user_can_access_via_server_service(self, mock_server_service):
        """Test user can access via server_service path validation."""
        # Arrange
        mock_server_service.user_can_access_server_path = AsyncMock(return_value=True)
        user_context = {
            "is_admin": False,
            "accessible_servers": ["server1"],
        }

        # Act
        result = await _user_can_access_server("/servers/server1", "server1", user_context)

        # Assert
        assert result is True
        mock_server_service.user_can_access_server_path.assert_called_once_with(
            "/servers/server1", ["server1"]
        )

    @pytest.mark.asyncio
    async def test_user_can_access_via_technical_name(self, mock_server_service):
        """Test user can access via technical name match."""
        # Arrange
        # Note: technical_name is extracted as path.strip("/") which gives
        # "servers/currenttime", not "currenttime". Need server_service to handle.
        mock_server_service.user_can_access_server_path = AsyncMock(return_value=True)
        user_context = {
            "is_admin": False,
            "accessible_servers": ["currenttime"],
        }

        # Act
        result = await _user_can_access_server("/servers/currenttime", "Time Server", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_user_can_access_via_server_name(self):
        """Test user can access via server name match."""
        # Arrange
        user_context = {
            "is_admin": False,
            "accessible_servers": ["Time Server"],
        }

        # Act
        result = await _user_can_access_server("/servers/currenttime", "Time Server", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_user_cannot_access_unlisted_server(self):
        """Test user cannot access server not in accessible list."""
        # Arrange
        user_context = {
            "is_admin": False,
            "accessible_servers": ["server1", "server2"],
        }

        # Act
        result = await _user_can_access_server("/servers/server3", "server3", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_server_service_exception_fallback_to_name_check(self, mock_server_service):
        """Test fallback to name check when server_service raises exception."""
        # Arrange
        mock_server_service.user_can_access_server_path = AsyncMock(
            side_effect=Exception("Service error")
        )
        user_context = {
            "is_admin": False,
            "accessible_servers": ["test-server"],
        }

        # Act
        result = await _user_can_access_server("/servers/test", "test-server", user_context)

        # Assert
        assert result is True


# =============================================================================
# TEST: _user_can_access_agent Helper Function
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestUserCanAccessAgent:
    """Tests for _user_can_access_agent helper function."""

    @pytest.mark.asyncio
    async def test_admin_user_can_access_any_agent(self, mock_agent_service):
        """Test admin user can access any agent."""
        # Arrange
        mock_agent = AgentCardFactory(visibility="internal")
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {"is_admin": True}

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_user_without_agent_in_accessible_list(self, mock_agent_service):
        """Test user cannot access agent not in accessible_agents list."""
        # Arrange
        user_context = {
            "is_admin": False,
            "accessible_agents": ["/agents/other"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_user_with_all_can_access_public_agent(self, mock_agent_service):
        """Test user with 'all' can access public agents."""
        # Arrange
        mock_agent = AgentCardFactory(visibility="public")
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "accessible_agents": ["all"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_agent_not_found_returns_false(self, mock_agent_service):
        """Test returns False when agent not found."""
        # Arrange
        mock_agent_service.get_agent_info = AsyncMock(return_value=None)
        user_context = {
            "is_admin": False,
            "accessible_agents": ["all"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_public_agent_accessible_to_authorized_user(self, mock_agent_service):
        """Test public agent is accessible to user in accessible list."""
        # Arrange
        mock_agent = AgentCardFactory(visibility="public")
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "accessible_agents": ["/agents/test"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_internal_agent_accessible_to_owner(self, mock_agent_service):
        """Test internal agent is accessible to owner."""
        # Arrange
        mock_agent = AgentCardFactory(visibility="internal", registered_by="testuser")
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "username": "testuser",
            "accessible_agents": ["/agents/test"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_internal_agent_not_accessible_to_others(self, mock_agent_service):
        """Test internal agent is not accessible to non-owners."""
        # Arrange
        mock_agent = AgentCardFactory(visibility="internal", registered_by="owner")
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "username": "otheruser",
            "accessible_agents": ["/agents/test"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_group_restricted_agent_accessible_to_group_member(self, mock_agent_service):
        """Test group-restricted agent is accessible to group members."""
        # Arrange
        mock_agent = AgentCardFactory(
            visibility="group-restricted",
            allowed_groups=["group1", "group2"],
        )
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "groups": ["group1", "group3"],
            "accessible_agents": ["/agents/test"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is True

    @pytest.mark.asyncio
    async def test_group_restricted_agent_not_accessible_to_non_member(self, mock_agent_service):
        """Test group-restricted agent is not accessible to non-members."""
        # Arrange
        mock_agent = AgentCardFactory(
            visibility="group-restricted",
            allowed_groups=["group1", "group2"],
        )
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "groups": ["group3"],
            "accessible_agents": ["/agents/test"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is False

    @pytest.mark.asyncio
    async def test_unknown_visibility_returns_false(self, mock_agent_service):
        """Test unknown visibility type returns False."""
        # Arrange
        # Note: AgentCard validates visibility, so we use a Mock instead
        mock_agent = Mock()
        mock_agent.visibility = "unknown"
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)
        user_context = {
            "is_admin": False,
            "accessible_agents": ["/agents/test"],
        }

        # Act
        result = await _user_can_access_agent("/agents/test", user_context)

        # Assert
        assert result is False


# =============================================================================
# TEST: semantic_search Endpoint - Success Cases
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestSemanticSearchSuccess:
    """Tests for successful semantic search endpoint operations."""

    @pytest.mark.asyncio
    async def test_search_omits_deleted_virtual_server(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        mock_search_repo.search = AsyncMock(
            return_value={
                "virtual_servers": [
                    {"path": "/virtual/gone", "server_name": "gone", "relevance_score": 0.9},
                    {"path": "/virtual/live", "server_name": "live", "relevance_score": 0.8},
                ]
            }
        )
        service = Mock()
        service.get_virtual_server = AsyncMock(side_effect=[None, Mock(tool_mappings=[])])
        with patch("registry.api.search_routes.get_virtual_server_service", return_value=service):
            response = await semantic_search(
                mock_http_request,
                SemanticSearchRequest(query="test"),
                admin_user_context,
                mock_search_repo,
            )

        assert [hit.path for hit in response.virtual_servers] == ["/virtual/live"]

    @pytest.mark.asyncio
    async def test_search_returns_unavailable_when_source_read_fails(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        mock_search_repo.search = AsyncMock(return_value={"servers": [{"path": "/gone"}]})
        with (
            patch(
                "registry.services.server_service.server_service.get_server_info",
                new=AsyncMock(side_effect=OSError("source unavailable")),
            ),
            pytest.raises(HTTPException) as exc_info,
        ):
            await semantic_search(
                mock_http_request,
                SemanticSearchRequest(query="test"),
                admin_user_context,
                mock_search_repo,
            )

        assert exc_info.value.status_code == 503

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", [RegistryMode.FULL, RegistryMode.MCP_SERVERS_ONLY])
    async def test_search_skips_unavailable_ineligible_sources(
        self, mode, monkeypatch, mock_http_request, mock_search_repo, mock_agent_service
    ):
        monkeypatch.setattr("registry.api.search_routes.settings.registry_mode", mode)
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [{"path": "/live"}, {"path": "/denied"}],
                "tools": [
                    {"server_path": "/denied", "tool_name": "denied"},
                    {"server_path": "/tool-only", "tool_name": "denied"},
                ],
                "agents": [{"path": "/agents/unavailable"}],
            }
        )

        async def get_server(path, *, raise_on_error=False):
            if path == "/live":
                return {"path": path}
            raise OSError("server source unavailable")

        mock_agent_service.get_agent_info = AsyncMock(side_effect=OSError("agent unavailable"))
        with patch("registry.services.server_service.server_service.get_server_info", get_server):
            response = await semantic_search(
                mock_http_request,
                SemanticSearchRequest(query="test"),
                {
                    "accessible_servers": ["/live", "/tool-only"],
                    "accessible_agents": ["all"] if mode == RegistryMode.MCP_SERVERS_ONLY else [],
                },
                mock_search_repo,
            )

        assert [hit.path for hit in response.servers] == ["/live"]
        assert response.tools == []
        assert response.agents == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("excluded_source", ["server", "tool", "virtual"])
    async def test_search_skips_unavailable_tag_excluded_sources(
        self, excluded_source, monkeypatch, mock_http_request, mock_search_repo, admin_user_context
    ):
        monkeypatch.setattr("registry.api.search_routes.settings.registry_mode", RegistryMode.FULL)
        results = {
            "servers": [{"path": "/live", "tags": ["Wanted"]}],
            "tools": [{"server_path": "/live", "tool_name": "visible"}],
            "virtual_servers": [],
        }
        if excluded_source == "server":
            results["servers"].insert(0, {"path": "/unavailable", "tags": ["other"]})
        elif excluded_source == "tool":
            results["tools"].insert(0, {"server_path": "/unavailable", "tool_name": "orphan"})
        else:
            results["virtual_servers"].append({"path": "/unavailable", "tags": ["other"]})
        mock_search_repo.search = AsyncMock(return_value=results)

        async def get_server(path, *, raise_on_error=False):
            if path == "/live":
                return {"path": path}
            raise OSError("server source unavailable")

        virtual_service = Mock()
        virtual_service.get_virtual_server = AsyncMock(side_effect=OSError("virtual unavailable"))
        with (
            patch("registry.services.server_service.server_service.get_server_info", get_server),
            patch(
                "registry.api.search_routes.get_virtual_server_service",
                return_value=virtual_service,
            ),
        ):
            response = await semantic_search(
                mock_http_request,
                SemanticSearchRequest(query="test #wanted"),
                admin_user_context,
                mock_search_repo,
            )

        assert [hit.path for hit in response.servers] == ["/live"]
        assert [hit.tool_name for hit in response.tools] == ["visible"]
        assert response.virtual_servers == []

    @pytest.mark.asyncio
    async def test_search_matches_live_agent_tags(
        self,
        monkeypatch,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        admin_user_context,
    ):
        monkeypatch.setattr("registry.api.search_routes.settings.registry_mode", RegistryMode.FULL)
        mock_search_repo.search = AsyncMock(
            return_value={"agents": [{"path": "/agents/live", "tags": ["old"]}]}
        )
        mock_agent_service.get_agent_info = AsyncMock(
            return_value=AgentCardFactory(path="/agents/live", name="renamed", tags=["wanted"])
        )

        response = await semantic_search(
            mock_http_request,
            SemanticSearchRequest(query="test", tags=["wanted"]),
            admin_user_context,
            mock_search_repo,
        )

        assert [hit.agent_card["name"] for hit in response.agents] == ["renamed"]

    @pytest.mark.asyncio
    async def test_semantic_search_admin_sees_all_results(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        admin_user_context,
        sample_search_results,
    ):
        """Test admin user sees all search results."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)
        mock_agent_service.get_agent_info.side_effect = lambda path: AgentCardFactory(
            path=path,
            name=path.split("/")[-1],
            visibility="public",
        )

        request = SemanticSearchRequest(query="test query", max_results=10)

        # Mock agent_service.get_agent_info to be async
        async def get_agent_side_effect(path, *, raise_on_error=False):
            return AgentCardFactory(
                path=path,
                name=path.split("/")[-1],
                visibility="public",
            )

        mock_agent_service.get_agent_info = AsyncMock(side_effect=get_agent_side_effect)

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        assert response.query == "test query"
        assert len(response.servers) == 2
        assert len(response.tools) == 2
        assert len(response.agents) == 2
        assert response.total_servers == 2
        assert response.total_tools == 2
        assert response.total_agents == 2

    @pytest.mark.asyncio
    async def test_semantic_search_filters_by_server_access(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        regular_user_context,
        sample_search_results,
    ):
        """Test search filters servers by user access."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)

        async def get_agent_side_effect(path, *, raise_on_error=False):
            return AgentCardFactory(path=path, visibility="public")

        mock_agent_service.get_agent_info = AsyncMock(side_effect=get_agent_side_effect)

        request = SemanticSearchRequest(query="test query")

        # Act
        response = await semantic_search(
            mock_http_request, request, regular_user_context, mock_search_repo
        )

        # Assert
        # User has access to "currenttime" but not "weather"
        assert len(response.servers) == 1
        assert response.servers[0].server_name == "currenttime"
        assert len(response.tools) == 1
        assert response.tools[0].server_name == "currenttime"

    @pytest.mark.asyncio
    async def test_semantic_search_filters_by_agent_access(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        regular_user_context,
        sample_search_results,
    ):
        """Test search filters agents by user access."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)

        # Create mock agents with proper model_dump method
        def create_mock_agent(path, name, visibility):
            agent = AgentCardFactory(
                path=path,
                name=name,
                visibility=visibility,
            )
            return agent

        async def get_agent_info_side_effect(path, *, raise_on_error=False):
            if path == "/agents/code-reviewer":
                return create_mock_agent(path, "code-reviewer", "public")
            elif path == "/agents/test-agent":
                return create_mock_agent(path, "test-agent", "public")
            return None

        mock_agent_service.get_agent_info = AsyncMock(side_effect=get_agent_info_side_effect)

        request = SemanticSearchRequest(query="test query")

        # Act
        response = await semantic_search(
            mock_http_request, request, regular_user_context, mock_search_repo
        )

        # Assert
        # User has access to both agents
        assert len(response.agents) == 2

    @pytest.mark.asyncio
    async def test_semantic_search_restricted_user_sees_nothing(
        self,
        mock_http_request,
        mock_search_repo,
        restricted_user_context,
        sample_search_results,
    ):
        """Test restricted user sees no results."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)

        request = SemanticSearchRequest(query="test query")

        # Act
        response = await semantic_search(
            mock_http_request, request, restricted_user_context, mock_search_repo
        )

        # Assert
        assert len(response.servers) == 0
        assert len(response.tools) == 0
        assert len(response.agents) == 0
        assert response.total_servers == 0
        assert response.total_tools == 0
        assert response.total_agents == 0

    @pytest.mark.asyncio
    async def test_semantic_search_empty_results(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        """Test search with no results."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value={"servers": [], "tools": [], "agents": []})

        request = SemanticSearchRequest(query="nonexistent")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        assert response.query == "nonexistent"
        assert len(response.servers) == 0
        assert len(response.tools) == 0
        assert len(response.agents) == 0

    @pytest.mark.asyncio
    async def test_semantic_search_with_entity_type_filter(
        self,
        mock_http_request,
        mock_search_repo,
        admin_user_context,
        sample_search_results,
    ):
        """Test search with entity type filtering."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)

        request = SemanticSearchRequest(query="test query", entity_types=["mcp_server"])

        # Act
        await semantic_search(mock_http_request, request, admin_user_context, mock_search_repo)

        # Assert
        mock_search_repo.search.assert_called_once_with(
            query="test query",
            entity_types=["mcp_server"],
            max_results=10,
            include_draft=False,
            include_deprecated=False,
            include_disabled=False,
        )

    @pytest.mark.asyncio
    async def test_semantic_search_with_custom_max_results(
        self,
        mock_http_request,
        mock_search_repo,
        admin_user_context,
        sample_search_results,
    ):
        """Test search with custom max_results."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)

        request = SemanticSearchRequest(query="test query", max_results=25)

        # Act
        await semantic_search(mock_http_request, request, admin_user_context, mock_search_repo)

        # Assert
        mock_search_repo.search.assert_called_once_with(
            query="test query",
            entity_types=None,
            max_results=25,
            include_draft=False,
            include_deprecated=False,
            include_disabled=False,
        )

    @pytest.mark.asyncio
    async def test_semantic_search_strips_query(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        """Test search strips whitespace from query."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value={"servers": [], "tools": [], "agents": []})

        request = SemanticSearchRequest(query="  test query  ")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        assert response.query == "test query"

    @pytest.mark.asyncio
    async def test_semantic_search_server_with_matching_tools(
        self,
        mock_http_request,
        mock_search_repo,
        admin_user_context,
        sample_search_results,
    ):
        """Test server result includes matching tools."""
        # Arrange
        mock_search_repo.search = AsyncMock(return_value=sample_search_results)

        request = SemanticSearchRequest(query="time")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        currenttime_server = next(s for s in response.servers if s.server_name == "currenttime")
        assert len(currenttime_server.matching_tools) == 1
        assert currenttime_server.matching_tools[0].tool_name == "get_current_time"


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestSemanticSearchBackendUrlRedaction:
    """Semantic search must not leak internal backend URLs to non-admins.

    Mirrors the redaction ``GET /servers/{path}`` enforces: in with-gateway
    mode, non-admins never receive the raw proxy_pass_url / mcp_endpoint /
    sse_endpoint. Admins and registry-only mode keep them.
    """

    @pytest.fixture
    def results_with_backend_urls(self) -> dict[str, list[dict[str, Any]]]:
        """A single accessible server result carrying internal backend URLs."""
        return {
            "servers": [
                {
                    "path": "/servers/currenttime",
                    "server_name": "currenttime",
                    "description": "Get current time",
                    "tags": ["time"],
                    "num_tools": 1,
                    "is_enabled": True,
                    "relevance_score": 0.95,
                    "match_context": "time",
                    "matching_tools": [],
                    "proxy_pass_url": "http://internal-backend:8080",
                    "mcp_endpoint": "http://internal-backend:8080/mcp",
                    "sse_endpoint": "http://internal-backend:8080/sse",
                }
            ],
            "tools": [],
            "agents": [],
        }

    @staticmethod
    def _with_gateway():
        from common.config import DeploymentMode

        return patch(
            "registry.services.visibility.settings.deployment_mode",
            DeploymentMode.WITH_GATEWAY,
        )

    @staticmethod
    def _registry_only():
        from common.config import DeploymentMode

        return patch(
            "registry.services.visibility.settings.deployment_mode",
            DeploymentMode.REGISTRY_ONLY,
        )

    @pytest.mark.asyncio
    async def test_non_admin_backend_urls_redacted(
        self,
        mock_http_request,
        mock_search_repo,
        regular_user_context,
        results_with_backend_urls,
    ):
        """A permitted non-admin sees the server but not its raw backend URLs."""
        mock_search_repo.search = AsyncMock(return_value=results_with_backend_urls)
        request = SemanticSearchRequest(query="time")

        with self._with_gateway():
            response = await semantic_search(
                mock_http_request, request, regular_user_context, mock_search_repo
            )

        assert len(response.servers) == 1
        server = response.servers[0]
        assert server.proxy_pass_url is None
        assert server.mcp_endpoint is None
        assert server.sse_endpoint is None
        # The derived endpoint_url must NOT echo the internal mcp_endpoint
        # override either (that is the Priority-1 leak): a non-admin only ever
        # gets the public gateway URL, never the internal backend host.
        assert "internal-backend" not in (server.endpoint_url or "")

    @pytest.mark.asyncio
    async def test_admin_backend_urls_present(
        self,
        mock_http_request,
        mock_search_repo,
        admin_user_context,
        results_with_backend_urls,
    ):
        """Admins still receive the raw backend URLs."""
        mock_search_repo.search = AsyncMock(return_value=results_with_backend_urls)
        request = SemanticSearchRequest(query="time")

        with self._with_gateway():
            response = await semantic_search(
                mock_http_request, request, admin_user_context, mock_search_repo
            )

        server = response.servers[0]
        assert server.proxy_pass_url == "http://internal-backend:8080"
        assert server.mcp_endpoint == "http://internal-backend:8080/mcp"
        assert server.sse_endpoint == "http://internal-backend:8080/sse"
        # Admins are not redacted, so the endpoint_url still resolves to the
        # explicit mcp_endpoint override (Priority 1).
        assert server.endpoint_url == "http://internal-backend:8080/mcp"

    @pytest.mark.asyncio
    async def test_registry_only_keeps_backend_urls_for_non_admin(
        self,
        mock_http_request,
        mock_search_repo,
        regular_user_context,
        results_with_backend_urls,
    ):
        """Registry-only mode has no gateway, so non-admins keep the URLs."""
        mock_search_repo.search = AsyncMock(return_value=results_with_backend_urls)
        request = SemanticSearchRequest(query="time")

        with self._registry_only():
            response = await semantic_search(
                mock_http_request, request, regular_user_context, mock_search_repo
            )

        server = response.servers[0]
        assert server.proxy_pass_url == "http://internal-backend:8080"
        # The derived endpoint_url is what an agent copies to connect, so it
        # must remain populated in registry-only mode (never redacted to None).
        # With an explicit mcp_endpoint override present it resolves to that;
        # this guards the "users can still find how to connect"
        # property against future changes to _compute_endpoint_url.
        assert server.endpoint_url == "http://internal-backend:8080/mcp"


class TestEndpointUrlAppendMcpPath:
    """endpoint_url follows the server's append_mcp_path.

    Root-endpoint servers set append_mcp_path=False and serve MCP at the server
    path itself; the nginx location, the per-server PRM resource and the UI's
    Connect URL all drop the /mcp suffix for them. Search must build the same
    URL, or a client that installs endpoint_url gets one that does not serve MCP.
    """

    BASE = "https://gw.example.com"

    @staticmethod
    def _with_gateway():
        from common.config import DeploymentMode

        return patch(
            "registry.api.search_routes.settings.deployment_mode",
            DeploymentMode.WITH_GATEWAY,
        )

    @pytest.mark.parametrize("redact", [False, True])
    @pytest.mark.parametrize(
        ("append_mcp_path", "expected"),
        [
            (None, "https://gw.example.com/aws-knowledge/mcp"),
            (True, "https://gw.example.com/aws-knowledge/mcp"),
            (False, "https://gw.example.com/aws-knowledge"),
        ],
    )
    def test_constructed_gateway_url(self, append_mcp_path, expected, redact):
        """The suffix is dropped only when append_mcp_path is explicitly False."""
        with self._with_gateway():
            url = _compute_endpoint_url(
                path="/aws-knowledge/",
                proxy_pass_url="https://backend.example.com/",
                mcp_endpoint=None,
                base_url=self.BASE,
                redact_backend_urls=redact,
                append_mcp_path=append_mcp_path,
            )

        assert url == expected

    def test_mcp_endpoint_override_is_unchanged(self):
        """An explicit mcp_endpoint override still wins for unredacted callers."""
        with self._with_gateway():
            url = _compute_endpoint_url(
                path="/aws-knowledge",
                proxy_pass_url=None,
                mcp_endpoint="https://backend.example.com/custom",
                base_url=self.BASE,
                append_mcp_path=False,
            )

        assert url == "https://backend.example.com/custom"

    @pytest.mark.parametrize(
        ("append_mcp_path", "expected"),
        [
            (None, "https://gw.example.com/aws-knowledge/mcp"),
            (False, "https://gw.example.com/aws-knowledge"),
        ],
    )
    def test_path_without_leading_slash(self, append_mcp_path, expected):
        """A path stored without its leading slash still yields a well-formed URL."""
        with self._with_gateway():
            url = _compute_endpoint_url(
                path="aws-knowledge",
                proxy_pass_url=None,
                mcp_endpoint=None,
                base_url=self.BASE,
                append_mcp_path=append_mcp_path,
            )

        assert url == expected

    @pytest.mark.parametrize("append_mcp_path", [None, True, False])
    def test_endpoint_url_is_served_by_nginx(self, append_mcp_path):
        """The URL search hands out is one the gateway's nginx config serves.

        Asserting the string alone let a correctly shaped URL through that nginx
        answered with a 301, so bind it to the locations nginx actually renders.
        A prefix location ending in "/" serves only URIs continuing past that
        slash; the bare path needs an exact-match location.
        """
        from registry.core.nginx_service import nginx_service

        with self._with_gateway():
            url = _compute_endpoint_url(
                path="/aws-knowledge",
                proxy_pass_url=None,
                mcp_endpoint=None,
                base_url=self.BASE,
                append_mcp_path=append_mcp_path,
            )
        blocks = nginx_service._generate_transport_location_blocks(
            "/aws-knowledge",
            {
                "proxy_pass_url": "https://backend.example.com/mcp",
                "append_mcp_path": append_mcp_path,
            },
        )
        locations = [
            (bool(exact), location.replace("{{ROOT_PATH}}", ""))
            for exact, location in re.findall(
                r"^\s*location\s+(=\s+)?(\S+)\s+\{", "\n".join(blocks), re.MULTILINE
            )
        ]

        request_path = urlparse(url).path
        assert any(
            request_path == location if exact else request_path.startswith(location)
            for exact, location in locations
        ), f"{request_path} is not served by any of {locations}"

    @pytest.fixture
    def root_endpoint_server_info(self):
        """get_server_info for a server registered with append_mcp_path=False."""

        async def get_server_info(path: str, *, raise_on_error: bool = False):
            return {"path": path, "server_name": "currenttime", "append_mcp_path": False}

        mock = AsyncMock(side_effect=get_server_info)
        with patch(
            "registry.services.server_service.server_service.get_server_info",
            new=mock,
        ):
            yield mock

    @pytest.fixture
    def gateway_request(self, mock_http_request):
        mock_http_request.headers = {"host": "gw.example.com", "x-forwarded-proto": "https"}
        return mock_http_request

    @pytest.mark.asyncio
    async def test_server_result(
        self, gateway_request, mock_search_repo, regular_user_context, root_endpoint_server_info
    ):
        """A root-endpoint server's search hit carries the bare-path URL."""
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [
                    {
                        "path": "/servers/currenttime",
                        "server_name": "currenttime",
                        "description": "Get current time",
                        "tags": [],
                        "num_tools": 1,
                        "is_enabled": True,
                        "relevance_score": 0.9,
                        "matching_tools": [],
                    }
                ],
                "tools": [],
                "agents": [],
            }
        )

        with self._with_gateway():
            response = await semantic_search(
                gateway_request,
                SemanticSearchRequest(query="time"),
                regular_user_context,
                mock_search_repo,
            )

        assert response.servers[0].endpoint_url == "https://gw.example.com/servers/currenttime"

    @pytest.mark.asyncio
    async def test_tool_result_without_its_server(
        self, gateway_request, mock_search_repo, regular_user_context, root_endpoint_server_info
    ):
        """A tool hit whose server is not in the results looks the flag up itself."""
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [
                    {
                        "server_path": "/servers/currenttime",
                        "server_name": "currenttime",
                        "tool_name": "get_time",
                        "description": "Get time",
                        "relevance_score": 0.9,
                    }
                ],
                "agents": [],
            }
        )

        with self._with_gateway():
            response = await semantic_search(
                gateway_request,
                SemanticSearchRequest(query="time"),
                regular_user_context,
                mock_search_repo,
            )

        assert response.tools[0].endpoint_url == "https://gw.example.com/servers/currenttime"

    @pytest.mark.asyncio
    async def test_tool_results_share_one_lookup_per_server(
        self, gateway_request, mock_search_repo, regular_user_context, root_endpoint_server_info
    ):
        """Several tool hits from one absent server look its flag up once."""
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [
                    {
                        "server_path": "/servers/currenttime",
                        "server_name": "currenttime",
                        "tool_name": tool_name,
                        "description": "Get time",
                        "relevance_score": 0.9,
                    }
                    for tool_name in ("get_time", "get_timezone")
                ],
                "agents": [],
            }
        )

        # The access check does its own server lookup per tool; stub it so the
        # count below is the endpoint lookup alone.
        with (
            self._with_gateway(),
            patch(
                "registry.api.search_routes._user_can_access_server",
                new=AsyncMock(return_value=True),
            ),
        ):
            response = await semantic_search(
                gateway_request,
                SemanticSearchRequest(query="time"),
                regular_user_context,
                mock_search_repo,
            )

        assert [tool.endpoint_url for tool in response.tools] == [
            "https://gw.example.com/servers/currenttime",
            "https://gw.example.com/servers/currenttime",
        ]
        assert root_endpoint_server_info.await_count == 1


# =============================================================================
# TEST: semantic_search Endpoint - Error Handling
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestSemanticSearchErrorHandling:
    """Tests for semantic search error handling."""

    @pytest.mark.asyncio
    async def test_semantic_search_value_error_returns_400(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        """Test ValueError from search service returns 400."""
        # Arrange
        mock_search_repo.search = AsyncMock(side_effect=ValueError("Invalid search parameters"))

        request = SemanticSearchRequest(query="test")

        # Act & Assert
        with pytest.raises(HTTPException) as exc_info:
            await semantic_search(mock_http_request, request, admin_user_context, mock_search_repo)

        assert exc_info.value.status_code == 400
        assert "Invalid search parameters" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_semantic_search_runtime_error_returns_503(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        """Test RuntimeError from search service returns 503."""
        # Arrange
        mock_search_repo.search = AsyncMock(side_effect=RuntimeError("Search index not available"))

        request = SemanticSearchRequest(query="test")

        # Act & Assert
        with pytest.raises(HTTPException) as exc_info:
            await semantic_search(mock_http_request, request, admin_user_context, mock_search_repo)

        assert exc_info.value.status_code == 503
        assert "temporarily unavailable" in exc_info.value.detail.lower()

    @pytest.mark.asyncio
    async def test_semantic_search_omits_hits_without_live_records(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        admin_user_context,
    ):
        """An index hit cannot stand in for a deleted registry record."""
        search_results = {
            "servers": [{"path": "/servers/missing", "server_name": "Missing"}],
            "tools": [
                {"server_path": "/servers/missing", "tool_name": "old-tool"},
                {"server_path": "/servers/tool-only-missing", "tool_name": "old-tool"},
                {"server_path": "/servers/currenttime", "tool_name": "get_current_time"},
            ],
            "agents": [
                {
                    "path": "/agents/missing",
                    "relevance_score": 0.8,
                    "agent_card": {
                        "name": "missing-agent",
                        "visibility": "public",
                    },
                }
            ],
        }
        mock_search_repo.search = AsyncMock(return_value=search_results)
        mock_agent_service.get_agent_info = AsyncMock(return_value=None)

        request = SemanticSearchRequest(query="test")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        assert response.servers == []
        assert [tool.tool_name for tool in response.tools] == ["get_current_time"]
        assert response.agents == []

    @pytest.mark.asyncio
    async def test_semantic_search_handles_agent_without_path(
        self,
        mock_http_request,
        mock_search_repo,
        admin_user_context,
    ):
        """Test search handles agent result without path."""
        # Arrange
        search_results = {
            "servers": [],
            "tools": [],
            "agents": [
                {
                    "path": "",
                    "agent_name": "no-path-agent",
                    "relevance_score": 0.8,
                }
            ],
        }
        mock_search_repo.search = AsyncMock(return_value=search_results)

        request = SemanticSearchRequest(query="test")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        # Agent should be filtered out since it has no path
        assert len(response.agents) == 0


# =============================================================================
# TEST: semantic_search Endpoint - Agent Field Extraction
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestSemanticSearchAgentFieldExtraction:
    """Tests for agent field extraction in search results."""

    @pytest.mark.asyncio
    async def test_semantic_search_extracts_agent_fields_from_card(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        admin_user_context,
    ):
        """Test agent fields are extracted from agent card."""
        # Arrange
        # Create a mock with proper model_dump method
        mock_agent = Mock()
        mock_agent.model_dump.return_value = {
            "name": "Test Agent",
            "description": "Test description",
            "tags": ["tag1", "tag2"],
            "skills": [{"name": "Skill 1"}, {"name": "Skill 2"}],
            "trust_level": "verified",
            "visibility": "public",
            "is_enabled": True,
        }
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)

        search_results = {
            "servers": [],
            "tools": [],
            "agents": [
                {
                    "path": "/agents/test",
                    "relevance_score": 0.9,
                    "match_context": "test context",
                    "agent_card": {"name": "old-name", "visibility": "public"},
                }
            ],
        }
        mock_search_repo.search = AsyncMock(return_value=search_results)

        request = SemanticSearchRequest(query="test")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        assert len(response.agents) == 1
        agent = response.agents[0]
        # Agent card data comes from the mock agent service's model_dump
        assert agent.agent_card["name"] == "Test Agent"
        assert agent.agent_card["description"] == "Test description"
        assert agent.agent_card["tags"] == ["tag1", "tag2"]
        assert agent.agent_card["skills"] == [{"name": "Skill 1"}, {"name": "Skill 2"}]
        assert agent.agent_card["trust_level"] == "verified"
        assert agent.agent_card["visibility"] == "public"
        assert agent.agent_card["is_enabled"] is True

    @pytest.mark.asyncio
    async def test_semantic_search_handles_skills_as_strings(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        admin_user_context,
    ):
        """Test agent skills are handled when they are strings."""
        # Arrange
        mock_agent = Mock()
        mock_agent.model_dump.return_value = {
            "name": "Test Agent",
            "description": "Test",
            "tags": [],
            "skills": ["Skill 1", "Skill 2"],  # Skills as strings
            "trust_level": "unverified",
            "visibility": "public",
            "is_enabled": True,
        }
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)

        search_results = {
            "servers": [],
            "tools": [],
            "agents": [
                {
                    "path": "/agents/test",
                    "relevance_score": 0.9,
                    "agent_card": {"name": "Test Agent", "visibility": "public"},
                }
            ],
        }
        mock_search_repo.search = AsyncMock(return_value=search_results)

        request = SemanticSearchRequest(query="test")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        assert len(response.agents) == 1
        assert response.agents[0].agent_card["skills"] == ["Skill 1", "Skill 2"]

    @pytest.mark.asyncio
    async def test_semantic_search_preserves_skills_structure(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        admin_user_context,
    ):
        """Test skills structure is preserved in agent_card."""
        # Arrange
        mock_agent = Mock()
        mock_agent.model_dump.return_value = {
            "name": "Test Agent",
            "description": "Test",
            "tags": [],
            "skills": [{"name": "Skill 1"}, {"name": None}, {"name": "Skill 2"}],
            "trust_level": "unverified",
            "visibility": "public",
            "is_enabled": True,
        }
        mock_agent_service.get_agent_info = AsyncMock(return_value=mock_agent)

        search_results = {
            "servers": [],
            "tools": [],
            "agents": [
                {
                    "path": "/agents/test",
                    "relevance_score": 0.9,
                    "agent_card": {"name": "Test Agent", "visibility": "public"},
                }
            ],
        }
        mock_search_repo.search = AsyncMock(return_value=search_results)

        request = SemanticSearchRequest(query="test")

        # Act
        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        # Assert
        assert len(response.agents) == 1
        # Skills structure is preserved in agent_card
        assert response.agents[0].agent_card["skills"] == [
            {"name": "Skill 1"},
            {"name": None},
            {"name": "Skill 2"},
        ]


# =============================================================================
# TEST: Integration-style Tests
# =============================================================================


@pytest.mark.unit
@pytest.mark.api
@pytest.mark.search
class TestSemanticSearchIntegration:
    """Integration-style tests for semantic search."""

    @pytest.mark.asyncio
    async def test_semantic_search_full_workflow(
        self,
        mock_http_request,
        mock_search_repo,
        mock_agent_service,
        regular_user_context,
    ):
        """Test complete search workflow with mixed results and filtering."""
        # Arrange
        search_results = {
            "servers": [
                {
                    "path": "/servers/currenttime",
                    "server_name": "currenttime",
                    "description": "Time utilities",
                    "tags": ["time"],
                    "num_tools": 1,
                    "is_enabled": True,
                    "relevance_score": 0.95,
                    "match_context": "time",
                    "matching_tools": [
                        {
                            "tool_name": "get_time",
                            "description": "Get time",
                            "relevance_score": 0.9,
                        }
                    ],
                },
                {
                    "path": "/servers/restricted",
                    "server_name": "restricted",
                    "description": "Restricted server",
                    "tags": [],
                    "num_tools": 0,
                    "is_enabled": True,
                    "relevance_score": 0.8,
                    "match_context": "restricted",
                    "matching_tools": [],
                },
            ],
            "tools": [
                {
                    "server_path": "/servers/currenttime",
                    "server_name": "currenttime",
                    "tool_name": "get_time",
                    "description": "Get time",
                    "relevance_score": 0.9,
                },
                {
                    "server_path": "/servers/restricted",
                    "server_name": "restricted",
                    "tool_name": "restricted_tool",
                    "description": "Restricted",
                    "relevance_score": 0.85,
                },
            ],
            "agents": [
                {
                    "path": "/agents/code-reviewer",
                    "relevance_score": 0.88,
                    "agent_card": {"name": "code-reviewer", "visibility": "public"},
                },
                {
                    "path": "/agents/restricted-agent",
                    "relevance_score": 0.82,
                    "agent_card": {"name": "restricted-agent", "visibility": "private"},
                },
            ],
        }
        mock_search_repo.search = AsyncMock(return_value=search_results)

        def create_mock_agent(path, name, visibility, registered_by="testuser"):
            agent = AgentCardFactory(
                path=path,
                name=name,
                visibility=visibility,
                registered_by=registered_by,
            )
            return agent

        async def get_agent_side_effect(path, *, raise_on_error=False):
            if path == "/agents/code-reviewer":
                return create_mock_agent(path, "code-reviewer", "public")
            elif path == "/agents/restricted-agent":
                return create_mock_agent(path, "restricted-agent", "private", "otheruser")
            return None

        mock_agent_service.get_agent_info = AsyncMock(side_effect=get_agent_side_effect)

        request = SemanticSearchRequest(query="test query")

        # Act
        response = await semantic_search(
            mock_http_request, request, regular_user_context, mock_search_repo
        )

        # Assert
        # User has access to "currenttime" but not "restricted"
        assert len(response.servers) == 1
        assert response.servers[0].server_name == "currenttime"

        # Tools filtered by server access
        assert len(response.tools) == 1
        assert response.tools[0].server_name == "currenttime"

        # User has access to "/agents/code-reviewer" but not private agent
        assert len(response.agents) == 1
        assert response.agents[0].agent_card["name"] == "code-reviewer"

        # Totals should match filtered results
        assert response.total_servers == 1
        assert response.total_tools == 1
        assert response.total_agents == 1


def _custom_record(
    path: str,
    name: str,
    visibility: str,
    owner: str = "",
    allowed_groups: list[str] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Build a custom-entity search hit in the shape _format_custom_result emits."""
    return {
        "entity_type": "prompt_template",
        "path": path,
        "name": name,
        "description": f"{name} description",
        "tags": tags or [],
        "visibility": visibility,
        "owner": owner,
        "allowed_groups": allowed_groups or [],
        "is_enabled": True,
        "relevance_score": 0.9,
        "match_context": f"{name} description",
    }


class TestSemanticSearchCustomEntities:
    """The custom-entity bucket must surface through the route WITH per-record
    visibility filtering — the embedding docs are not visibility-scoped at query
    time, so every hit has to pass the same public / private-owner /
    group-restricted check used by the list/single-record paths.
    """

    @pytest.fixture(autouse=True)
    def _enable_custom_entities(self):
        """The custom-result bucket is only processed when the feature flag is
        on (feature-invisible kill switch when off). These tests assert on the
        custom bucket, so enable the flag for the whole class.
        """
        with patch(
            "registry.api.search_routes.settings.custom_entity_types_enabled",
            True,
        ):
            yield

    @pytest.mark.asyncio
    async def test_admin_sees_all_custom_records(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [],
                "agents": [],
                "custom": [
                    _custom_record("/prompt_template/a", "Public", "public"),
                    _custom_record(
                        "/prompt_template/b", "Private", "private", owner="someone-else"
                    ),
                    _custom_record(
                        "/prompt_template/c",
                        "Group",
                        "group-restricted",
                        allowed_groups=["other-group"],
                    ),
                ],
            }
        )
        request = SemanticSearchRequest(query="prompt")

        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        assert len(response.custom) == 3
        assert response.total_custom == 3
        assert response.custom[0].entity_type == "prompt_template"

    @pytest.mark.asyncio
    async def test_regular_user_visibility_filter(
        self, mock_http_request, mock_search_repo, regular_user_context
    ):
        # regular_user_context: username="regular_user", groups=["registry-users-lob1"]
        # the type gate runs before per-record visibility, so grant the list
        # scope here to exercise the per-record filter (the type-gate denial is
        # covered separately below).
        regular_user_context = {
            **regular_user_context,
            "ui_permissions": {"list_prompt_template_entity": ["all"]},
        }
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [],
                "agents": [],
                "custom": [
                    _custom_record("/prompt_template/pub", "Public", "public"),
                    _custom_record(
                        "/prompt_template/mine", "Mine", "private", owner="regular_user"
                    ),
                    _custom_record(
                        "/prompt_template/theirs", "Theirs", "private", owner="someone-else"
                    ),
                    _custom_record(
                        "/prompt_template/mygroup",
                        "MyGroup",
                        "group-restricted",
                        allowed_groups=["registry-users-lob1"],
                    ),
                    _custom_record(
                        "/prompt_template/othergroup",
                        "OtherGroup",
                        "group-restricted",
                        allowed_groups=["registry-users-lob2"],
                    ),
                    _custom_record("/prompt_template/weird", "Weird", "unknown-visibility"),
                ],
            }
        )
        request = SemanticSearchRequest(query="prompt")

        response = await semantic_search(
            mock_http_request, request, regular_user_context, mock_search_repo
        )

        # public + own-private + matching-group only; not others' private,
        # other group, or unknown visibility (deny-by-default).
        visible = {c.name for c in response.custom}
        assert visible == {"Public", "Mine", "MyGroup"}
        assert response.total_custom == 3

    @pytest.mark.asyncio
    async def test_custom_records_filtered_by_required_tags(
        self, mock_http_request, mock_search_repo, admin_user_context
    ):
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [],
                "agents": [],
                "custom": [
                    _custom_record("/prompt_template/a", "Tagged", "public", tags=["nlp", "demo"]),
                    _custom_record("/prompt_template/b", "Untagged", "public", tags=["other"]),
                ],
            }
        )
        request = SemanticSearchRequest(query="prompt", tags=["nlp"])

        response = await semantic_search(
            mock_http_request, request, admin_user_context, mock_search_repo
        )

        assert {c.name for c in response.custom} == {"Tagged"}
        assert response.total_custom == 1

    @pytest.mark.asyncio
    async def test_type_gate_hides_disallowed_type_even_public(
        self, mock_http_request, mock_search_repo, regular_user_context
    ):
        """a non-admin without list_<type>_entity sees NO records of that type,
        not even public ones — the type-level gate runs before per-record
        visibility. Only the type the caller can list survives.
        """

        def _rec(entity_type: str, name: str) -> dict[str, Any]:
            r = _custom_record(f"/{entity_type}/{name}", name, "public")
            r["entity_type"] = entity_type
            return r

        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [],
                "agents": [],
                "custom": [
                    _rec("prompt_template", "AllowedPublic"),
                    _rec("secret_type", "HiddenPublic"),
                ],
            }
        )
        ctx = {
            **regular_user_context,
            "ui_permissions": {"list_prompt_template_entity": ["all"]},
        }
        request = SemanticSearchRequest(query="x")

        response = await semantic_search(mock_http_request, request, ctx, mock_search_repo)

        # secret_type is dropped by the type gate despite being public.
        assert {c.name for c in response.custom} == {"AllowedPublic"}
        assert response.total_custom == 1

    @pytest.mark.asyncio
    async def test_record_scoped_grant_surfaces_only_granted_record(
        self, mock_http_request, mock_search_repo, regular_user_context
    ):
        """A grant for ONE record path must not surface sibling PUBLIC records.

        Regression guard for the whole_type_cache short-circuit: a record-scoped
        list_<type>_entity grant is not whole-type, so each hit must be checked
        against its own path. Granting /prompt_template/a must return only "A",
        never the public "B"/"C" of the same type.
        """
        ctx = {
            **regular_user_context,
            "ui_permissions": {"list_prompt_template_entity": ["/prompt_template/a"]},
        }
        mock_search_repo.search = AsyncMock(
            return_value={
                "servers": [],
                "tools": [],
                "agents": [],
                "custom": [
                    _custom_record("/prompt_template/a", "A", "public"),
                    _custom_record("/prompt_template/b", "B", "public"),
                    _custom_record("/prompt_template/c", "C", "public"),
                ],
            }
        )
        request = SemanticSearchRequest(query="prompt")

        response = await semantic_search(mock_http_request, request, ctx, mock_search_repo)

        # Only the granted record surfaces; public siblings stay hidden.
        assert {c.name for c in response.custom} == {"A"}
        assert response.total_custom == 1
