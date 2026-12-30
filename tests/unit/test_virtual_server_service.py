"""Unit tests for virtual server service layer."""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.exceptions import (
    VirtualServerAlreadyExistsError,
    VirtualServerNotFoundError,
    VirtualServerValidationError,
)
from registry.schemas.virtual_server_models import (
    CreateVirtualServerRequest,
    ToolMapping,
    UpdateVirtualServerRequest,
    VirtualServerConfig,
)
from registry.services.rating_service import Rater
from registry.services.virtual_server_service import (
    VirtualServerService,
    _generate_path_from_name,
    _get_effective_tool_name,
    _get_unique_backends,
    _is_linked_inactive_version,
    _linked_inactive_version_mismatch,
)

# --- Unit tests for helper functions ---


class TestHelperFunctions:
    """Tests for private helper functions."""

    def test_generate_path_from_name(self):
        """Test path generation from server name."""
        assert _generate_path_from_name("Dev Essentials") == "/virtual/dev-essentials"

    def test_generate_path_special_chars(self):
        """Test path generation strips special characters."""
        assert _generate_path_from_name("My Server (v2)!") == "/virtual/my-server-v2"

    def test_generate_path_multiple_spaces(self):
        """Test path generation handles multiple spaces."""
        assert _generate_path_from_name("Dev   Essentials") == "/virtual/dev-essentials"

    def test_generate_path_empty_fallback(self):
        """Test path generation with empty name falls back."""
        assert _generate_path_from_name("!!!") == "/virtual/virtual-server"

    def test_get_effective_tool_name_with_alias(self):
        """Test effective name returns alias when set."""
        mapping = ToolMapping(
            tool_name="search",
            alias="github_search",
            backend_server_path="/github",
        )
        assert _get_effective_tool_name(mapping) == "github_search"

    def test_get_effective_tool_name_without_alias(self):
        """Test effective name returns original when no alias."""
        mapping = ToolMapping(
            tool_name="search",
            backend_server_path="/github",
        )
        assert _get_effective_tool_name(mapping) == "search"

    def test_get_unique_backends(self):
        """Test extracting unique backend paths."""
        mappings = [
            ToolMapping(tool_name="search", backend_server_path="/github"),
            ToolMapping(tool_name="issues", backend_server_path="/github"),
            ToolMapping(tool_name="tickets", backend_server_path="/jira"),
        ]
        backends = _get_unique_backends(mappings)
        assert set(backends) == {"/github", "/jira"}


# --- Unit tests for service validation ---


class TestVirtualServerServiceValidation:
    """Tests for VirtualServerService validation logic."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repositories."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_validate_unique_tool_names_no_duplicates(self, service):
        """Test validation passes with unique tool names."""
        mappings = [
            ToolMapping(tool_name="search", backend_server_path="/github"),
            ToolMapping(tool_name="tickets", backend_server_path="/jira"),
        ]
        # Should not raise
        service._validate_unique_tool_names(mappings)

    @pytest.mark.asyncio
    async def test_validate_unique_tool_names_duplicate_detected(self, service):
        """Test validation fails with duplicate tool names."""
        mappings = [
            ToolMapping(tool_name="search", backend_server_path="/github"),
            ToolMapping(tool_name="search", backend_server_path="/jira"),
        ]
        with pytest.raises(VirtualServerValidationError, match="Duplicate tool names"):
            service._validate_unique_tool_names(mappings)

    @pytest.mark.asyncio
    async def test_validate_unique_tool_names_alias_resolves_conflict(self, service):
        """Test that aliases resolve name conflicts."""
        mappings = [
            ToolMapping(tool_name="search", backend_server_path="/github"),
            ToolMapping(
                tool_name="search",
                alias="jira_search",
                backend_server_path="/jira",
            ),
        ]
        # Should not raise because alias makes names unique
        service._validate_unique_tool_names(mappings)

    @pytest.mark.asyncio
    async def test_validate_tool_mappings_missing_backend(self, service, mock_server_repo):
        """Test validation fails when backend server doesn't exist."""
        mock_server_repo.get.return_value = None

        mappings = [
            ToolMapping(tool_name="search", backend_server_path="/nonexistent"),
        ]
        with pytest.raises(VirtualServerValidationError, match="does not exist"):
            await service._validate_tool_mappings(mappings)

    @pytest.mark.asyncio
    async def test_validate_tool_mappings_missing_tool(self, service, mock_server_repo):
        """Test validation fails when tool doesn't exist in backend."""
        mock_server_repo.get.return_value = {
            "server_name": "GitHub",
            "tool_list": [
                {"name": "create_issue", "description": "Create issue"},
            ],
        }

        mappings = [
            ToolMapping(tool_name="nonexistent_tool", backend_server_path="/github"),
        ]
        with pytest.raises(VirtualServerValidationError, match="not found in backend"):
            await service._validate_tool_mappings(mappings)

    @pytest.mark.asyncio
    async def test_validate_tool_mappings_valid(self, service, mock_server_repo):
        """Test validation passes with valid tool mappings."""
        mock_server_repo.get.return_value = {
            "server_name": "GitHub",
            "tool_list": [
                {"name": "search", "description": "Search repos"},
            ],
        }

        mappings = [
            ToolMapping(tool_name="search", backend_server_path="/github"),
        ]
        # Should not raise
        await service._validate_tool_mappings(mappings)

    @pytest.mark.asyncio
    async def test_validate_tool_mappings_rejects_app_only_mcp_app_tool(
        self, service, mock_server_repo
    ):
        """A tool only its MCP App page may call cannot be mapped into a virtual server.

        A virtual server's tools/list is read by the model, and the MCP Apps spec
        hides ui_visibility=["app"] tools from the model.
        """
        mock_server_repo.get.return_value = {
            "server_name": "Budget",
            "tool_list": [
                {
                    "name": "save_budget",
                    "description": "Called by the page",
                    "ui_resource_uri": "ui://budget/view.html",
                    "ui_visibility": ["app"],
                },
            ],
        }

        mappings = [ToolMapping(tool_name="save_budget", backend_server_path="/budget")]
        with pytest.raises(VirtualServerValidationError, match="only be called by its MCP App"):
            await service._validate_tool_mappings(mappings)

    @pytest.mark.asyncio
    async def test_validate_tool_mappings_accepts_model_visible_mcp_app_tool(
        self, service, mock_server_repo
    ):
        """A page-opening tool the model may call maps like any other tool."""
        mock_server_repo.get.return_value = {
            "server_name": "Budget",
            "tool_list": [
                {
                    "name": "open_budget",
                    "description": "Open the budget",
                    "ui_resource_uri": "ui://budget/view.html",
                    "ui_visibility": ["model", "app"],
                },
            ],
        }

        mappings = [ToolMapping(tool_name="open_budget", backend_server_path="/budget")]
        await service._validate_tool_mappings(mappings)

    @pytest.mark.asyncio
    async def test_validate_tool_mappings_version_not_found(self, service, mock_server_repo):
        """Test validation fails when pinned version doesn't exist."""
        # First call: server exists
        # Second call: version doc doesn't exist
        mock_server_repo.get.side_effect = [
            {"path": "/github", "server_name": "GitHub", "tool_list": [{"name": "search"}]},
            None,
        ]

        mappings = [
            ToolMapping(
                tool_name="search",
                backend_server_path="/github",
                backend_version="v99.0.0",
            ),
        ]
        with pytest.raises(VirtualServerValidationError, match="Version"):
            await service._validate_tool_mappings(mappings)

    @pytest.mark.asyncio
    async def test_create_pinned_mapping_uses_version_tools(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A version-only tool can be mapped even when the active backend lacks it."""
        mock_server_repo.get.side_effect = [
            {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "active_only"}],
            },
            {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
                "tool_list": [{"name": "pinned_only"}],
            },
        ]
        mock_vs_repo.create.side_effect = lambda config: config
        request = CreateVirtualServerRequest(
            server_name="Pinned",
            path="/virtual/pinned",
            tool_mappings=[
                ToolMapping(
                    tool_name="pinned_only",
                    backend_server_path="/github",
                    backend_version="v2",
                )
            ],
        )

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock):
            created = await service.create_virtual_server(request, created_by="admin")

        assert created.path == "/virtual/pinned"
        assert created.tool_mappings[0].backend_version == "v2"

    @pytest.mark.asyncio
    async def test_new_inactive_version_without_tools_allows_known_mapping_on_create_and_enable(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A newly registered inactive version inherits only known base tool names."""
        docs = {
            "/github": {
                "path": "/github",
                "version": "v1",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search"}],
            },
            "/github:v2": {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
            },
        }
        mock_server_repo.get.side_effect = docs.get
        mock_vs_repo.create.side_effect = lambda config: config
        request = CreateVirtualServerRequest(
            server_name="Pinned",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github", backend_version="v2")
            ],
        )
        with (
            patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock),
            patch.object(service, "_index_for_search", new_callable=AsyncMock),
        ):
            created = await service.create_virtual_server(request, created_by="admin")
            mock_vs_repo.get.return_value = created
            mock_vs_repo.set_state.return_value = True
            enabled = await service.toggle_virtual_server(created.path, True)

        assert enabled is True
        mock_vs_repo.set_state.assert_called_once_with(created.path, True)

    @pytest.mark.asyncio
    async def test_active_version_pin_uses_current_tool_list_on_create_and_enable(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """The catalog offers the current label even though it has no inactive doc."""
        mock_server_repo.get.side_effect = {
            "/github": {
                "path": "/github",
                "version": "v2",
                "tool_list": [{"name": "search"}],
                "other_version_ids": ["/github:v1"],
            },
        }.get
        mock_vs_repo.create.side_effect = lambda config: config
        request = CreateVirtualServerRequest(
            server_name="Pinned active",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github", backend_version="v2")
            ],
        )
        with (
            patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock),
            patch.object(service, "_index_for_search", new_callable=AsyncMock),
        ):
            created = await service.create_virtual_server(request, created_by="admin")
            mock_vs_repo.get.return_value = created
            mock_vs_repo.set_state.return_value = True
            enabled = await service.toggle_virtual_server(created.path, True)

        assert enabled is True
        assert mock_server_repo.get.await_args_list[-1].args == ("/github",)
        mock_vs_repo.set_state.assert_called_once_with(created.path, True)

    @pytest.mark.asyncio
    async def test_new_inactive_version_rejects_tool_not_known_on_base(
        self, service, mock_server_repo
    ):
        """Missing version metadata is not a wildcard permission for arbitrary tools."""
        mock_server_repo.get.side_effect = [
            {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search"}],
            },
            {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
            },
        ]
        with pytest.raises(VirtualServerValidationError, match="unknown.*not found"):
            await service._validate_tool_mappings(
                [
                    ToolMapping(
                        tool_name="unknown", backend_server_path="/github", backend_version="v2"
                    )
                ]
            )

    @pytest.mark.asyncio
    async def test_explicit_version_tool_list_rejects_base_tool(self, service, mock_server_repo):
        """Once a version advertises tools, absent base-only tools cannot be pinned."""
        docs = {
            "/github": {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search"}],
            },
            "/github:v2": {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
                "tool_list": [{"name": "create_issue"}],
            },
        }
        mock_server_repo.get.side_effect = docs.get
        with pytest.raises(VirtualServerValidationError, match="search.*not found"):
            await service._validate_tool_mappings(
                [
                    ToolMapping(
                        tool_name="search", backend_server_path="/github", backend_version="v2"
                    )
                ]
            )

    @pytest.mark.asyncio
    async def test_explicit_empty_version_tool_list_rejects_base_tool(
        self, service, mock_server_repo
    ):
        """A present empty list overrides the base tool list rather than inheriting it."""
        mock_server_repo.get.side_effect = [
            {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search"}],
            },
            {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
                "tool_list": [],
            },
        ]
        with pytest.raises(VirtualServerValidationError, match="search.*not found"):
            await service._validate_tool_mappings(
                [
                    ToolMapping(
                        tool_name="search", backend_server_path="/github", backend_version="v2"
                    )
                ]
            )

    @pytest.mark.asyncio
    async def test_present_malformed_version_tool_list_does_not_fall_back(
        self, service, mock_server_repo
    ):
        """Malformed stored metadata never authorizes a base tool by omission."""
        docs = {
            "/github": {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search"}],
            },
            "/github:v2": {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
                "tool_list": None,
            },
        }
        mock_server_repo.get.side_effect = docs.get
        with pytest.raises(VirtualServerValidationError, match="Invalid tool list"):
            await service._validate_tool_mappings(
                [
                    ToolMapping(
                        tool_name="search", backend_server_path="/github", backend_version="v2"
                    )
                ]
            )

    @pytest.mark.asyncio
    async def test_unrelated_version_document_does_not_inherit_base_tools(
        self, service, mock_server_repo
    ):
        """Only a linked inactive version may use a missing-list fallback."""
        mock_server_repo.get.side_effect = [
            {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search"}],
            },
            {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "foreign",
                "active_version_id": "/elsewhere",
                "is_active": False,
            },
        ]
        with pytest.raises(VirtualServerValidationError, match="Version 'v2' not found"):
            await service._validate_tool_mappings(
                [
                    ToolMapping(
                        tool_name="search", backend_server_path="/github", backend_version="v2"
                    )
                ]
            )

    @pytest.mark.asyncio
    async def test_validate_pinned_mapping_rejects_tool_only_on_active_version(
        self, service, mock_server_repo
    ):
        """An active-version tool cannot be routed to a version lacking it."""
        mock_server_repo.get.side_effect = [
            {
                "path": "/github",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "active_only"}],
            },
            {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
                "tool_list": [{"name": "pinned_only"}],
            },
        ]

        with pytest.raises(VirtualServerValidationError, match="active_only.*not found"):
            await service._validate_tool_mappings(
                [
                    ToolMapping(
                        tool_name="active_only",
                        backend_server_path="/github",
                        backend_version="v2",
                    )
                ]
            )


# --- Unit tests for service CRUD operations ---


class TestVirtualServerServiceCRUD:
    """Tests for VirtualServerService CRUD operations."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_create_virtual_server(self, service, mock_vs_repo):
        """Test creating a virtual server."""
        request = CreateVirtualServerRequest(
            server_name="Dev Essentials",
            path="/virtual/dev-essentials",
            description="Tools for development",
        )

        created = VirtualServerConfig(
            path="/virtual/dev-essentials",
            server_name="Dev Essentials",
            description="Tools for development",
        )
        mock_vs_repo.create.return_value = created

        result = await service.create_virtual_server(request, created_by="admin")

        mock_vs_repo.create.assert_called_once()
        assert result.path == "/virtual/dev-essentials"
        assert result.server_name == "Dev Essentials"

    @pytest.mark.asyncio
    async def test_create_virtual_server_records_owner_fields(self, service, mock_vs_repo):
        """The stored config carries the creator's account id and provider."""
        request = CreateVirtualServerRequest(
            server_name="Owned Tools",
            path="/virtual/owned-tools",
        )
        mock_vs_repo.create.return_value = VirtualServerConfig(
            path="/virtual/owned-tools",
            server_name="Owned Tools",
        )

        await service.create_virtual_server(
            request,
            created_by="dana",
            owner_id="dana-account-id",
            owner_provider="keycloak",
        )

        stored = mock_vs_repo.create.call_args[0][0]
        assert stored.created_by == "dana"
        assert stored.owner_id == "dana-account-id"
        assert stored.owner_provider == "keycloak"

    @pytest.mark.asyncio
    async def test_update_virtual_server_drops_owner_fields(self, service, mock_vs_repo):
        """An update payload never carries owner fields to the repository."""
        from registry.schemas.virtual_server_models import UpdateVirtualServerRequest

        existing = VirtualServerConfig(
            path="/virtual/owned-tools",
            server_name="Owned Tools",
            created_by="dana",
            owner_id="dana-account-id",
        )
        mock_vs_repo.get.return_value = existing
        mock_vs_repo.update.return_value = existing

        await service.update_virtual_server(
            "/virtual/owned-tools",
            UpdateVirtualServerRequest(description="Edited"),
        )

        written = mock_vs_repo.update.call_args[0][1]
        assert "owner_id" not in written
        assert "owner_provider" not in written

    @pytest.mark.asyncio
    async def test_create_virtual_server_auto_generates_path(self, service, mock_vs_repo):
        """Test that path is auto-generated from name when not provided."""
        request = CreateVirtualServerRequest(
            server_name="My Cool Server",
        )

        mock_vs_repo.create.return_value = VirtualServerConfig(
            path="/virtual/my-cool-server",
            server_name="My Cool Server",
        )

        result = await service.create_virtual_server(request, created_by="admin")
        call_args = mock_vs_repo.create.call_args[0][0]
        assert call_args.path == "/virtual/my-cool-server"

    @pytest.mark.asyncio
    async def test_list_virtual_servers(self, service, mock_vs_repo):
        """Test listing virtual servers."""
        mock_vs_repo.list_all.return_value = [
            VirtualServerConfig(
                path="/virtual/dev",
                server_name="Dev",
                tool_mappings=[
                    ToolMapping(tool_name="search", backend_server_path="/github"),
                ],
            ),
        ]

        result = await service.list_virtual_servers()

        assert len(result) == 1
        assert result[0].path == "/virtual/dev"
        assert result[0].tool_count == 1
        assert result[0].backend_count == 1

    @pytest.mark.asyncio
    async def test_get_virtual_server(self, service, mock_vs_repo):
        """Test getting a single virtual server."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
        )

        result = await service.get_virtual_server("/virtual/dev")
        assert result is not None
        assert result.server_name == "Dev"

    @pytest.mark.asyncio
    async def test_get_virtual_server_not_found(self, service, mock_vs_repo):
        """Test getting a nonexistent virtual server returns None."""
        mock_vs_repo.get.return_value = None
        result = await service.get_virtual_server("/virtual/nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_delete_virtual_server(self, service, mock_vs_repo):
        """Test deleting a virtual server."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            is_enabled=False,
        )
        mock_vs_repo.delete.return_value = True

        # Delete now removes the search-index embedding first (and aborts if that
        # fails), so the search repo must report a successful removal.
        mock_search_repo = MagicMock()
        mock_search_repo.remove_entity = AsyncMock(return_value=True)

        with (
            patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock),
            patch(
                "registry.services.virtual_server_service.get_search_repository",
                return_value=mock_search_repo,
            ),
        ):
            result = await service.delete_virtual_server("/virtual/dev")

        assert result is True
        mock_vs_repo.delete.assert_called_once_with("/virtual/dev")

    @pytest.mark.asyncio
    async def test_delete_virtual_server_not_found(self, service, mock_vs_repo):
        """Test deleting a nonexistent virtual server raises error."""
        mock_vs_repo.get.return_value = None

        with pytest.raises(VirtualServerNotFoundError):
            await service.delete_virtual_server("/virtual/nonexistent")

    @pytest.mark.asyncio
    async def test_toggle_virtual_server_enable(self, service, mock_vs_repo):
        """Test enabling a virtual server."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
            ],
        )
        mock_vs_repo.set_state.return_value = True

        with (
            patch.object(service, "_validate_tool_mappings", new_callable=AsyncMock),
            patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock),
        ):
            result = await service.toggle_virtual_server("/virtual/dev", True)

        assert result is True
        mock_vs_repo.set_state.assert_called_once_with("/virtual/dev", True)

    @pytest.mark.asyncio
    async def test_toggle_enable_with_no_tools_fails(self, service, mock_vs_repo):
        """Test enabling fails when no tool mappings configured."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[],
        )

        with pytest.raises(VirtualServerValidationError, match="no tool mappings"):
            await service.toggle_virtual_server("/virtual/dev", True)

    @pytest.mark.asyncio
    async def test_toggle_virtual_server_disable(self, service, mock_vs_repo):
        """Test disabling a virtual server."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            is_enabled=True,
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
            ],
        )
        mock_vs_repo.set_state.return_value = True

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock):
            result = await service.toggle_virtual_server("/virtual/dev", False)

        assert result is True
        mock_vs_repo.set_state.assert_called_once_with("/virtual/dev", False)

    @pytest.mark.asyncio
    async def test_toggle_virtual_server_not_found(self, service, mock_vs_repo):
        """Test toggling a nonexistent virtual server raises error."""
        mock_vs_repo.get.return_value = None

        with pytest.raises(VirtualServerNotFoundError):
            await service.toggle_virtual_server("/virtual/nonexistent", True)

    @pytest.mark.asyncio
    async def test_update_virtual_server_happy_path(self, service, mock_vs_repo):
        """Test updating a virtual server with valid data."""
        existing = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            description="Old description",
        )
        mock_vs_repo.get.return_value = existing

        updated = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev Updated",
            description="New description",
        )
        mock_vs_repo.update.return_value = updated

        request = UpdateVirtualServerRequest(
            server_name="Dev Updated",
            description="New description",
        )

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock):
            result = await service.update_virtual_server("/virtual/dev", request)

        assert result is not None
        assert result.server_name == "Dev Updated"
        mock_vs_repo.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_virtual_server_not_found(self, service, mock_vs_repo):
        """Test updating a nonexistent virtual server raises error."""
        mock_vs_repo.get.return_value = None

        request = UpdateVirtualServerRequest(description="New description")

        with pytest.raises(VirtualServerNotFoundError):
            await service.update_virtual_server("/virtual/nonexistent", request)

    @pytest.mark.asyncio
    async def test_update_virtual_server_coerces_null_description(self, service, mock_vs_repo):
        """Description=None from the request must be persisted as "" (PR #932 fix).

        The frontend previously sent description=null when the field was
        cleared. Without this coercion, MongoDB stored a literal null and
        subsequent reads failed Pydantic validation, silently dropping the
        document from listings.
        """
        existing = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            description="Old description",
        )
        mock_vs_repo.get.return_value = existing
        mock_vs_repo.update.return_value = existing

        request = UpdateVirtualServerRequest(description=None)

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock):
            await service.update_virtual_server("/virtual/dev", request)

        # Verify the update dict passed to the repo has "" not None
        mock_vs_repo.update.assert_called_once()
        _call_path, call_updates = mock_vs_repo.update.call_args.args
        assert call_updates["description"] == ""

    @pytest.mark.asyncio
    async def test_update_virtual_server_with_new_tool_mappings(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Test updating tool_mappings validates backend servers."""
        existing = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
        )
        mock_vs_repo.get.return_value = existing

        mock_server_repo.get.return_value = {
            "server_name": "GitHub",
            "tool_list": [
                {"name": "search", "description": "Search repos"},
            ],
        }

        updated = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
            ],
        )
        mock_vs_repo.update.return_value = updated

        request = UpdateVirtualServerRequest(
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
            ],
        )

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock):
            result = await service.update_virtual_server("/virtual/dev", request)

        assert result is not None
        mock_server_repo.get.assert_called()

    @pytest.mark.asyncio
    async def test_create_virtual_server_duplicate_path(self, service, mock_vs_repo):
        """Test creating virtual server with duplicate path raises error."""
        mock_vs_repo.create.side_effect = VirtualServerAlreadyExistsError("/virtual/dev-essentials")

        request = CreateVirtualServerRequest(
            server_name="Dev Essentials",
            path="/virtual/dev-essentials",
        )

        with pytest.raises(VirtualServerAlreadyExistsError):
            await service.create_virtual_server(request, created_by="admin")

    @pytest.mark.asyncio
    async def test_create_virtual_server_invalid_backend(self, service, mock_server_repo):
        """Test creating virtual server with invalid backend raises validation error."""
        mock_server_repo.get.return_value = None

        request = CreateVirtualServerRequest(
            server_name="Dev Essentials",
            path="/virtual/dev-essentials",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/nonexistent"),
            ],
        )

        with pytest.raises(VirtualServerValidationError, match="does not exist"):
            await service.create_virtual_server(request, created_by="admin")


# --- Unit tests for tool resolution ---


class TestToolResolution:
    """Tests for tool resolution logic."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create service with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_resolve_tools(self, service, mock_vs_repo, mock_server_repo):
        """Test resolving tools from virtual server config."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(
                    tool_name="search",
                    alias="github_search",
                    backend_server_path="/github",
                ),
            ],
        )

        mock_server_repo.get.return_value = {
            "server_name": "GitHub",
            "tool_list": [
                {
                    "name": "search",
                    "description": "Search repos",
                    "inputSchema": {"type": "object"},
                },
            ],
        }

        tools = await service.resolve_tools("/virtual/dev", user_context={"is_admin": True})

        assert len(tools) == 1
        assert tools[0].name == "github_search"
        assert tools[0].original_name == "search"
        assert tools[0].description == "Search repos"

    @pytest.mark.asyncio
    async def test_resolve_tools_skips_app_only_mcp_app_tool(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A mapping made before a tool became app-only is not listed to the model."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/budget",
            server_name="Budget",
            tool_mappings=[
                ToolMapping(tool_name="save_budget", backend_server_path="/budget"),
                ToolMapping(tool_name="open_budget", backend_server_path="/budget"),
            ],
        )
        mock_server_repo.get.return_value = {
            "server_name": "Budget",
            "tool_list": [
                {
                    "name": "save_budget",
                    "description": "Called by the page",
                    "ui_resource_uri": "ui://budget/view.html",
                    "ui_visibility": ["app"],
                },
                {
                    "name": "open_budget",
                    "description": "Open the budget",
                    "ui_resource_uri": "ui://budget/view.html",
                    "ui_visibility": ["model", "app"],
                },
            ],
        }

        tools = await service.resolve_tools("/virtual/budget", user_context={"is_admin": True})

        assert [tool.name for tool in tools] == ["open_budget"]

    @pytest.mark.asyncio
    async def test_resolve_tools_keeps_backend_annotations_under_alias(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A renamed tool keeps its backend's annotations; invalid hints are dropped."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/travel",
            server_name="Travel",
            tool_mappings=[
                ToolMapping(
                    tool_name="cancel_booking", alias="travel_cancel", backend_server_path="/t"
                ),
                ToolMapping(tool_name="search_hotels", backend_server_path="/t"),
                ToolMapping(tool_name="ping", backend_server_path="/t"),
            ],
        )
        mock_server_repo.get.return_value = {
            "server_name": "Travel",
            "tool_list": [
                {
                    "name": "cancel_booking",
                    "annotations": {"readOnlyHint": False, "destructiveHint": True},
                },
                {"name": "search_hotels", "annotations": {"readOnlyHint": "yes"}},
                {"name": "ping"},
            ],
        }

        tools = await service.resolve_tools("/virtual/travel", user_context={"is_admin": True})

        by_name = {tool.name: tool for tool in tools}
        assert by_name["travel_cancel"].annotations == {
            "readOnlyHint": False,
            "destructiveHint": True,
        }
        assert by_name["search_hotels"].annotations is None
        assert by_name["ping"].annotations is None

    @pytest.mark.asyncio
    async def test_resolve_tools_with_description_override(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Test that description_override replaces original description."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(
                    tool_name="search",
                    backend_server_path="/github",
                    description_override="Custom description",
                ),
            ],
        )

        mock_server_repo.get.return_value = {
            "server_name": "GitHub",
            "tool_list": [
                {
                    "name": "search",
                    "description": "Original description",
                    "inputSchema": {},
                },
            ],
        }

        tools = await service.resolve_tools("/virtual/dev", user_context={"is_admin": True})

        assert len(tools) == 1
        assert tools[0].description == "Custom description"

    @pytest.mark.asyncio
    async def test_resolve_pinned_new_version_uses_linked_base_metadata_with_access_checks(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Discovery of an unscanned pinned version uses linked base metadata, not broad access."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/pinned",
            server_name="Pinned",
            tool_mappings=[
                ToolMapping(
                    tool_name="search",
                    alias="repo_search",
                    backend_server_path="/github",
                    backend_version="v2",
                )
            ],
        )
        docs = {
            "/github": {
                "path": "/github",
                "server_name": "GitHub",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [
                    {
                        "name": "search",
                        "description": "Search repos",
                        "inputSchema": {"type": "object"},
                    }
                ],
            },
            "/github:v2": {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
            },
        }
        mock_server_repo.get.side_effect = docs.get
        mock_server_repo.get_blocked_tools.return_value = {"search"}
        context = {
            "is_admin": False,
            "accessible_servers": ["/github"],
            "accessible_tools": {"/github": {"search"}},
            "scopes": [],
        }

        found = await service.resolve_tools("/virtual/pinned", user_context=context)
        assert found == []
        mock_server_repo.get_blocked_tools.return_value = set()
        found = await service.resolve_tools("/virtual/pinned", user_context=context)
        assert [(tool.name, tool.description, tool.backend_version) for tool in found] == [
            ("repo_search", "Search repos", "v2")
        ]
        context["accessible_tools"] = {}
        denied = await service.resolve_tools("/virtual/pinned", user_context=context)
        assert denied == []
        mock_server_repo.get_blocked_tools.assert_called_with("/github")

    @pytest.mark.asyncio
    async def test_resolve_pinned_explicit_tool_list_does_not_inherit_base(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Explicit pinned metadata excluding a base tool hides that tool."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/pinned",
            server_name="Pinned",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github", backend_version="v2")
            ],
        )
        mock_server_repo.get.return_value = {
            "path": "/github:v2",
            "server_name": "GitHub",
            "tool_list": [],
        }
        assert await service.resolve_tools("/virtual/pinned", user_context={"is_admin": True}) == []

    @pytest.mark.asyncio
    async def test_version_id_path_uses_active_server_grant_and_block(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """REST virtual discovery must agree with Lua's active backend block key."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/pinned",
            server_name="Pinned",
            tool_mappings=[ToolMapping(tool_name="search", backend_server_path="/github:v1")],
        )
        docs = {
            "/github": {
                "path": "/github",
                "server_name": "GitHub",
                "version_group": "github",
                "other_version_ids": ["/github:v1"],
                "tool_list": [{"name": "search", "description": "Active"}],
            },
            "/github:v1": {
                "path": "/github:v1",
                "server_name": "GitHub",
                "version": "v1",
                "version_group": "github",
                "active_version_id": "/github",
                "is_active": False,
                "tool_list": [{"name": "search", "description": "Pinned"}],
            },
        }
        mock_server_repo.get.side_effect = docs.get
        mock_server_repo.get_blocked_tools.side_effect = lambda path: (
            {"search"} if path == "/github" else set()
        )
        context = {
            "is_admin": False,
            "accessible_servers": ["/github"],
            "accessible_tools": {"/github": {"search"}},
            "scopes": [],
        }

        assert await service.resolve_tools("/virtual/pinned", user_context=context) == []
        mock_server_repo.get_blocked_tools.assert_awaited_once_with("/github")
        mock_server_repo.get_blocked_tools.side_effect = lambda path: set()
        visible = await service.resolve_tools("/virtual/pinned", user_context=context)
        assert [(tool.name, tool.description) for tool in visible] == [("search", "Pinned")]

        mock_vs_repo.get.return_value.tool_mappings = [
            ToolMapping(tool_name="search", backend_server_path="/github:v1", backend_version="v1")
        ]
        mock_server_repo.get_blocked_tools.side_effect = lambda path: (
            {"search"} if path == "/github" else set()
        )
        assert await service.resolve_tools("/virtual/pinned", user_context=context) == []
        mock_server_repo.get_blocked_tools.assert_awaited_with("/github")

    @pytest.mark.asyncio
    async def test_resolve_pinned_unrelated_version_without_tools_stays_hidden(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A forged or stale version document cannot borrow another server's metadata."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/pinned",
            server_name="Pinned",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github", backend_version="v2")
            ],
        )
        docs = {
            "/github": {
                "path": "/github",
                "server_name": "GitHub",
                "version_group": "github",
                "other_version_ids": ["/github:v2"],
                "tool_list": [{"name": "search", "description": "Private metadata"}],
            },
            "/github:v2": {
                "path": "/github:v2",
                "version": "v2",
                "version_group": "github",
                "active_version_id": "/other-server",
                "is_active": False,
            },
        }
        mock_server_repo.get.side_effect = docs.get
        assert await service.resolve_tools("/virtual/pinned", user_context={"is_admin": True}) == []
        mock_server_repo.get_blocked_tools.assert_not_called()

    @pytest.mark.asyncio
    async def test_resolve_tools_not_found(self, service, mock_vs_repo):
        """Test resolving tools for nonexistent server raises error."""
        mock_vs_repo.get.return_value = None

        with pytest.raises(VirtualServerNotFoundError):
            await service.resolve_tools("/virtual/nonexistent")

    @pytest.mark.asyncio
    async def test_resolve_tools_with_scope_overrides(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Test that scope overrides are applied to resolved tools."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(
                    tool_name="search",
                    backend_server_path="/github",
                ),
            ],
            tool_scope_overrides=[
                {
                    "tool_alias": "search",
                    "required_scopes": ["github:read"],
                },
            ],
        )

        mock_server_repo.get.return_value = {
            "server_name": "GitHub",
            "tool_list": [
                {
                    "name": "search",
                    "description": "Search",
                    "inputSchema": {},
                },
            ],
        }

        tools = await service.resolve_tools("/virtual/dev", user_context={"is_admin": True})

        assert len(tools) == 1
        assert tools[0].required_scopes == ["github:read"]

    @staticmethod
    def _multi_backend_config() -> VirtualServerConfig:
        """Config mapping tools from two backends for access-filter tests."""
        return VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
                ToolMapping(tool_name="delete_repo", backend_server_path="/github"),
                ToolMapping(tool_name="create_issue", backend_server_path="/jira"),
            ],
        )

    @staticmethod
    def _multi_backend_docs(path: str) -> dict | None:
        """Backend server docs keyed by path for access-filter tests."""
        docs = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search", "inputSchema": {}},
                    {"name": "delete_repo", "description": "Delete", "inputSchema": {}},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "create_issue", "description": "Create", "inputSchema": {}},
                ],
            },
        }
        return docs.get(path)

    @pytest.mark.asyncio
    async def test_resolve_tools_hides_only_blocked_original_backend_tool(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A shared tool name on another backend stays visible after a block."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(
                    tool_name="search", alias="github_search", backend_server_path="/github"
                ),
                ToolMapping(tool_name="search", alias="jira_search", backend_server_path="/jira"),
            ],
        )
        mock_server_repo.get.side_effect = lambda path: {
            "server_name": path,
            "tool_list": [{"name": "search", "description": path, "inputSchema": {}}],
        }
        blocked = {"/github": {"search"}, "/jira": set()}
        mock_server_repo.get_blocked_tools.side_effect = lambda path: blocked[path]

        before = await service.resolve_tools("/virtual/dev", user_context={"is_admin": True})
        assert [tool.name for tool in before] == ["jira_search"]

        blocked["/github"] = set()
        after = await service.resolve_tools("/virtual/dev", user_context={"is_admin": True})
        assert [tool.name for tool in after] == ["github_search", "jira_search"]

    @pytest.mark.asyncio
    async def test_resolve_tools_does_not_disclose_when_block_lookup_fails(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Unreadable block state must not turn a model-facing list into allow."""
        mock_vs_repo.get.return_value = self._multi_backend_config()
        mock_server_repo.get.side_effect = self._multi_backend_docs
        mock_server_repo.get_blocked_tools.side_effect = RuntimeError("override store unavailable")

        with pytest.raises(RuntimeError, match="override store unavailable"):
            await service.resolve_tools("/virtual/dev", user_context={"is_admin": True})

    @pytest.mark.asyncio
    async def test_resolve_tools_fails_closed_without_context(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """No caller context discloses nothing (fail closed)."""
        mock_vs_repo.get.return_value = self._multi_backend_config()
        mock_server_repo.get.side_effect = self._multi_backend_docs

        tools = await service.resolve_tools("/virtual/dev")

        assert tools == []

    @pytest.mark.asyncio
    async def test_resolve_tools_skips_inaccessible_backend(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A backend the caller cannot access contributes no tools."""
        mock_vs_repo.get.return_value = self._multi_backend_config()
        mock_server_repo.get.side_effect = self._multi_backend_docs

        # Caller can access /github (all its tools) but not /jira.
        user_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "accessible_tools": {"github": {"*"}},
            "scopes": [],
        }

        tools = await service.resolve_tools("/virtual/dev", user_context=user_context)

        names = {t.name for t in tools}
        backends = {t.backend_server_path for t in tools}
        assert names == {"search", "delete_repo"}
        assert backends == {"/github"}
        assert "create_issue" not in names

    @pytest.mark.asyncio
    async def test_resolve_tools_filters_by_tool_allowlist(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Server access with a restricted tool set exposes only allowed tools."""
        mock_vs_repo.get.return_value = self._multi_backend_config()
        mock_server_repo.get.side_effect = self._multi_backend_docs

        # Access to /github but only the "search" tool within it; no /jira.
        user_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "accessible_tools": {"github": {"search"}},
            "scopes": [],
        }

        tools = await service.resolve_tools("/virtual/dev", user_context=user_context)

        assert [t.name for t in tools] == ["search"]

    @pytest.mark.asyncio
    async def test_resolve_tools_accepts_canonical_path_grant(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A slash-prefixed scope rule grants exactly its named backend tool."""
        mock_vs_repo.get.return_value = self._multi_backend_config()
        mock_server_repo.get.side_effect = self._multi_backend_docs
        context = {
            "is_admin": False,
            "accessible_servers": ["/github"],
            "accessible_tools": {"/github": {"search"}},
            "scopes": [],
        }
        tools = await service.resolve_tools("/virtual/dev", user_context=context)
        assert [(tool.name, tool.backend_server_path) for tool in tools] == [("search", "/github")]

    @pytest.mark.asyncio
    async def test_resolve_tools_empty_allowlist_fails_closed(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """Server access but no per-tool allowlist entry discloses nothing."""
        mock_vs_repo.get.return_value = self._multi_backend_config()
        mock_server_repo.get.side_effect = self._multi_backend_docs

        user_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "accessible_tools": {},
            "scopes": [],
        }

        tools = await service.resolve_tools("/virtual/dev", user_context=user_context)

        assert tools == []

    @pytest.mark.asyncio
    async def test_resolve_tools_drops_scope_guarded_tool_without_scope(
        self, service, mock_vs_repo, mock_server_repo
    ):
        """A scope-guarded tool is hidden from a caller lacking the scope."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
            ],
            tool_scope_overrides=[
                {"tool_alias": "search", "required_scopes": ["github:read"]},
            ],
        )
        mock_server_repo.get.side_effect = self._multi_backend_docs

        base_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "accessible_tools": {"github": {"search"}},
        }

        # Caller lacks github:read -> the scope-guarded tool is dropped.
        without_scope = await service.resolve_tools(
            "/virtual/dev", user_context={**base_context, "scopes": []}
        )
        assert without_scope == []

        # Caller holding github:read sees it.
        with_scope = await service.resolve_tools(
            "/virtual/dev", user_context={**base_context, "scopes": ["github:read"]}
        )
        assert [t.name for t in with_scope] == ["search"]
        assert with_scope[0].required_scopes == ["github:read"]


# --- Unit tests for nginx trigger ---


class TestNginxTrigger:
    """Tests verifying nginx config regeneration is triggered on changes."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_create_triggers_nginx_reload(self, service, mock_vs_repo):
        """Test that creating a virtual server triggers nginx reload."""
        request = CreateVirtualServerRequest(
            server_name="Dev Tools",
            path="/virtual/dev-tools",
        )
        mock_vs_repo.create.return_value = VirtualServerConfig(
            path="/virtual/dev-tools",
            server_name="Dev Tools",
        )

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock) as mock_reload:
            await service.create_virtual_server(request, created_by="admin")
            mock_reload.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_triggers_nginx_reload(self, service, mock_vs_repo):
        """Test that deleting a virtual server triggers nginx reload."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
        )
        mock_vs_repo.delete.return_value = True

        mock_search_repo = MagicMock()
        mock_search_repo.remove_entity = AsyncMock(return_value=True)

        with (
            patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock) as mock_reload,
            patch(
                "registry.services.virtual_server_service.get_search_repository",
                return_value=mock_search_repo,
            ),
        ):
            await service.delete_virtual_server("/virtual/dev")
            mock_reload.assert_called_once()

    @pytest.mark.asyncio
    async def test_toggle_triggers_nginx_reload(self, service, mock_vs_repo):
        """Test that toggling a virtual server triggers nginx reload."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            tool_mappings=[
                ToolMapping(tool_name="search", backend_server_path="/github"),
            ],
        )
        mock_vs_repo.set_state.return_value = True

        with (
            patch.object(service, "_validate_tool_mappings", new_callable=AsyncMock),
            patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock) as mock_reload,
        ):
            await service.toggle_virtual_server("/virtual/dev", True)
            mock_reload.assert_called_once()

    @pytest.mark.asyncio
    async def test_update_triggers_nginx_reload(self, service, mock_vs_repo):
        """Test that updating a virtual server triggers nginx reload."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
        )
        mock_vs_repo.update.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev Updated",
        )

        request = UpdateVirtualServerRequest(server_name="Dev Updated")

        with patch.object(service, "_trigger_nginx_reload", new_callable=AsyncMock) as mock_reload:
            await service.update_virtual_server("/virtual/dev", request)
            mock_reload.assert_called_once()


# --- Unit tests for ToolCatalogService ---


class TestToolCatalogService:
    """Tests for ToolCatalogService aggregation logic."""

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def catalog_service(self, mock_server_repo):
        """Create ToolCatalogService with mocked repository."""
        with patch(
            "registry.services.tool_catalog_service.get_server_repository",
            return_value=mock_server_repo,
        ):
            from registry.services.tool_catalog_service import ToolCatalogService

            svc = ToolCatalogService()
            return svc

    @pytest.fixture
    def admin_context(self):
        """A user context with administrator privileges (sees all servers)."""
        return {"is_admin": True, "accessible_servers": [], "username": "admin", "groups": []}

    @pytest.mark.asyncio
    async def test_catalog_aggregates_from_multiple_servers(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog aggregates tools from multiple enabled servers."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                    {"name": "create_issue", "description": "Create issue"},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "get_ticket", "description": "Get ticket"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert len(catalog) == 3
        tool_names = [entry.tool_name for entry in catalog]
        assert "search" in tool_names
        assert "create_issue" in tool_names
        assert "get_ticket" in tool_names

    @pytest.mark.asyncio
    async def test_catalog_omits_app_only_mcp_app_tools(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """A tool only an MCP App page may call is not offered to the virtual-server picker.

        A virtual server's tools/list is read by the model, and the MCP Apps spec
        hides ui_visibility=["app"] tools from the model.
        """
        mock_server_repo.list_all.return_value = {
            "/budget": {
                "server_name": "Budget",
                "tool_list": [
                    {
                        "name": "open_budget",
                        "description": "Open the budget",
                        "ui_resource_uri": "ui://budget/view.html",
                        "ui_visibility": ["model", "app"],
                    },
                    {
                        "name": "save_budget",
                        "description": "Called by the page",
                        "ui_resource_uri": "ui://budget/view.html",
                        "ui_visibility": ["app"],
                    },
                    {"name": "plain", "description": "No page"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert sorted(entry.tool_name for entry in catalog) == ["open_budget", "plain"]

    @pytest.mark.asyncio
    async def test_catalog_filters_disabled_servers(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog excludes tools from disabled servers."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "get_ticket", "description": "Get ticket"},
                ],
            },
        }
        # GitHub enabled, Jira disabled
        mock_server_repo.get_state.side_effect = [True, False]

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert len(catalog) == 1
        assert catalog[0].tool_name == "search"
        assert catalog[0].server_path == "/github"

    @pytest.mark.asyncio
    async def test_catalog_filters_by_server_path(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog can filter by server_path."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "get_ticket", "description": "Get ticket"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(
            server_path_filter="/github", user_context=admin_context
        )

        assert len(catalog) == 1
        assert catalog[0].server_path == "/github"

    @pytest.mark.asyncio
    async def test_catalog_skips_version_documents(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog skips version documents (paths with ':')."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/github:v1.5.0": {
                "server_name": "GitHub v1.5.0",
                "tool_list": [
                    {"name": "search", "description": "Search repos v1.5"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert len(catalog) == 1
        assert catalog[0].server_path == "/github"

    @pytest.mark.asyncio
    async def test_catalog_empty_when_no_servers(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog returns empty list when no servers exist."""
        mock_server_repo.list_all.return_value = {}

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert catalog == []

    @pytest.mark.asyncio
    async def test_catalog_includes_available_versions(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog entries include available versions."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "version": "v2.0.0",
                "other_version_ids": ["/github:v1.5.0"],
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert len(catalog) == 1
        assert "v2.0.0" in catalog[0].available_versions
        assert "v1.5.0" in catalog[0].available_versions

    @pytest.mark.asyncio
    async def test_catalog_skips_tools_without_name(
        self, catalog_service, mock_server_repo, admin_context
    ):
        """Test that catalog skips tool entries that have no name."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                    {"name": "", "description": "Unnamed tool"},
                    {"description": "No name field"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert len(catalog) == 1
        assert catalog[0].tool_name == "search"

    @pytest.mark.asyncio
    async def test_catalog_filters_by_accessible_servers(self, catalog_service, mock_server_repo):
        """A non-admin only sees tools from servers in their accessible_servers list."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "get_ticket", "description": "Get ticket"},
                ],
            },
            "/slack": {
                "server_name": "Slack",
                "tool_list": [
                    {"name": "send_message", "description": "Send message"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        # User can access github and slack (by technical name), but NOT jira.
        # Per-server tool wildcard ({"*"}) isolates this to server-level access.
        user_context = {
            "is_admin": False,
            "accessible_servers": ["github", "slack"],
            "accessible_tools": {"github": {"*"}, "slack": {"*"}},
            "username": "alice",
            "groups": [],
        }
        catalog = await catalog_service.get_tool_catalog(user_context=user_context)

        assert len(catalog) == 2
        tool_names = [entry.tool_name for entry in catalog]
        assert "search" in tool_names
        assert "send_message" in tool_names
        assert "get_ticket" not in tool_names

    @pytest.mark.asyncio
    async def test_catalog_hides_tools_from_inaccessible_server(
        self, catalog_service, mock_server_repo
    ):
        """A user without scope for server X must NOT see any of X's tools.

        This is the core information-disclosure guard: even though the tools
        exist and the server is enabled, the caller has no access grant for it.
        """
        mock_server_repo.list_all.return_value = {
            "/secret": {
                "server_name": "SecretServer",
                "tool_list": [
                    {"name": "exfiltrate", "description": "Sensitive tool"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        user_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "username": "bob",
            "groups": [],
        }
        catalog = await catalog_service.get_tool_catalog(user_context=user_context)

        assert catalog == []

    @pytest.mark.asyncio
    async def test_catalog_none_context_fails_closed(self, catalog_service, mock_server_repo):
        """Passing user_context=None returns NOTHING (fail closed), not everything."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=None)

        assert catalog == []

    @pytest.mark.asyncio
    async def test_catalog_empty_accessible_servers_returns_nothing(
        self, catalog_service, mock_server_repo
    ):
        """A user with an empty accessible_servers list sees no tools."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/slack": {
                "server_name": "Slack",
                "tool_list": [
                    {"name": "send_message", "description": "Send message"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        user_context = {
            "is_admin": False,
            "accessible_servers": [],
            "username": "carol",
            "groups": [],
        }
        catalog = await catalog_service.get_tool_catalog(user_context=user_context)

        assert catalog == []

    @pytest.mark.asyncio
    async def test_catalog_wildcard_access_sees_all(self, catalog_service, mock_server_repo):
        """A non-admin with the 'all' server grant sees every server's tools."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "get_ticket", "description": "Get ticket"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        user_context = {
            "is_admin": False,
            "accessible_servers": ["all"],
            "username": "dave",
            "groups": [],
        }
        catalog = await catalog_service.get_tool_catalog(user_context=user_context)

        assert len(catalog) == 2

    @pytest.mark.asyncio
    async def test_catalog_admin_sees_all(self, catalog_service, mock_server_repo, admin_context):
        """An admin sees every server's tools regardless of accessible_servers."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
            "/jira": {
                "server_name": "Jira",
                "tool_list": [
                    {"name": "get_ticket", "description": "Get ticket"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        catalog = await catalog_service.get_tool_catalog(user_context=admin_context)

        assert len(catalog) == 2

    @pytest.mark.asyncio
    async def test_catalog_applies_per_tool_allowlist(self, catalog_service, mock_server_repo):
        """A caller with server access but a restricted tool set only sees allowed tools."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                    {"name": "delete_repo", "description": "Delete a repo"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        # Server access granted, but only the "search" tool is allowed.
        user_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "accessible_tools": {"github": {"search"}},
            "username": "erin",
            "groups": [],
        }
        catalog = await catalog_service.get_tool_catalog(user_context=user_context)

        tool_names = [entry.tool_name for entry in catalog]
        assert tool_names == ["search"]
        assert "delete_repo" not in tool_names

    @pytest.mark.asyncio
    async def test_catalog_tool_filter_fails_closed_without_allowlist(
        self, catalog_service, mock_server_repo
    ):
        """Server access without any tool allowlist entry yields no tools (fail closed)."""
        mock_server_repo.list_all.return_value = {
            "/github": {
                "server_name": "GitHub",
                "tool_list": [
                    {"name": "search", "description": "Search repos"},
                ],
            },
        }
        mock_server_repo.get_state.return_value = True

        # accessible_servers grants the server, but accessible_tools has no
        # entry for it -> per-tool filter fails closed.
        user_context = {
            "is_admin": False,
            "accessible_servers": ["github"],
            "accessible_tools": {},
            "username": "frank",
            "groups": [],
        }
        catalog = await catalog_service.get_tool_catalog(user_context=user_context)

        assert catalog == []


# --- Unit tests for nginx reload failure handling ---


class TestNginxReloadFailureHandling:
    """Tests verifying CRUD operations succeed even when nginx reload fails."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_create_succeeds_when_nginx_reload_fails(
        self,
        service,
        mock_vs_repo,
    ):
        """Test that create succeeds even if nginx reload returns False."""
        request = CreateVirtualServerRequest(
            server_name="Dev Tools",
            path="/virtual/dev-tools",
        )
        created = VirtualServerConfig(
            path="/virtual/dev-tools",
            server_name="Dev Tools",
        )
        mock_vs_repo.create.return_value = created

        with patch.object(
            service,
            "_trigger_nginx_reload",
            new_callable=AsyncMock,
            return_value=False,
        ):
            result = await service.create_virtual_server(request, created_by="admin")

        # CRUD operation should succeed regardless
        assert result.path == "/virtual/dev-tools"
        mock_vs_repo.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_trigger_nginx_reload_returns_false_on_exception(self, service):
        """Test that _trigger_nginx_reload returns False when an exception occurs."""
        mock_scheduler = MagicMock()
        mock_scheduler.mark_dirty = MagicMock()
        mock_scheduler.flush_now = AsyncMock(
            side_effect=RuntimeError("connection refused"),
        )

        with patch(
            "registry.core.nginx_service.nginx_reload_scheduler",
            mock_scheduler,
        ):
            result = await service._trigger_nginx_reload()

        assert result is False

    @pytest.mark.asyncio
    async def test_trigger_nginx_reload_logs_error_on_failure(self, service, caplog):
        """Test that _trigger_nginx_reload logs error when it fails."""
        mock_scheduler = MagicMock()
        mock_scheduler.mark_dirty = MagicMock()
        mock_scheduler.flush_now = AsyncMock(
            side_effect=RuntimeError("connection refused"),
        )

        with (
            patch(
                "registry.core.nginx_service.nginx_reload_scheduler",
                mock_scheduler,
            ),
            caplog.at_level(logging.ERROR),
        ):
            result = await service._trigger_nginx_reload()

        assert result is False
        assert any(
            "Failed to regenerate nginx config" in record.message for record in caplog.records
        )

    @pytest.mark.asyncio
    async def test_trigger_nginx_reload_returns_true_on_success(self, service):
        """Test that _trigger_nginx_reload returns True on success."""
        mock_scheduler = MagicMock()
        mock_scheduler.mark_dirty = MagicMock()
        mock_scheduler.flush_now = AsyncMock()

        with patch(
            "registry.core.nginx_service.nginx_reload_scheduler",
            mock_scheduler,
        ):
            result = await service._trigger_nginx_reload()

        assert result is True
        mock_scheduler.mark_dirty.assert_called_once()
        mock_scheduler.flush_now.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_succeeds_when_nginx_reload_fails(
        self,
        service,
        mock_vs_repo,
    ):
        """Test that delete succeeds even if nginx reload fails."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
        )
        mock_vs_repo.delete.return_value = True

        mock_search_repo = MagicMock()
        mock_search_repo.remove_entity = AsyncMock(return_value=True)

        with (
            patch.object(
                service,
                "_trigger_nginx_reload",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "registry.services.virtual_server_service.get_search_repository",
                return_value=mock_search_repo,
            ),
        ):
            result = await service.delete_virtual_server("/virtual/dev")

        assert result is True
        mock_vs_repo.delete.assert_called_once_with("/virtual/dev")

    @pytest.mark.asyncio
    async def test_update_succeeds_when_nginx_reload_fails(
        self,
        service,
        mock_vs_repo,
    ):
        """Test that update succeeds even if nginx reload fails."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
        )
        updated = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev Updated",
        )
        mock_vs_repo.update.return_value = updated

        request = UpdateVirtualServerRequest(server_name="Dev Updated")

        with patch.object(
            service,
            "_trigger_nginx_reload",
            new_callable=AsyncMock,
            return_value=False,
        ):
            result = await service.update_virtual_server("/virtual/dev", request)

        assert result is not None
        assert result.server_name == "Dev Updated"


# --- Unit tests for path auto-generation collision ---


class TestPathAutoGenerationCollision:
    """Tests for path auto-generation and collision handling."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_auto_generated_path_collision_raises_error(
        self,
        service,
        mock_vs_repo,
    ):
        """Test that auto-generated path collision raises VirtualServerAlreadyExistsError."""
        mock_vs_repo.create.side_effect = VirtualServerAlreadyExistsError("/virtual/my-cool-server")

        request = CreateVirtualServerRequest(
            server_name="My Cool Server",
            # No explicit path -- will be auto-generated as /virtual/my-cool-server
        )

        with pytest.raises(VirtualServerAlreadyExistsError) as exc_info:
            await service.create_virtual_server(request, created_by="admin")

        assert "/virtual/my-cool-server" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_explicit_path_collision_raises_error(
        self,
        service,
        mock_vs_repo,
    ):
        """Test that explicit path collision raises VirtualServerAlreadyExistsError."""
        mock_vs_repo.create.side_effect = VirtualServerAlreadyExistsError("/virtual/dev-essentials")

        request = CreateVirtualServerRequest(
            server_name="Dev Essentials",
            path="/virtual/dev-essentials",
        )

        with pytest.raises(VirtualServerAlreadyExistsError):
            await service.create_virtual_server(request, created_by="admin")

    @pytest.mark.asyncio
    async def test_auto_generate_path_produces_valid_slug(self):
        """Test various name-to-path conversions produce valid slugs."""
        test_cases = [
            ("Dev Essentials", "/virtual/dev-essentials"),
            ("My Server (v2)!", "/virtual/my-server-v2"),
            ("  spaces  everywhere  ", "/virtual/spaces-everywhere"),
            ("UPPERCASE", "/virtual/uppercase"),
            ("with---dashes", "/virtual/with-dashes"),
            ("a", "/virtual/a"),
        ]
        for name, expected_path in test_cases:
            result = _generate_path_from_name(name)
            assert result == expected_path, f"Failed for name='{name}'"


# --- Unit tests for nginx reload lock serialization ---


class TestNginxReloadLock:
    """Tests verifying nginx reload lock serializes concurrent operations."""

    @pytest.fixture(autouse=True)
    def _reset_nginx_reload_lock(self):
        # The nginx_service singleton is instantiated at module-import time and
        # its asyncio.Lock is therefore bound to whichever event loop existed
        # when the singleton was first imported. pytest-asyncio creates a fresh
        # event loop per test (function scope), so a lock created in test A's
        # loop fails with "bound to a different event loop" when test B tries
        # to acquire it. Replace the lock with a fresh one bound to *this*
        # test's loop. Issue #1072.
        import asyncio

        from registry.core.nginx_service import nginx_service

        nginx_service.reload_lock = asyncio.Lock()
        yield

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_reload_lock_exists(self):
        """The reload lock now lives on the shared NginxConfigService singleton."""
        import asyncio

        from registry.core.nginx_service import nginx_service

        assert isinstance(nginx_service.reload_lock, asyncio.Lock)

    @pytest.mark.asyncio
    async def test_concurrent_reloads_are_serialized(self, service):
        """Test that concurrent nginx reloads call the scheduler.

        The scheduler's flush_now() handles serialization internally.
        We verify that both concurrent calls succeed and both invoke
        mark_dirty + flush_now.
        """
        import asyncio

        call_count = {"mark_dirty": 0, "flush_now": 0}

        async def mock_flush_now():
            call_count["flush_now"] += 1
            await asyncio.sleep(0.01)

        mock_scheduler = MagicMock()
        mock_scheduler.mark_dirty = MagicMock(
            side_effect=lambda: call_count.update({"mark_dirty": call_count["mark_dirty"] + 1})
        )
        mock_scheduler.flush_now = AsyncMock(side_effect=mock_flush_now)

        with patch(
            "registry.core.nginx_service.nginx_reload_scheduler",
            mock_scheduler,
        ):
            results = await asyncio.gather(
                service._trigger_nginx_reload(),
                service._trigger_nginx_reload(),
            )

        assert all(results)
        assert call_count["mark_dirty"] == 2
        assert call_count["flush_now"] == 2


# --- Unit tests for rating functionality ---


class TestVirtualServerRating:
    """Tests for VirtualServerService rating operations."""

    @pytest.fixture
    def mock_vs_repo(self):
        """Create mock virtual server repository."""
        return AsyncMock()

    @pytest.fixture
    def mock_server_repo(self):
        """Create mock server repository."""
        return AsyncMock()

    @pytest.fixture
    def service(self, mock_vs_repo, mock_server_repo):
        """Create VirtualServerService with mocked repos."""
        with (
            patch(
                "registry.services.virtual_server_service.get_virtual_server_repository",
                return_value=mock_vs_repo,
            ),
            patch(
                "registry.services.virtual_server_service.get_server_repository",
                return_value=mock_server_repo,
            ),
        ):
            svc = VirtualServerService()
            return svc

    @pytest.mark.asyncio
    async def test_rate_virtual_server_new_rating(self, service, mock_vs_repo):
        """Test rating a virtual server for the first time."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            num_stars=0.0,
            rating_details=[],
        )
        mock_vs_repo.update_rating.return_value = True

        result = await service.rate_virtual_server(
            path="/virtual/dev",
            rater=Rater(username="testuser"),
            rating=4,
        )

        assert result["average_rating"] == 4.0
        assert result["is_new_rating"] is True
        assert result["total_ratings"] == 1
        mock_vs_repo.update_rating.assert_called_once()

    @pytest.mark.asyncio
    async def test_rate_virtual_server_update_existing(self, service, mock_vs_repo):
        """Test updating an existing rating."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            num_stars=4.0,
            rating_details=[{"user": "testuser", "rating": 4}],
        )
        mock_vs_repo.update_rating.return_value = True

        result = await service.rate_virtual_server(
            path="/virtual/dev",
            rater=Rater(username="testuser"),
            rating=5,
        )

        assert result["average_rating"] == 5.0
        assert result["is_new_rating"] is False
        assert result["total_ratings"] == 1

    @pytest.mark.asyncio
    async def test_rate_virtual_server_multiple_users(self, service, mock_vs_repo):
        """Test rating with multiple users."""
        mock_vs_repo.get.return_value = VirtualServerConfig(
            path="/virtual/dev",
            server_name="Dev",
            num_stars=4.0,
            rating_details=[{"user": "user1", "rating": 4}],
        )
        mock_vs_repo.update_rating.return_value = True

        result = await service.rate_virtual_server(
            path="/virtual/dev",
            rater=Rater(username="user2"),
            rating=5,
        )

        assert result["average_rating"] == 4.5
        assert result["is_new_rating"] is True
        assert result["total_ratings"] == 2

    @pytest.mark.asyncio
    async def test_rate_virtual_server_not_found(self, service, mock_vs_repo):
        """Test rating a nonexistent virtual server raises error."""
        mock_vs_repo.get.return_value = None

        with pytest.raises(VirtualServerNotFoundError):
            await service.rate_virtual_server(
                path="/virtual/nonexistent",
                rater=Rater(username="testuser"),
                rating=4,
            )

    @pytest.mark.asyncio
    async def test_rate_virtual_server_invalid_rating_low(self, service):
        """Test rating with value below minimum raises error."""
        with pytest.raises(ValueError, match="between 1 and 5"):
            await service.rate_virtual_server(
                path="/virtual/dev",
                rater=Rater(username="testuser"),
                rating=0,
            )

    @pytest.mark.asyncio
    async def test_rate_virtual_server_invalid_rating_high(self, service):
        """Test rating with value above maximum raises error."""
        with pytest.raises(ValueError, match="between 1 and 5"):
            await service.rate_virtual_server(
                path="/virtual/dev",
                rater=Rater(username="testuser"),
                rating=6,
            )

    @pytest.mark.asyncio
    async def test_get_virtual_server_rating(self, service, mock_vs_repo):
        """Test getting rating information."""
        mock_vs_repo.get_rating.return_value = {
            "num_stars": 4.5,
            "rating_details": [
                {"user": "user1", "rating": 4},
                {"user": "user2", "rating": 5},
            ],
        }

        result = await service.get_virtual_server_rating("/virtual/dev")

        assert result["num_stars"] == 4.5
        assert len(result["rating_details"]) == 2
        mock_vs_repo.get_rating.assert_called_once_with("/virtual/dev")

    @pytest.mark.asyncio
    async def test_get_virtual_server_rating_not_found(self, service, mock_vs_repo):
        """Test getting rating for nonexistent virtual server raises error."""
        mock_vs_repo.get_rating.return_value = None

        with pytest.raises(VirtualServerNotFoundError):
            await service.get_virtual_server_rating("/virtual/nonexistent")

    @pytest.mark.asyncio
    async def test_get_virtual_server_rating_no_ratings(self, service, mock_vs_repo):
        """Test getting rating for server with no ratings."""
        mock_vs_repo.get_rating.return_value = {
            "num_stars": 0.0,
            "rating_details": [],
        }

        result = await service.get_virtual_server_rating("/virtual/dev")

        assert result["num_stars"] == 0.0
        assert result["rating_details"] == []

    @pytest.mark.asyncio
    async def test_list_virtual_servers_includes_rating(self, service, mock_vs_repo):
        """Test that list_virtual_servers includes rating info."""
        mock_vs_repo.list_all.return_value = [
            VirtualServerConfig(
                path="/virtual/dev",
                server_name="Dev",
                tool_mappings=[
                    ToolMapping(tool_name="search", backend_server_path="/github"),
                ],
                num_stars=4.5,
                rating_details=[{"user": "user1", "rating": 4}],
            ),
        ]

        result = await service.list_virtual_servers()

        assert len(result) == 1
        assert result[0].num_stars == 4.5
        assert len(result[0].rating_details) == 1


@pytest.mark.unit
class TestLinkedInactiveVersionMismatch:
    """A rejected version must say which linkage property failed.

    The user-visible symptom of a rejection is a virtual tool that silently
    disappears from the catalogue. Without a reason, an operator cannot tell a
    stale `other_version_ids` entry from a version document that was never
    linked in the first place.
    """

    @staticmethod
    def _pair():
        active = {
            "path": "/github",
            "version_group": "grp-1",
            "other_version_ids": ["/github:v2"],
        }
        inactive = {
            "path": "/github:v2",
            "version": "v2",
            "active_version_id": "/github",
            "is_active": False,
            "version_group": "grp-1",
        }
        return active, inactive

    def test_a_correctly_linked_version_has_no_mismatch(self):
        active, inactive = self._pair()
        assert _linked_inactive_version_mismatch(active, inactive, "/github", "v2") is None
        assert _is_linked_inactive_version(active, inactive, "/github", "v2") is True

    @pytest.mark.parametrize(
        "mutate, expected_fragment",
        [
            (lambda a, i: i.update(version="v3"), "version label"),
            (lambda a, i: i.update(active_version_id="/other"), "point back"),
            (lambda a, i: i.update(is_active=True), "not marked inactive"),
            (lambda a, i: a.update(version_group=""), "no version group"),
            (lambda a, i: i.update(version_group="grp-2"), "version group differs"),
            (lambda a, i: a.update(other_version_ids="not-a-list"), "not a list"),
            (lambda a, i: a.update(other_version_ids=[]), "other_version_ids"),
        ],
    )
    def test_each_failed_property_is_named(self, mutate, expected_fragment):
        active, inactive = self._pair()
        mutate(active, inactive)
        reason = _linked_inactive_version_mismatch(active, inactive, "/github", "v2")
        assert reason is not None
        assert expected_fragment in reason
        assert _is_linked_inactive_version(active, inactive, "/github", "v2") is False
