"""A virtual server's summary and configuration match what its tools route resolves.

A virtual server's tool mappings each name a backend server path and a tool.
The tools route resolves only the mappings the caller may see, and the list
and detail reads cover the same mappings.
"""

from unittest.mock import AsyncMock, patch

import pytest

from registry.schemas.virtual_server_models import (
    ToolMapping,
    ToolScopeOverride,
    VirtualServerConfig,
)
from registry.services.virtual_server_service import VirtualServerService

ADMIN: dict = {"is_admin": True}

BACKENDS: dict[str, dict] = {
    "/public": {
        "server_name": "Public",
        "tool_list": [{"name": "search"}, {"name": "archive"}],
    },
    "/hidden": {"server_name": "Hidden", "tool_list": [{"name": "list_tables"}]},
}


def _caller(
    servers: list[str],
    tools: dict[str, set[str]] | None = None,
    scopes: list[str] | None = None,
) -> dict:
    """A non-admin caller whose scopes reach the given servers."""
    return {
        "username": "alice",
        "is_admin": False,
        "scopes": scopes or [],
        "accessible_servers": servers,
        "accessible_tools": tools if tools is not None else {s: {"*"} for s in servers},
    }


def _config() -> VirtualServerConfig:
    return VirtualServerConfig(
        path="/virtual/bundle",
        server_name="bundle",
        tool_mappings=[
            ToolMapping(tool_name="search", backend_server_path="/public"),
            ToolMapping(tool_name="archive", backend_server_path="/public"),
            ToolMapping(tool_name="list_tables", alias="db_tables", backend_server_path="/hidden"),
        ],
        tool_scope_overrides=[
            ToolScopeOverride(tool_alias="archive", required_scopes=["ops"]),
            ToolScopeOverride(tool_alias="db_tables", required_scopes=["dba"]),
        ],
    )


@pytest.fixture
def service():
    server_repo = AsyncMock()
    server_repo.get.side_effect = lambda path: BACKENDS.get(path)
    with (
        patch(
            "registry.services.virtual_server_service.get_virtual_server_repository",
            return_value=AsyncMock(),
        ),
        patch(
            "registry.services.virtual_server_service.get_server_repository",
            return_value=server_repo,
        ),
    ):
        yield VirtualServerService()


@pytest.mark.asyncio
class TestConfigForCaller:
    async def test_mapping_on_an_inaccessible_backend_is_dropped(self, service):
        config = await service.config_for_caller(_config(), _caller(["public"], scopes=["ops"]))

        assert {m.backend_server_path for m in config.tool_mappings} == {"/public"}

    async def test_mapping_outside_the_callers_tool_scope_is_dropped(self, service):
        caller = _caller(["public"], tools={"public": {"archive"}}, scopes=["ops"])

        config = await service.config_for_caller(_config(), caller)

        assert [m.tool_name for m in config.tool_mappings] == ["archive"]

    async def test_mapping_behind_a_scope_the_caller_lacks_is_dropped(self, service):
        config = await service.config_for_caller(_config(), _caller(["public"]))

        assert [m.tool_name for m in config.tool_mappings] == ["search"]

    async def test_scope_override_of_a_dropped_tool_is_dropped(self, service):
        config = await service.config_for_caller(_config(), _caller(["public"], scopes=["ops"]))

        assert [o.tool_alias for o in config.tool_scope_overrides] == ["archive"]

    async def test_detail_agrees_with_the_tools_route(self, service):
        caller = _caller(["public", "hidden"], scopes=["ops"])
        config = _config()

        pruned = await service.config_for_caller(config, caller)
        resolved = await service._resolve_tool_list(config, caller)

        assert [m.alias or m.tool_name for m in pruned.tool_mappings] == [t.name for t in resolved]

    async def test_missing_context_sees_nothing(self, service):
        config = await service.config_for_caller(_config(), None)

        assert config.tool_mappings == []

    async def test_stored_config_is_not_modified(self, service):
        stored = _config()

        await service.config_for_caller(stored, _caller([]))

        assert len(stored.tool_mappings) == 3


@pytest.mark.asyncio
class TestSummaryForCaller:
    async def test_inaccessible_backend_is_not_listed(self, service):
        summary = await service.summary_for_caller(_config(), _caller(["public"]))

        assert summary.backend_paths == ["/public"]

    async def test_counts_cover_only_visible_mappings(self, service):
        summary = await service.summary_for_caller(_config(), _caller(["public"]))

        assert (summary.tool_count, summary.backend_count) == (1, 1)

    async def test_full_access_counts_every_mapping(self, service):
        summary = await service.summary_for_caller(_config(), ADMIN, full_access=True)

        assert (summary.tool_count, summary.backend_count) == (3, 2)
