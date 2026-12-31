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
    server_repo.get_blocked_tools.return_value = set()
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


VIEWER: dict = {
    "username": "viewer",
    "is_admin": False,
    "scopes": [],
    "accessible_servers": [],
    "accessible_tools": {},
    "ui_permissions": {"view_all": ["all"]},
}


def _configs_sharing_backends(
    count: int,
) -> list[VirtualServerConfig]:
    """``count`` virtual servers that each map the same tools from the same two backends."""
    configs = []
    for index in range(count):
        config = _config()
        configs.append(
            config.model_copy(
                update={"path": f"/virtual/bundle-{index}", "server_name": f"bundle-{index}"}
            )
        )
    return configs


@pytest.mark.asyncio
class TestListReadsEachBackendOnce:
    """One list request reads each backend once, however many mappings name it."""

    async def test_server_reads_are_per_distinct_backend(self, service):
        caller = _caller(["public", "hidden"], scopes=["ops", "dba"])

        await service.summaries_for_caller(_configs_sharing_backends(5), caller)

        # 5 virtual servers x 3 mappings over 2 distinct backends.
        assert service._server_repo.get.await_count == 2
        assert service._server_repo.get_blocked_tools.await_count == 2

    async def test_shared_reads_give_the_same_summaries(self, service):
        caller = _caller(["public"], tools={"public": {"search", "archive"}}, scopes=["ops"])
        configs = _configs_sharing_backends(3)

        shared = await service.summaries_for_caller(configs, caller)
        one_by_one = [await service.summary_for_caller(c, caller) for c in configs]

        assert shared == one_by_one

    async def test_a_blocked_tool_stays_hidden_on_every_listed_server(self, service):
        service._server_repo.get_blocked_tools.side_effect = lambda path: (
            {"search"} if path == "/public" else set()
        )
        caller = _caller(["public"], scopes=["ops"])

        summaries = await service.summaries_for_caller(_configs_sharing_backends(3), caller)

        assert [s.tool_count for s in summaries] == [1, 1, 1]

    async def test_full_access_reads_no_backend(self, service):
        await service.summaries_for_caller(_configs_sharing_backends(3), ADMIN, full_access=True)

        service._server_repo.get.assert_not_awaited()


@pytest.mark.asyncio
class TestReadProjectionsWriteNoAuditEvent:
    """List, detail and search read the tool filter without writing prune events."""

    CALLER: dict = _caller(["public"], tools={"public": {"search"}})

    @pytest.fixture
    def emitted(self):
        with patch("registry.auth.tool_filter._emit_tool_filter_audit") as emit:
            yield emit

    async def test_detail_writes_no_audit_event(self, service, emitted):
        await service.config_for_caller(_config(), self.CALLER)

        emitted.assert_not_called()

    async def test_list_writes_no_audit_event(self, service, emitted):
        await service.summaries_for_caller(_configs_sharing_backends(2), self.CALLER)

        emitted.assert_not_called()

    async def test_search_projection_writes_no_audit_event(self, service, emitted):
        service._repo.get.return_value = _config()

        await service.resolve_tools("/virtual/bundle", self.CALLER, read_projection=True)

        emitted.assert_not_called()

    async def test_tools_route_still_writes_its_audit_event(self, service, emitted):
        service._repo.get.return_value = _config()

        await service.resolve_tools("/virtual/bundle", self.CALLER)

        emitted.assert_called_once()
        assert emitted.call_args.kwargs["endpoint"] == "virtual_server_tools"
        assert [t["name"] for t in emitted.call_args.kwargs["pruned"]] == ["archive"]

    async def test_projection_keeps_the_same_tools_as_the_tools_route(self, service, emitted):
        service._repo.get.return_value = _config()

        projected = await service.resolve_tools(
            "/virtual/bundle", self.CALLER, read_projection=True
        )
        routed = await service.resolve_tools("/virtual/bundle", self.CALLER)

        assert projected == routed


@pytest.mark.asyncio
class TestViewAllOnReadProjections:
    """A view_all holder sees every mapping on list and detail, and nothing more elsewhere."""

    async def test_detail_shows_scope_guarded_mappings(self, service):
        config = await service.config_for_caller(_config(), VIEWER)

        assert len(config.tool_mappings) == 3
        assert {o.tool_alias for o in config.tool_scope_overrides} == {"archive", "db_tables"}

    async def test_summary_counts_every_mapping(self, service):
        summary = await service.summary_for_caller(_config(), VIEWER)

        assert (summary.tool_count, summary.backend_count) == (3, 2)

    async def test_search_projection_shows_scope_guarded_tools(self, service):
        service._repo.get.return_value = _config()

        tools = await service.resolve_tools("/virtual/bundle", VIEWER, read_projection=True)

        assert [t.name for t in tools] == ["search", "archive", "db_tables"]

    async def test_tools_route_keeps_dropping_scope_guarded_tools(self, service):
        """Before this change the tools route already dropped, for a view_all
        holder, every tool guarded by a scope override the holder lacks."""
        service._repo.get.return_value = _config()

        tools = await service.resolve_tools("/virtual/bundle", VIEWER)

        assert [t.name for t in tools] == ["search"]

    async def test_view_all_needs_the_read_projection_opt_in(self, service):
        resolved = await service._resolve_tool_list(_config(), VIEWER)

        assert [t.name for t in resolved] == ["search"]


@pytest.mark.asyncio
async def test_projection_treats_a_missing_tool_list_as_empty(service):
    service._server_repo.get.side_effect = lambda path: {"server_name": "Public", "tool_list": None}

    config = await service.config_for_caller(
        _config(), _caller(["public"], tools={"public": {"search"}})
    )

    assert config.tool_mappings == []
