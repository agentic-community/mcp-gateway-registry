"""Unit tests for registry/services/tool_validation_service.py."""

from unittest.mock import AsyncMock

import pytest

from registry.schemas.skill_models import SkillCard, ToolReference
from registry.services.tool_validation_service import (
    ToolValidationService,
    get_tool_validation_service,
)

ADMIN: dict = {"is_admin": True}


def _make_skill(tools: list[ToolReference] | None) -> SkillCard:
    return SkillCard(
        name="test-skill",
        description="A test skill",
        path="/skills/test-skill",
        skill_md_url="https://example.com/SKILL.md",
        allowed_tools=tools or [],
    )


@pytest.fixture
def mock_repo():
    repo = AsyncMock()
    repo.list_all = AsyncMock(return_value={})
    repo.get_all_states = AsyncMock(return_value={})
    return repo


@pytest.fixture
def service(mock_repo):
    svc = ToolValidationService()
    svc._server_repo = mock_repo
    return svc


class TestValidateToolsAvailable:
    async def test_no_required_tools_returns_available(self, service, mock_repo):
        result = await service.validate_tools_available(_make_skill(None), user_context=ADMIN)
        assert result.all_available is True
        assert result.missing_tools == []
        mock_repo.list_all.assert_not_called()

    async def test_all_tools_found(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {"tool_list": [{"name": "Read"}, {"name": "Write"}]},
        }
        mock_repo.get_all_states.return_value = {"/servers/fs": True}

        skill = _make_skill([ToolReference(tool_name="Read")])
        result = await service.validate_tools_available(skill, user_context=ADMIN)

        assert result.all_available is True
        assert result.available_tools == ["Read"]
        assert result.mcp_servers_required == ["/servers/fs"]

    async def test_missing_tool_reported(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {"tool_list": [{"name": "Read"}]},
        }
        mock_repo.get_all_states.return_value = {"/servers/fs": True}

        skill = _make_skill([ToolReference(tool_name="Bash")])
        result = await service.validate_tools_available(skill, user_context=ADMIN)

        assert result.all_available is False
        assert result.missing_tools == ["Bash"]

    async def test_disabled_server_skipped_when_enabled_only(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {"tool_list": [{"name": "Read"}]},
        }
        mock_repo.get_all_states.return_value = {"/servers/fs": False}

        skill = _make_skill([ToolReference(tool_name="Read")])
        result = await service.validate_tools_available(
            skill, user_context=ADMIN, enabled_only=True
        )

        assert result.all_available is False
        assert "Read" in result.missing_tools

    async def test_disabled_server_used_when_not_enabled_only(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {"tool_list": [{"name": "Read"}]},
        }

        skill = _make_skill([ToolReference(tool_name="Read")])
        result = await service.validate_tools_available(
            skill, user_context=ADMIN, enabled_only=False
        )

        assert result.all_available is True
        mock_repo.get_all_states.assert_not_called()

    async def test_tool_without_name_ignored(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {"tool_list": [{"name": ""}, {"name": "Read"}]},
        }
        mock_repo.get_all_states.return_value = {"/servers/fs": True}

        skill = _make_skill([ToolReference(tool_name="Read")])
        result = await service.validate_tools_available(skill, user_context=ADMIN)
        assert result.all_available is True


def _caller(
    servers: list[str],
    tools: dict[str, set[str]] | None = None,
) -> dict:
    """A non-admin caller who may list and use the given servers."""
    return {
        "username": "alice",
        "is_admin": False,
        "accessible_servers": servers,
        "accessible_services": servers,
        "accessible_tools": tools if tools is not None else {s: {"*"} for s in servers},
    }


class TestCallerAccess:
    """The check sees only what the caller's scopes reach, like the tool catalog."""

    @pytest.fixture(autouse=True)
    def _two_servers(self, mock_repo):
        mock_repo.list_all.return_value = {
            "/public": {"server_name": "Public", "tool_list": [{"name": "search"}]},
            "/hidden": {"server_name": "Hidden", "tool_list": [{"name": "search"}]},
        }
        mock_repo.get_all_states.return_value = {"/public": True, "/hidden": True}

    async def test_inaccessible_server_is_not_listed(self, service):
        skill = _make_skill([ToolReference(tool_name="search")])

        result = await service.validate_tools_available(skill, user_context=_caller(["public"]))

        assert result.mcp_servers_required == ["/public"]

    async def test_tool_only_on_an_inaccessible_server_is_missing(self, service, mock_repo):
        mock_repo.list_all.return_value["/hidden"]["tool_list"] = [{"name": "other_op"}]
        skill = _make_skill([ToolReference(tool_name="other_op")])

        result = await service.validate_tools_available(skill, user_context=_caller(["public"]))

        assert result.missing_tools == ["other_op"]
        assert result.mcp_servers_required == []

    async def test_tool_outside_the_callers_tool_scope_is_missing(self, service):
        caller = _caller(["public"], tools={"public": {"other_tool"}})
        skill = _make_skill([ToolReference(tool_name="search")])

        result = await service.validate_tools_available(skill, user_context=caller)

        assert result.missing_tools == ["search"]

    async def test_list_grant_is_not_required(self, service):
        """The tool catalog behind the picker ignores list_service, so the check does too."""
        caller = {**_caller(["public"]), "accessible_services": []}
        skill = _make_skill([ToolReference(tool_name="search")])

        result = await service.validate_tools_available(skill, user_context=caller)

        assert result.mcp_servers_required == ["/public"]

    async def test_caller_with_no_grants_sees_nothing(self, service):
        skill = _make_skill([ToolReference(tool_name="search")])

        result = await service.validate_tools_available(skill, user_context={})

        assert result.all_available is False
        assert result.mcp_servers_required == []

    async def test_inactive_version_document_is_not_a_server(self, service, mock_repo):
        mock_repo.list_all.return_value["/public:v0"] = {
            "server_name": "Public",
            "tool_list": [{"name": "legacy"}],
        }
        mock_repo.get_all_states.return_value["/public:v0"] = True
        skill = _make_skill([ToolReference(tool_name="legacy")])

        result = await service.validate_tools_available(skill, user_context=ADMIN)

        assert result.missing_tools == ["legacy"]

    async def test_app_only_tool_is_missing(self, service, mock_repo):
        mock_repo.list_all.return_value["/public"]["tool_list"] = [
            {"name": "render", "ui_visibility": ["app"]}
        ]
        skill = _make_skill([ToolReference(tool_name="render")])

        result = await service.validate_tools_available(skill, user_context=ADMIN)

        assert result.missing_tools == ["render"]

    async def test_missing_context_sees_nothing(self, service):
        skill = _make_skill([ToolReference(tool_name="search")])

        result = await service.validate_tools_available(skill, user_context=None)

        assert result.mcp_servers_required == []

    async def test_admin_sees_every_server(self, service):
        skill = _make_skill([ToolReference(tool_name="search")])

        result = await service.validate_tools_available(skill, user_context=ADMIN)

        assert sorted(result.mcp_servers_required) == ["/hidden", "/public"]


class TestGetToolsWithServers:
    async def test_tool_mapped_to_servers(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {
                "server_name": "Filesystem",
                "tool_list": [{"name": "Read"}],
            },
        }
        mock_repo.get_all_states.return_value = {"/servers/fs": True}

        result = await service.get_tools_with_servers(
            [ToolReference(tool_name="Read")], user_context=ADMIN
        )

        assert len(result) == 1
        assert result[0]["tool_name"] == "Read"
        assert result[0]["servers"][0]["path"] == "/servers/fs"
        assert result[0]["servers"][0]["name"] == "Filesystem"
        assert result[0]["servers"][0]["is_enabled"] is True

    async def test_tool_not_found_has_empty_servers(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/servers/fs": {"server_name": "Filesystem", "tool_list": [{"name": "Read"}]},
        }
        mock_repo.get_all_states.return_value = {"/servers/fs": True}

        result = await service.get_tools_with_servers(
            [ToolReference(tool_name="Bash")], user_context=ADMIN
        )
        assert result[0]["servers"] == []

    async def test_inaccessible_server_is_left_out(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/public": {"server_name": "Public", "tool_list": [{"name": "search"}]},
            "/hidden": {"server_name": "Hidden", "tool_list": [{"name": "search"}]},
        }
        mock_repo.get_all_states.return_value = {"/public": True, "/hidden": True}

        result = await service.get_tools_with_servers(
            [ToolReference(tool_name="search")], user_context=_caller(["public"])
        )

        assert [s["path"] for s in result[0]["servers"]] == ["/public"]

    async def test_tool_outside_the_callers_tool_scope_is_left_out(self, service, mock_repo):
        mock_repo.list_all.return_value = {
            "/public": {"server_name": "Public", "tool_list": [{"name": "search"}]},
        }
        caller = _caller(["public"], tools={"public": {"other_tool"}})

        result = await service.get_tools_with_servers(
            [ToolReference(tool_name="search")], user_context=caller
        )

        assert result[0]["servers"] == []

    async def test_empty_tool_refs(self, service, mock_repo):
        result = await service.get_tools_with_servers([], user_context=ADMIN)
        assert result == []


class TestGetServerRepoLazyInit:
    async def test_lazy_init_uses_factory(self, monkeypatch):
        sentinel = AsyncMock()
        monkeypatch.setattr(
            "registry.services.tool_validation_service.get_server_repository",
            lambda: sentinel,
        )
        svc = ToolValidationService()
        assert svc._get_server_repo() is sentinel
        assert svc._get_server_repo() is sentinel


class TestSingleton:
    def test_returns_same_instance(self):
        first = get_tool_validation_service()
        second = get_tool_validation_service()
        assert first is second
