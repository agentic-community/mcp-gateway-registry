"""The virtual server list and detail routes match what the tools route resolves.

A caller may list or read a virtual server without access to every backend it
draws tools from. The tools route resolves only the mappings the caller can
reach, and the list and detail routes cover the same mappings.
"""

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException

from registry.api.virtual_server_routes import (
    create_virtual_server,
    delete_virtual_server,
    get_virtual_server,
    get_virtual_server_tools,
    list_virtual_servers,
    toggle_virtual_server,
    update_virtual_server,
)
from registry.schemas.virtual_server_models import (
    CreateVirtualServerRequest,
    ToggleVirtualServerRequest,
    ToolMapping,
    ToolScopeOverride,
    UpdateVirtualServerRequest,
    VirtualServerConfig,
)
from registry.services.virtual_server_service import VirtualServerService

VS_PATH: str = "/virtual/bundle"

READER: dict = {
    "username": "alice",
    "is_admin": False,
    "groups": [],
    "scopes": [],
    "accessible_servers": ["public"],
    "accessible_tools": {"public": {"*"}},
    "ui_permissions": {"list_virtual_server": [VS_PATH]},
}

ADMIN: dict = {"username": "root", "is_admin": True, "groups": [], "scopes": []}

BACKENDS: dict[str, dict] = {
    "/public": {"server_name": "Public", "tool_list": [{"name": "search"}]},
    "/hidden": {"server_name": "Hidden", "tool_list": [{"name": "list_tables"}]},
}


def _config() -> VirtualServerConfig:
    return VirtualServerConfig(
        path=VS_PATH,
        server_name="bundle",
        tool_mappings=[
            ToolMapping(tool_name="search", backend_server_path="/public"),
            ToolMapping(tool_name="list_tables", backend_server_path="/hidden"),
        ],
    )


@pytest.fixture
def service():
    vs_repo = AsyncMock()
    vs_repo.list_all.return_value = [_config()]
    vs_repo.get.return_value = _config()
    server_repo = AsyncMock()
    server_repo.get.side_effect = lambda path: BACKENDS.get(path)
    with (
        patch(
            "registry.services.virtual_server_service.get_virtual_server_repository",
            return_value=vs_repo,
        ),
        patch(
            "registry.services.virtual_server_service.get_server_repository",
            return_value=server_repo,
        ),
    ):
        svc = VirtualServerService()
        with patch(
            "registry.api.virtual_server_routes.get_virtual_server_service",
            return_value=svc,
        ):
            yield svc


@pytest.mark.asyncio
async def test_list_names_only_accessible_backends(service):
    response = await list_virtual_servers(user_context=READER)

    assert response["virtual_servers"][0]["backend_paths"] == ["/public"]


@pytest.mark.asyncio
async def test_list_counts_only_visible_tools_and_backends(service):
    response = await list_virtual_servers(user_context=READER)

    summary = response["virtual_servers"][0]
    assert (summary["tool_count"], summary["backend_count"]) == (1, 1)


@pytest.mark.asyncio
async def test_list_gives_admins_every_backend(service):
    response = await list_virtual_servers(user_context=ADMIN)

    assert sorted(response["virtual_servers"][0]["backend_paths"]) == ["/hidden", "/public"]


@pytest.mark.asyncio
async def test_detail_drops_mappings_on_inaccessible_backends(service):
    config = await get_virtual_server(user_context=READER, vs_path="bundle")

    assert [m.backend_server_path for m in config.tool_mappings] == ["/public"]


@pytest.mark.asyncio
async def test_detail_gives_admins_every_mapping(service):
    """Admins edit virtual servers, and the form saves the mappings back."""
    config = await get_virtual_server(user_context=ADMIN, vs_path="bundle")

    assert len(config.tool_mappings) == 2


@pytest.mark.asyncio
async def test_detail_gives_the_admin_group_every_mapping(service):
    """The same admin signals that may edit a virtual server see all of it."""
    caller = {**READER, "groups": ["mcp-registry-admin"]}

    config = await get_virtual_server(user_context=caller, vs_path="bundle")

    assert len(config.tool_mappings) == 2


VIEWER: dict = {
    "username": "viewer",
    "is_admin": False,
    "groups": [],
    "scopes": [],
    "accessible_servers": [],
    "accessible_tools": {},
    "ui_permissions": {"view_all": ["all"]},
}


def _guarded_config() -> VirtualServerConfig:
    """The bundle, with its /hidden tool behind a scope the viewer lacks."""
    return _config().model_copy(
        update={
            "tool_scope_overrides": [
                ToolScopeOverride(tool_alias="list_tables", required_scopes=["dba"])
            ]
        }
    )


@pytest.fixture
def guarded_service(service):
    service._repo.list_all.return_value = [_guarded_config()]
    service._repo.get.return_value = _guarded_config()
    return service


@pytest.mark.asyncio
async def test_list_gives_view_all_every_mapping(guarded_service):
    response = await list_virtual_servers(user_context=VIEWER)

    summary = response["virtual_servers"][0]
    assert (summary["tool_count"], summary["backend_count"]) == (2, 2)


@pytest.mark.asyncio
async def test_detail_gives_view_all_every_mapping(guarded_service):
    config = await get_virtual_server(user_context=VIEWER, vs_path="bundle")

    assert [m.tool_name for m in config.tool_mappings] == ["search", "list_tables"]
    assert [o.tool_alias for o in config.tool_scope_overrides] == ["list_tables"]


@pytest.mark.asyncio
async def test_tools_route_gives_view_all_no_scope_guarded_tool(guarded_service):
    """Unchanged: the tools route drops a scope-guarded tool for a view_all holder."""
    response = await get_virtual_server_tools(user_context=VIEWER, vs_path="bundle")

    assert [t["name"] for t in response["tools"]] == ["search"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["create", "update", "delete", "toggle"])
async def test_view_all_gets_no_write(guarded_service, route):
    request = AsyncMock()
    with pytest.raises(HTTPException) as exc_info:
        if route == "create":
            await create_virtual_server(
                http_request=request,
                request=CreateVirtualServerRequest(server_name="x", tool_mappings=[]),
                user_context=VIEWER,
            )
        elif route == "update":
            await update_virtual_server(
                http_request=request,
                request=UpdateVirtualServerRequest(description="x"),
                user_context=VIEWER,
                vs_path="bundle",
            )
        elif route == "delete":
            await delete_virtual_server(http_request=request, user_context=VIEWER, vs_path="bundle")
        else:
            await toggle_virtual_server(
                http_request=request,
                request=ToggleVirtualServerRequest(enabled=False),
                user_context=VIEWER,
                vs_path="bundle",
            )

    assert exc_info.value.status_code == 403
