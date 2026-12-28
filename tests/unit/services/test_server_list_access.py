"""Unit tests for server_list_access, the one rule behind every server list and health feed."""

import pytest

from registry.auth.dependencies import _derive_user_context
from registry.services.visibility import ServerListAccess, server_list_access

VIEW_ALL = {
    "ui_permissions": {"view_all": ["all"]},
    "accessible_servers": [],
    "accessible_services": [],
}


def _ctx(
    servers: list,
    services: list,
) -> dict:
    """Return a non-admin context with the given server and list_service grants."""
    return {"is_admin": False, "accessible_servers": servers, "accessible_services": services}


@pytest.mark.unit
class TestServerListAccess:
    def test_admin_sees_every_server(self) -> None:
        access = server_list_access({"is_admin": True})
        assert access.sees_every_server
        assert access.allows("/anything")

    def test_view_all_sees_every_server_when_honored(self) -> None:
        assert server_list_access(VIEW_ALL, honor_view_all=True).allows("/anything")

    def test_view_all_ignored_by_default(self) -> None:
        access = server_list_access({**VIEW_ALL, **_ctx(["a"], ["a"])})
        assert access.allows("/a")
        assert not access.allows("/b")

    def test_list_service_all_sees_every_server(self) -> None:
        assert server_list_access(_ctx(["a"], ["all"])).allows("/b")

    def test_server_grant_all_sees_every_server(self) -> None:
        assert server_list_access(_ctx(["all"], ["a"])).allows("/b")

    def test_needs_both_server_and_list_grants(self) -> None:
        access = server_list_access(_ctx(["a"], ["b"]))
        assert not access.allows("/a")
        assert not access.allows("/b")

    def test_slash_variants_match(self) -> None:
        access = server_list_access(_ctx(["/a/"], ["a"]))
        assert access.allows("/a")
        assert access.allows("a/")

    def test_nested_paths_match(self) -> None:
        access = server_list_access(_ctx(["ai-registry/mcpgw"], ["/ai-registry/mcpgw/"]))
        assert access.allows("/ai-registry/mcpgw/")

    def test_wildcard_server_grant_still_needs_list_grant(self) -> None:
        access = server_list_access(_ctx(["*"], ["a"]))
        assert access.allows("/a")
        assert not access.allows("/b")

    @pytest.mark.parametrize(
        "context",
        [
            None,
            {},
            {"accessible_servers": "a", "accessible_services": "a"},
            {"accessible_servers": "all", "accessible_services": "all"},
            {"accessible_servers": [1, None], "accessible_services": [1, None]},
        ],
    )
    def test_missing_or_malformed_context_lists_nothing(
        self,
        context: dict | None,
    ) -> None:
        access = server_list_access(context)
        assert not access.sees_every_server
        assert not access.allows("/a")

    @pytest.mark.asyncio
    async def test_federation_static_context_lists_nothing(self) -> None:
        context = await _derive_user_context(
            username="peer",
            groups=[],
            scopes=[],
            auth_method="federation-static",
            provider="federation",
        )
        assert not server_list_access(context, honor_view_all=True).allows("/a")

    def test_equal_grants_hash_equal(self) -> None:
        first = server_list_access(_ctx(["a", "b"], ["b", "a"]))
        second = server_list_access(_ctx(["b", "a"], ["/a", "b/"]))
        assert first == second
        assert hash(first) == hash(second)
        assert len({first: 1, second: 2}) == 1

    def test_filter_paths_returns_new_dict(self) -> None:
        entries = {"/a": {"status": "healthy"}, "/b": {"status": "healthy"}}
        visible = server_list_access(_ctx(["a"], ["a"])).filter_paths(entries)
        assert visible == {"/a": {"status": "healthy"}}
        assert set(entries) == {"/a", "/b"}

    def test_default_access_lists_nothing(self) -> None:
        assert ServerListAccess().filter_paths({"/a": 1}) == {}
