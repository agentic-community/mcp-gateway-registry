"""Two accounts with the same username must not share virtual server ownership.

A virtual server's only owner check is the tool access listing's owner view
(TOOL_ACCESS_OWNER_VIEW=owned), which keeps the rows of servers and virtual
servers the caller owns. MCP server rows follow the same rule.
"""

import time
from typing import Any
from unittest.mock import patch

import pytest

from registry.auth import ownership
from registry.schemas.tool_access_models import (
    AccessSummary,
    ToolAccessRow,
)
from registry.services import tool_access_service
from registry.services.tool_access_service import (
    BuiltRow,
    ListingData,
    _server_owner,
)

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]


@pytest.fixture(autouse=True)
def _fresh_state():
    """Fresh warn-log map and listing cache for each test."""
    ownership._last_warned.clear()
    tool_access_service.clear_cache()
    yield
    ownership._last_warned.clear()
    tool_access_service.clear_cache()


def _ctx(
    username: str = "dana",
    account_id: str | None = DANA_ID,
) -> dict[str, Any]:
    """A non-admin caller."""
    return {
        "username": username,
        "is_admin": False,
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
    }


def _row(
    path: str,
    server_type: str,
) -> ToolAccessRow:
    """One listing row."""
    return ToolAccessRow(
        tool_name="search",
        server_name=path.strip("/"),
        server_path=path,
        server_type=server_type,
        enabled=True,
        can_see=AccessSummary(),
        can_call=AccessSummary(),
    )


def _listing(
    owner_id: str | None,
) -> ListingData:
    """A virtual server and an MCP server, both owned by dana."""
    return ListingData(
        rows=[
            BuiltRow(_row("/virtual/dana-tools", "virtual"), owner="dana", owner_id=owner_id),
            BuiltRow(_row("/dana-server/", "mcp"), owner="dana", owner_id=owner_id),
        ],
        groups={},
    )


async def _owned_paths(
    owner_id: str | None,
    caller: dict[str, Any],
    mode: str,
) -> list[str]:
    """Return the row paths build_listing keeps for this caller."""
    tool_access_service._cache = (time.monotonic(), _listing(owner_id))
    with patch(MODE_SETTING, mode):
        data = await tool_access_service.build_listing(user_context=caller)
    return [built.row.server_path for built in data.rows]


@pytest.mark.unit
@pytest.mark.asyncio
class TestOwnerView:
    """build_listing keeps the caller's own rows by account id."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_owner_account(self, mode):
        paths = await _owned_paths(DANA_ID, _ctx("dana.smith"), mode)
        assert paths == ["/virtual/dana-tools", "/dana-server/"]

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_same_name_other_account(self, mode):
        assert await _owned_paths(DANA_ID, _ctx(account_id=OTHER_DANA_ID), mode) == []

    @pytest.mark.parametrize(("mode", "count"), [("legacy", 2), ("warn", 2), ("strict", 0)])
    async def test_legacy_rows(self, mode, count):
        paths = await _owned_paths(None, _ctx(account_id=OTHER_DANA_ID), mode)
        assert len(paths) == count

    async def test_no_filter_without_context(self):
        tool_access_service._cache = (time.monotonic(), _listing(DANA_ID))
        data = await tool_access_service.build_listing()
        assert len(data.rows) == 2


@pytest.mark.unit
class TestServerOwner:
    """A peer or catalog server has no local owner in the listing."""

    def test_local_server(self):
        server = {"path": "/s", "registered_by": "dana", "owner_id": DANA_ID}
        assert _server_owner(server) == ("dana", DANA_ID)

    @pytest.mark.parametrize(
        "extra",
        [{"sync_metadata": {"is_federated": True}}, {"source": "anthropic"}],
    )
    def test_external_server(self, extra):
        server = {"path": "/s", "registered_by": "dana", "owner_id": DANA_ID, **extra}
        assert _server_owner(server) == (None, None)
