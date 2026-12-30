"""Deleting a user keeps their records, lists them, and removes their group row."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from registry.api import management_routes
from registry.services import ownership_service
from tests.unit.services.fake_owner_collections import FakeDatabase

ALICE_ID: str = "kc-sub-alice-original"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
ADMIN: dict[str, Any] = {"username": "admin", "is_admin": True}


def _seed(
    db: FakeDatabase,
) -> None:
    db.base("mcp_servers").docs.extend(
        [
            {
                "_id": "/alice-owned",
                "registered_by": "alice",
                "owner_id": ALICE_ID,
                "is_enabled": True,
            },
            {"_id": "/alice-legacy", "registered_by": "alice", "is_enabled": False},
            {"_id": "/alice-peer", "registered_by": "alice", "sync_metadata": {"peer": "p"}},
            {"_id": "/bob-tools", "registered_by": "bob"},
        ]
    )
    db["idp_user_groups"].docs.append({"username": "Alice", "groups": ["team-a"]})


@pytest.fixture
def fake_db():
    """A seeded fake database for both the route and the ownership service."""
    db = FakeDatabase()
    _seed(db)
    with (
        patch.object(management_routes, "get_documentdb_client", AsyncMock(return_value=db)),
        patch.object(ownership_service, "get_documentdb_client", AsyncMock(return_value=db)),
        patch.object(
            management_routes.admin_safety, "assert_not_last_admin", AsyncMock(return_value=None)
        ),
        patch(MODE_SETTING, "warn"),
    ):
        yield db


def _iam(
    delete: AsyncMock,
) -> MagicMock:
    iam = MagicMock()
    iam.delete_user = delete
    return iam


async def _delete(
    username: str,
    iam: MagicMock,
) -> tuple[Any, MagicMock]:
    request = MagicMock()
    with patch.object(management_routes, "get_iam_manager", return_value=iam):
        result = await management_routes.management_delete_user(username, request, ADMIN)
    return result, request


@pytest.mark.unit
@pytest.mark.asyncio
class TestDeleteUserAssets:
    """management_delete_user with owned records and a group row."""

    async def test_delete_succeeds_and_lists_owned_assets(self, fake_db):
        result, request = await _delete("alice", _iam(AsyncMock(return_value=True)))
        listed = {(asset.path, asset.state, asset.owner_id) for asset in result.owned_assets}
        assert listed == {("/alice-owned", "verified", ALICE_ID), ("/alice-legacy", "legacy", None)}
        assert result.group_store_row_removed is True
        assert fake_db["idp_user_groups"].docs == []
        audit = request.state.audit_action
        assert audit["metadata"] == {"owned_assets": 2, "group_store_row_removed": True}

    async def test_assets_are_kept_unchanged(self, fake_db):
        before = [dict(doc) for doc in fake_db.base("mcp_servers").docs]
        await _delete("alice", _iam(AsyncMock(return_value=True)))
        assert fake_db.base("mcp_servers").docs == before
        assert fake_db.base("mcp_servers").writes == []

    async def test_strict_lists_only_records_with_an_owner_id(self, fake_db):
        with patch(MODE_SETTING, "strict"):
            result, _ = await _delete("alice", _iam(AsyncMock(return_value=True)))
        assert [asset.path for asset in result.owned_assets] == ["/alice-owned"]

    async def test_pingfederate_still_runs_the_cleanups(self, fake_db):
        iam = _iam(AsyncMock(side_effect=NotImplementedError("cannot delete users")))
        result, request = await _delete("alice", iam)
        assert result.group_store_row_removed is True
        assert request.state.audit_action["idp_skip_reason"] == "not_implemented"

    async def test_group_row_only_delete_is_not_a_400(self, fake_db):
        iam = _iam(AsyncMock(side_effect=Exception("User not found")))
        result, request = await _delete("ALICE", iam)
        assert result.group_store_row_removed is True
        assert request.state.audit_action["idp_skip_reason"] == "not_found"

    async def test_nothing_to_delete_is_a_400(self, fake_db):
        iam = _iam(AsyncMock(side_effect=Exception("User not found")))
        with pytest.raises(HTTPException) as caught:
            await _delete("zed", iam)
        assert caught.value.status_code == 400

    async def test_listing_failure_does_not_block_the_delete(self, fake_db):
        with patch.object(
            ownership_service,
            "assets_owned_by_name",
            AsyncMock(side_effect=RuntimeError("db down")),
        ):
            result, _ = await _delete("alice", _iam(AsyncMock(return_value=True)))
        assert result.owned_assets == []
        assert result.deleted is True

    async def test_user_without_assets_gets_an_empty_list(self, fake_db):
        result, _ = await _delete("carol", _iam(AsyncMock(return_value=True)))
        assert result.owned_assets == []
        assert result.group_store_row_removed is False
