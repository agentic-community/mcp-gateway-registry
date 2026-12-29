"""Two accounts with the same username must not share custom entity ownership.

Covers the list filter (built for the database) in each mode, the
post-query warn report, the single-record read and write checks, and the
shared search visibility check.
"""

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from registry.api.custom_entity_visibility import (
    _build_visibility_filter,
    _require_owner_or_admin,
    _user_can_view,
    report_name_matched_records,
)
from registry.auth import ownership
from registry.schemas.custom_entity_models import CustomEntityRecord
from registry.services.visibility import user_can_access_custom_entity

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
NAME_MATCH_COUNTER: str = "registry.auth.ownership.registry_owner_name_match_total"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


def _ctx(
    username: str = "dana",
    account_id: str | None = DANA_ID,
    is_admin: bool = False,
) -> dict[str, Any]:
    """A custom entity caller."""
    return {
        "username": username,
        "is_admin": is_admin,
        "groups": ["g1"],
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
    }


def _record(
    owner_id: str | None = DANA_ID,
    visibility: str = "private",
) -> CustomEntityRecord:
    """A record owned by dana."""
    return CustomEntityRecord(
        path="/thing/0001",
        entity_type="thing",
        name="r",
        visibility=visibility,
        owner="dana",
        owner_id=owner_id,
    )


def _private_clauses(
    caller: dict[str, Any],
) -> list[dict[str, Any]]:
    """The private-visibility clauses of the list filter."""
    clauses = _build_visibility_filter(caller)["$or"]
    return [clause for clause in clauses if clause.get("visibility") == "private"]


@pytest.mark.unit
class TestListFilter:
    """The database filter applies the same rule as is_owner."""

    @pytest.mark.parametrize("mode", ["legacy", "warn"])
    def test_id_and_legacy_name_clauses(self, mode):
        with patch(MODE_SETTING, mode):
            clauses = _private_clauses(_ctx())
        assert clauses == [
            {"visibility": "private", "owner_id": DANA_ID},
            {"visibility": "private", "owner_id": None, "owner": "dana"},
        ]

    def test_strict_has_no_name_clause(self):
        with patch(MODE_SETTING, "strict"):
            clauses = _private_clauses(_ctx())
        assert clauses == [{"visibility": "private", "owner_id": DANA_ID}]

    def test_id_less_caller_in_strict_sees_no_private_records(self):
        with patch(MODE_SETTING, "strict"):
            assert _private_clauses(_ctx(account_id=None)) == []

    def test_public_and_group_clauses_unchanged(self):
        with patch(MODE_SETTING, "strict"):
            clauses = _build_visibility_filter(_ctx())["$or"]
        assert {"visibility": "public"} in clauses
        assert {"visibility": "group-restricted", "allowed_groups": {"$in": ["g1"]}} in clauses

    def test_admin_unrestricted(self):
        assert _build_visibility_filter(_ctx(is_admin=True)) is None


@pytest.mark.unit
class TestPostQueryReport:
    """warn mode reports private records the list returned by name."""

    def test_warn_reports_legacy_private_records(self, caplog: pytest.LogCaptureFixture):
        records = [_record(owner_id=None), _record(), _record(owner_id=None, visibility="public")]
        with (
            patch(MODE_SETTING, "warn"),
            patch(NAME_MATCH_COUNTER) as counter,
            caplog.at_level(logging.WARNING, logger="registry.auth.ownership"),
        ):
            report_name_matched_records(records, _ctx(account_id=OTHER_DANA_ID))
        counter.labels.assert_called_once_with(entity_type="custom_entity", action="read")
        assert "path=/thing/0001" in caplog.text

    @pytest.mark.parametrize("mode", ["legacy", "strict"])
    def test_other_modes_report_nothing(self, mode):
        with patch(MODE_SETTING, mode), patch(NAME_MATCH_COUNTER) as counter:
            report_name_matched_records([_record(owner_id=None)], _ctx())
        counter.labels.assert_not_called()

    @pytest.mark.asyncio
    async def test_list_records_reports(self):
        from registry.services.custom_entity_service import CustomEntityService

        service = CustomEntityService()
        types = MagicMock()
        types.cache.get_for_read = AsyncMock(return_value=MagicMock())
        entities = MagicMock()
        entities.list_paginated = AsyncMock(return_value=[_record(owner_id=None)])
        entities.count = AsyncMock(return_value=1)
        service._types = types
        service._entities = entities
        with (
            patch(MODE_SETTING, "warn"),
            patch(NAME_MATCH_COUNTER) as counter,
        ):
            items, total = await service.list_records("thing", 0, 10, _ctx())
        assert total == 1
        counter.labels.assert_called_once_with(entity_type="custom_entity", action="read")


@pytest.mark.unit
class TestSingleRecordChecks:
    """_user_can_view (reads and writes) and _require_owner_or_admin."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_id_record(self, mode):
        with patch(MODE_SETTING, mode):
            assert _user_can_view(_record(), _ctx("dana.smith"))
            assert not _user_can_view(_record(), _ctx(account_id=OTHER_DANA_ID))
            _require_owner_or_admin(_record(), _ctx("dana.smith"))
            with pytest.raises(HTTPException) as refused:
                _require_owner_or_admin(_record(), _ctx(account_id=OTHER_DANA_ID))
        assert refused.value.status_code == 403
        assert "dana" not in str(refused.value.detail)

    def test_legacy_record_per_mode(self):
        caller = _ctx(account_id=OTHER_DANA_ID)
        for mode, expected in (("legacy", True), ("warn", True), ("strict", False)):
            with patch(MODE_SETTING, mode):
                assert _user_can_view(_record(owner_id=None), caller) is expected

    def test_admin_allowed(self):
        admin = _ctx("root", "kc-sub-root", is_admin=True)
        with patch(MODE_SETTING, "strict"):
            assert _user_can_view(_record(owner_id=None), admin)
            _require_owner_or_admin(_record(owner_id=None), admin)


@pytest.mark.unit
@pytest.mark.asyncio
class TestSearchVisibility:
    """The search branch's check takes the hit's owner_id."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    async def test_id_record(self, mode):
        with patch(MODE_SETTING, mode):
            assert await user_can_access_custom_entity(
                "private", "dana", [], _ctx("dana.smith"), owner_id=DANA_ID
            )
            assert not await user_can_access_custom_entity(
                "private", "dana", [], _ctx(account_id=OTHER_DANA_ID), owner_id=DANA_ID
            )

    async def test_owner_id_is_required(self):
        with pytest.raises(TypeError):
            await user_can_access_custom_entity("private", "dana", [], _ctx())
