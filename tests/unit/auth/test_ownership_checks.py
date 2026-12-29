"""Unit tests for the ownership checks in registry.auth.ownership.

A record with an owner_id is matched by account id in every mode. A record
without one follows OWNERSHIP_ID_MATCH_MODE, and a name match never writes.
"""

import logging
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st

from registry.auth import ownership
from registry.auth.ownership import (
    is_owner,
    is_owner_or_admin,
    name_match_allowed,
    owner_fields_match,
    owner_matches,
    owner_query_clauses,
)
from registry.core.config import settings
from registry.schemas.agent_models import AgentCard

DANA_ID: str = "kc-sub-dana-original"
OTHER_DANA_ID: str = "kc-sub-dana-different-person"
NAME_MATCH_COUNTER: str = "registry.auth.ownership.registry_owner_name_match_total"
CHECK_COUNTER: str = "registry.auth.ownership.registry_owner_check_total"
ALL_MODES: list[str] = ["legacy", "warn", "strict"]
NAME_MODES: list[str] = ["legacy", "warn"]


def _context(
    username: str = "dana",
    egress_user: Any = DANA_ID,
    auth_method: str = "keycloak",
    is_admin: bool = False,
    login_provider: str = "keycloak",
) -> dict[str, Any]:
    """A user context shaped like the one the registry builds for a request."""
    return {
        "username": username,
        "auth_method": auth_method,
        "egress_user": egress_user,
        "is_admin": is_admin,
        "login_provider": login_provider,
        "provider": "oauth2",
    }


def _server(
    owner_id: Any = DANA_ID,
    registered_by: Any = "dana",
    **extra: Any,
) -> dict[str, Any]:
    """A stored server record."""
    record = {"path": "/dana-service", "registered_by": registered_by, "owner_id": owner_id}
    record.update(extra)
    return record


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


@pytest.fixture
def set_mode(monkeypatch: pytest.MonkeyPatch):
    """Set OWNERSHIP_ID_MATCH_MODE on the settings object for one test."""

    def _set(mode: str) -> None:
        monkeypatch.setattr(settings, "ownership_id_match_mode", mode)

    return _set


@pytest.mark.unit
class TestRecordWithOwnerId:
    """A stored id decides alone, in every mode."""

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_owner_account_matches(self, set_mode, mode: str):
        set_mode(mode)
        assert is_owner(_server(), _context(), entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_owner_account_matches_after_rename(self, set_mode, mode: str):
        set_mode(mode)
        renamed = _context(username="dana.smith")
        assert is_owner(_server(), renamed, entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_other_account_with_same_name_refused(self, set_mode, mode: str):
        set_mode(mode)
        other = _context(egress_user=OTHER_DANA_ID)
        assert not is_owner(_server(), other, entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", ALL_MODES)
    @pytest.mark.parametrize(
        "caller",
        [
            _context(egress_user=""),
            _context(auth_method="network-trusted"),
            _context(egress_user="name:github:dana"),
            {"username": "dana"},
        ],
    )
    def test_id_less_caller_never_matches_id_record(self, set_mode, mode: str, caller):
        set_mode(mode)
        assert not is_owner(_server(), caller, entity_type="server", action="modify")

    @pytest.mark.parametrize("stored", ["", 42, ["kc-sub"], "name:keycloak:dana"])
    def test_malformed_stored_id_refuses(self, set_mode, stored: Any):
        set_mode("legacy")
        caller = _context(egress_user=stored if isinstance(stored, str) else DANA_ID)
        assert not is_owner(_server(owner_id=stored), caller, entity_type="server", action="modify")

    def test_provider_never_changes_decision(self, set_mode):
        set_mode("strict")
        record = _server(owner_provider="keycloak")
        first = _context(login_provider="keycloak")
        second = _context(login_provider="entra")
        second["provider"] = "entra"
        assert is_owner(record, first, entity_type="server", action="modify")
        assert is_owner(record, second, entity_type="server", action="modify")

    def test_reads_pydantic_models(self, set_mode):
        set_mode("strict")
        card = AgentCard(
            name="a",
            description="d",
            version="1.0.0",
            url="https://agent.example.com",
            path="/agents/a",
            registered_by="dana",
            owner_id=DANA_ID,
        )
        assert is_owner(card, _context(), entity_type="agent", action="modify")
        other = _context(egress_user=OTHER_DANA_ID)
        assert not is_owner(card, other, entity_type="agent", action="modify")


@pytest.mark.unit
class TestRecordWithoutOwnerId:
    """A legacy record follows the mode."""

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_name_matches_outside_strict(self, set_mode, mode: str):
        set_mode(mode)
        assert is_owner(_server(owner_id=None), _context(), entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_missing_owner_id_key_is_legacy(self, set_mode, mode: str):
        set_mode(mode)
        record = {"path": "/x", "registered_by": "dana"}
        assert is_owner(record, _context(), entity_type="server", action="modify")

    def test_strict_refuses(self, set_mode):
        set_mode("strict")
        assert not is_owner(
            _server(owner_id=None), _context(), entity_type="server", action="modify"
        )

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_other_name_refused(self, set_mode, mode: str):
        set_mode(mode)
        caller = _context(username="bob")
        assert not is_owner(_server(owner_id=None), caller, entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", ALL_MODES)
    @pytest.mark.parametrize("stored_name", [None, "", 7])
    def test_no_usable_name_refused(self, set_mode, mode: str, stored_name: Any):
        set_mode(mode)
        record = _server(owner_id=None, registered_by=stored_name)
        assert not is_owner(record, _context(), entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_empty_caller_name_refused(self, set_mode, mode: str):
        set_mode(mode)
        record = _server(owner_id=None, registered_by="")
        assert not is_owner(record, _context(username=""), entity_type="server", action="read")

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_name_match_writes_nothing(self, set_mode, mode: str):
        set_mode(mode)
        record = _server(owner_id=None)
        before = dict(record)
        is_owner(record, _context(), entity_type="server", action="modify")
        assert record == before

    @pytest.mark.parametrize("mode", ["stric", "", "true"])
    def test_unknown_mode_refuses_name_match(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        mode: str,
    ):
        monkeypatch.setattr(settings, "ownership_id_match_mode", mode)
        with caplog.at_level(logging.ERROR, logger="registry.auth.ownership"):
            matched = is_owner(
                _server(owner_id=None), _context(), entity_type="server", action="modify"
            )
        assert matched is False
        assert "unknown value" in caplog.text

    def test_unknown_mode_keeps_id_match(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(settings, "ownership_id_match_mode", "stric")
        assert is_owner(_server(), _context(), entity_type="server", action="modify")


@pytest.mark.unit
class TestWarnReporting:
    """warn logs and counts each name match; legacy is silent."""

    def test_warn_mode_logs_and_counts(self, set_mode, caplog: pytest.LogCaptureFixture):
        set_mode("warn")
        with (
            patch(NAME_MATCH_COUNTER) as counter,
            caplog.at_level(logging.WARNING, logger="registry.auth.ownership"),
        ):
            is_owner(_server(owner_id=None), _context(), entity_type="server", action="delete")
        counter.labels.assert_called_once_with(entity_type="server", action="delete")
        counter.labels.return_value.inc.assert_called_once_with()
        lines = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert len(lines) == 1
        for expected in ("entity_type=server", "path=/dana-service", "username=dana"):
            assert expected in lines[0]
        assert "action=delete" in lines[0]

    def test_warn_log_suppressed_within_hour(
        self,
        set_mode,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ):
        set_mode("warn")
        clock = [1000.0]
        monkeypatch.setattr(ownership.time, "monotonic", lambda: clock[0])
        with (
            patch(NAME_MATCH_COUNTER) as counter,
            caplog.at_level(logging.WARNING, logger="registry.auth.ownership"),
        ):
            for _ in range(3):
                is_owner(_server(owner_id=None), _context(), entity_type="server", action="read")
            clock[0] += ownership.WARN_LOG_INTERVAL_SECONDS + 1
            is_owner(_server(owner_id=None), _context(), entity_type="server", action="read")
        assert counter.labels.return_value.inc.call_count == 4
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 2

    def test_warn_log_key_includes_action(self, set_mode, caplog: pytest.LogCaptureFixture):
        set_mode("warn")
        with caplog.at_level(logging.WARNING, logger="registry.auth.ownership"):
            is_owner(_server(owner_id=None), _context(), entity_type="server", action="read")
            is_owner(_server(owner_id=None), _context(), entity_type="server", action="modify")
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2

    def test_warn_log_map_bounded(self, set_mode, monkeypatch: pytest.MonkeyPatch):
        set_mode("warn")
        monkeypatch.setattr(ownership, "WARN_LOG_MAX_KEYS", 3)
        for index in range(5):
            record = _server(owner_id=None, path=f"/s{index}")
            is_owner(record, _context(), entity_type="server", action="read")
            assert len(ownership._last_warned) <= 3

    def test_legacy_mode_is_silent(self, set_mode, caplog: pytest.LogCaptureFixture):
        set_mode("legacy")
        with (
            patch(NAME_MATCH_COUNTER) as counter,
            caplog.at_level(logging.WARNING, logger="registry.auth.ownership"),
        ):
            assert is_owner(_server(owner_id=None), _context(), entity_type="server", action="read")
        counter.labels.assert_not_called()
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    def test_id_match_is_not_reported(self, set_mode):
        set_mode("warn")
        with patch(NAME_MATCH_COUNTER) as counter:
            is_owner(_server(), _context(), entity_type="server", action="read")
        counter.labels.assert_not_called()

    def test_warn_log_never_has_the_account_id(
        self,
        set_mode,
        caplog: pytest.LogCaptureFixture,
    ):
        set_mode("warn")
        with caplog.at_level(logging.DEBUG, logger="registry.auth.ownership"):
            is_owner(_server(owner_id=None), _context(), entity_type="server", action="read")
        assert DANA_ID not in caplog.text


@pytest.mark.unit
class TestCheckCounter:
    """registry_owner_check_total counts every decision by entity type and result."""

    @pytest.mark.parametrize(
        ("record", "context", "result"),
        [
            (_server(), _context(), "owner_id"),
            (_server(owner_id=None), _context(), "owner_name"),
            (_server(), _context(egress_user=OTHER_DANA_ID), "denied"),
            (_server(), _context(is_admin=True, egress_user=OTHER_DANA_ID), "admin"),
        ],
    )
    def test_result_label(self, set_mode, record, context, result: str):
        set_mode("warn")
        with patch(CHECK_COUNTER) as counter:
            is_owner_or_admin(record, context, entity_type="skill", action="modify")
        counter.labels.assert_called_once_with(entity_type="skill", result=result)


@pytest.mark.unit
class TestExternalAndAdmin:
    """Peer and catalog copies have no local owner; admins always pass."""

    @pytest.mark.parametrize(
        "extra",
        [
            {"sync_metadata": {"is_federated": True}},
            {"source": "anthropic"},
            {"source": "agentcore"},
            {"source": "asor"},
        ],
    )
    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_external_records_never_owned(self, set_mode, mode: str, extra: dict):
        set_mode(mode)
        record = _server(**extra)
        assert not is_owner(record, _context(), entity_type="server", action="modify")
        assert not is_owner(
            _server(owner_id=None, **extra), _context(), entity_type="server", action="modify"
        )

    @pytest.mark.parametrize("value", [["asor-federation"], {"source": "x"}, 5])
    def test_malformed_name_and_source_refuse_without_error(self, set_mode, value: Any):
        set_mode("legacy")
        record = _server(owner_id=None, registered_by=value, source=value)
        caller = _context(username=value)
        assert not is_owner(record, caller, entity_type="server", action="modify")

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_system_owner_name_never_matches(self, set_mode, mode: str):
        set_mode(mode)
        record = _server(owner_id=None, registered_by="asor-federation")
        caller = _context(username="asor-federation")
        assert not is_owner(record, caller, entity_type="agent", action="modify")

    @pytest.mark.parametrize("mode", ALL_MODES)
    def test_admin_bypass_unchanged(self, set_mode, mode: str):
        set_mode(mode)
        admin = _context(username="root", egress_user="kc-sub-root", is_admin=True)
        for record in (
            _server(),
            _server(owner_id=None),
            _server(owner_id=None, registered_by=None),
        ):
            assert is_owner_or_admin(record, admin, entity_type="server", action="modify")

    def test_admin_is_not_an_owner(self, set_mode):
        set_mode("strict")
        admin = _context(username="root", egress_user="kc-sub-root", is_admin=True)
        assert not is_owner(_server(), admin, entity_type="server", action="modify")

    def test_view_all_is_not_an_owner(self, set_mode):
        set_mode("strict")
        reader = _context(username="ro", egress_user="kc-sub-ro")
        reader["ui_permissions"] = {"view_all": ["all"]}
        assert not is_owner_or_admin(_server(), reader, entity_type="server", action="read")

    def test_missing_context_refused(self, set_mode):
        set_mode("legacy")
        assert not is_owner_or_admin(
            _server(owner_id=None), None, entity_type="server", action="read"
        )


@pytest.mark.unit
class TestPrimitives:
    """owner_matches, owner_fields_match and name_match_allowed."""

    def test_owner_matches_uses_bare_values(self, set_mode):
        set_mode("warn")
        kwargs = {"entity_type": "agent", "path": "/a", "action": "modify"}
        assert owner_matches(DANA_ID, "dana", DANA_ID, "someone", **kwargs)
        assert not owner_matches(DANA_ID, "dana", OTHER_DANA_ID, "dana", **kwargs)
        assert not owner_matches(DANA_ID, "dana", None, "dana", **kwargs)
        assert not owner_matches(DANA_ID, "dana", "name:dana", "dana", **kwargs)
        assert owner_matches(None, "dana", None, "dana", **kwargs)

    def test_owner_fields_match_reads_context(self, set_mode):
        set_mode("strict")
        kwargs = {"entity_type": "skill", "path": "/s", "action": "read"}
        assert owner_fields_match(DANA_ID, "dana", _context(), **kwargs)
        assert not owner_fields_match(None, "dana", _context(), **kwargs)

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [("legacy", True), ("warn", True), ("strict", False), ("stric", False)],
    )
    def test_name_match_allowed(self, monkeypatch: pytest.MonkeyPatch, mode: str, expected: bool):
        monkeypatch.setattr(settings, "ownership_id_match_mode", mode)
        assert name_match_allowed() is expected


@pytest.mark.unit
class TestOwnerQueryClauses:
    """Database clauses for list queries follow the same rule."""

    @pytest.mark.parametrize("mode", NAME_MODES)
    def test_id_and_legacy_name_outside_strict(self, set_mode, mode: str):
        set_mode(mode)
        assert owner_query_clauses("owner", _context()) == [
            {"owner_id": DANA_ID},
            {"owner_id": None, "owner": "dana"},
        ]

    def test_id_only_in_strict(self, set_mode):
        set_mode("strict")
        assert owner_query_clauses("owner", _context()) == [{"owner_id": DANA_ID}]

    def test_unknown_mode_has_no_name_clause(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr(settings, "ownership_id_match_mode", "stric")
        assert owner_query_clauses("owner", _context()) == [{"owner_id": DANA_ID}]

    def test_id_less_caller_gets_name_clause_only(self, set_mode):
        set_mode("warn")
        caller = _context(auth_method="network-trusted")
        assert owner_query_clauses("registered_by", caller) == [
            {"owner_id": None, "registered_by": "dana"},
        ]

    @pytest.mark.parametrize("username", ["", None, "asor-federation"])
    def test_unusable_name_gets_no_name_clause(self, set_mode, username: Any):
        set_mode("legacy")
        caller = _context(egress_user="", username=username)
        assert owner_query_clauses("owner", caller) == []

    def test_no_context(self, set_mode):
        set_mode("legacy")
        assert owner_query_clauses("owner", None) == []


_IDS = st.text(alphabet="abcdef0123456789-", min_size=1, max_size=12)
_NAMES = st.text(alphabet="abcxyz.", min_size=1, max_size=6)


@pytest.mark.unit
class TestProperties:
    """Property checks over generated ids and names."""

    @hypothesis_settings(max_examples=200, deadline=None)
    @given(
        stored_id=_IDS,
        caller_id=_IDS,
        name=_NAMES,
        mode=st.sampled_from(ALL_MODES),
    )
    def test_property_distinct_ids_never_own_each_other(
        self,
        stored_id: str,
        caller_id: str,
        name: str,
        mode: str,
    ):
        with patch.object(settings, "ownership_id_match_mode", mode):
            matched = owner_matches(
                stored_id, name, caller_id, name, entity_type="server", path="/p", action="read"
            )
        assert matched is (stored_id == caller_id)

    @hypothesis_settings(max_examples=200, deadline=None)
    @given(
        stored_name=_NAMES,
        caller_name=_NAMES,
        caller_id=st.one_of(st.none(), _IDS),
        mode=st.sampled_from(ALL_MODES),
    )
    def test_property_name_decides_only_legacy_outside_strict(
        self,
        stored_name: str,
        caller_name: str,
        caller_id: str | None,
        mode: str,
    ):
        with patch.object(settings, "ownership_id_match_mode", mode):
            matched = owner_matches(
                None,
                stored_name,
                caller_id,
                caller_name,
                entity_type="server",
                path="/p",
                action="read",
            )
        assert matched is (mode != "strict" and stored_name == caller_name)
