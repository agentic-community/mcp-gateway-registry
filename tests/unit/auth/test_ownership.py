"""Unit tests for registry.auth.ownership: recording an asset's owner account id."""

import logging
from typing import Any

import pytest

from registry.auth.ownership import (
    OwnershipState,
    caller_owner_id,
    caller_owner_provider,
    clear_owner_fields,
    is_external_record,
    legacy_owner_name,
    owner_fields_for_create,
    ownership_state,
    record_owner_id,
    strip_owner_fields,
    submitter_fields_for_create,
)
from registry.schemas.agent_models import AgentCard

KEYCLOAK_SUB: str = "6f1c2b9e-0d7e-4f5a-9a51-2c1e3f7d8b10"


def _context(
    auth_method: str = "oauth2",
    egress_user: Any = KEYCLOAK_SUB,
    login_provider: Any = "keycloak",
    username: str = "dana",
    provider: str = "oauth2",
) -> dict[str, Any]:
    """Build a user context shaped like the one _derive_user_context returns."""
    return {
        "username": username,
        "auth_method": auth_method,
        "provider": provider,
        "login_provider": login_provider,
        "egress_user": egress_user,
    }


@pytest.mark.unit
class TestCallerOwnerId:
    """caller_owner_id takes the id from vault_principal and nothing else."""

    @pytest.mark.parametrize(
        ("auth_method", "egress_user"),
        [
            ("oauth2", KEYCLOAK_SUB),
            ("keycloak", KEYCLOAK_SUB),
            ("entra", "AAAAAAAAAAAAAAAAAAAAAIkzqFVrSaSaFHy782bbtaQ"),
            ("okta", "00u1abcdEFGHijkl5d7"),
            ("cognito", "a1b2c3d4-0000-1111-2222-333344445555"),
        ],
    )
    def test_caller_owner_id_per_user_methods(
        self,
        auth_method: str,
        egress_user: str,
    ):
        """A per-user caller's id is its egress_user."""
        assert caller_owner_id(_context(auth_method, egress_user)) == egress_user

    @pytest.mark.parametrize(
        "auth_method",
        ["network-trusted", "federation-static", "", "basic", "session"],
    )
    def test_caller_owner_id_none_for_non_per_user_methods(
        self,
        auth_method: str,
    ):
        """Static API keys, federation peers and unknown methods have no id."""
        assert caller_owner_id(_context(auth_method)) is None

    @pytest.mark.parametrize("egress_user", ["", None, 42, ["sub-1"]])
    def test_caller_owner_id_none_for_unusable_value(
        self,
        egress_user: Any,
    ):
        """An empty or non-string egress_user never becomes an id."""
        assert caller_owner_id(_context(egress_user=egress_user)) is None

    def test_caller_owner_id_refuses_fallback_key(self):
        """A name: fallback key is derived from a login name, so it is not an id."""
        assert caller_owner_id(_context(egress_user="name:github:dana")) is None

    def test_caller_owner_id_ignores_username(self):
        """The username is never used, even when it is the only identifier."""
        context = _context(egress_user="")
        assert context["username"] == "dana"
        assert caller_owner_id(context) is None

    @pytest.mark.parametrize("context", [None, {}])
    def test_caller_owner_id_none_for_missing_context(
        self,
        context: dict | None,
    ):
        """No context means no id."""
        assert caller_owner_id(context) is None


@pytest.mark.unit
class TestCallerOwnerProvider:
    """caller_owner_provider is display-only and reads login_provider."""

    def test_provider_from_login_provider(self):
        """The login provider is returned, not the canonical auth method."""
        assert caller_owner_provider(_context(provider="oauth2")) == "keycloak"

    def test_provider_none_without_owner_id(self):
        """A caller with no id records no provider either."""
        assert caller_owner_provider(_context(auth_method="network-trusted")) is None

    @pytest.mark.parametrize("login_provider", [None, "", 7])
    def test_provider_none_for_unusable_value(
        self,
        login_provider: Any,
    ):
        """A missing or non-string provider is recorded as None."""
        assert caller_owner_provider(_context(login_provider=login_provider)) is None

    def test_provider_never_falls_back_to_provider_key(self):
        """The provider key holds the auth method on bearer paths and is not read."""
        context = _context()
        context.pop("login_provider")
        context["provider"] = "keycloak"
        assert caller_owner_provider(context) is None


@pytest.mark.unit
class TestRecordHelpers:
    """Reading owner fields from records."""

    def test_record_owner_id_from_dict_and_model(self):
        """Both dict records and Pydantic models are read."""
        card = AgentCard(
            name="a",
            description="d",
            version="1.0.0",
            url="https://agent.example.com",
            path="/a",
            owner_id=KEYCLOAK_SUB,
        )
        assert record_owner_id({"owner_id": KEYCLOAK_SUB}) == KEYCLOAK_SUB
        assert record_owner_id(card) == KEYCLOAK_SUB

    @pytest.mark.parametrize("value", [None, "", "name:keycloak:dana", 5])
    def test_record_owner_id_unusable_values(
        self,
        value: Any,
    ):
        """Empty, non-string and fallback-shaped ids are not owner ids."""
        assert record_owner_id({"owner_id": value}) is None

    @pytest.mark.parametrize(
        "record",
        [
            {"owner_id": KEYCLOAK_SUB, "sync_metadata": {"source_peer_id": "peer-1"}},
            {"owner_id": KEYCLOAK_SUB, "source": "anthropic"},
            {"owner_id": KEYCLOAK_SUB, "source": "agentcore"},
            {"owner_id": KEYCLOAK_SUB, "source": "asor"},
            {"owner_id": KEYCLOAK_SUB, "registered_by": "asor-federation"},
        ],
    )
    def test_external_records_have_no_local_owner(
        self,
        record: dict,
    ):
        """Peer copies, catalog copies and ASOR agents have no local owner id."""
        assert is_external_record(record) is True
        assert record_owner_id(record) is None
        assert ownership_state(record) == OwnershipState.FEDERATED

    def test_local_record_is_not_external(self):
        """A record registered here is local."""
        assert is_external_record({"registered_by": "dana", "source": None}) is False

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ({"registered_by": "dana"}, "dana"),
            ({"owner": "erin"}, "erin"),
            ({"created_by": "frank"}, "frank"),
            ({"submitted_by": "gail"}, "gail"),
            ({"registered_by": "", "owner": "erin"}, "erin"),
            ({}, None),
        ],
    )
    def test_legacy_owner_name(
        self,
        record: dict,
        expected: str | None,
    ):
        """The first non-empty owner name field is returned."""
        assert legacy_owner_name(record) == expected

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ({"registered_by": "dana", "owner_id": KEYCLOAK_SUB}, OwnershipState.VERIFIED),
            ({"registered_by": "dana", "owner_id": None}, OwnershipState.LEGACY),
            ({"registered_by": "dana", "owner_id": "name:x:dana"}, OwnershipState.LEGACY),
            ({}, OwnershipState.UNOWNED),
        ],
    )
    def test_ownership_state(
        self,
        record: dict,
        expected: OwnershipState,
    ):
        """Each record lands in exactly one state."""
        assert ownership_state(record) == expected


@pytest.mark.unit
class TestOwnerFieldsForCreate:
    """Owner fields for a new record."""

    def test_fields_for_caller_with_id(self):
        """A per-user caller's id and login provider are recorded."""
        assert owner_fields_for_create(_context()) == {
            "owner_id": KEYCLOAK_SUB,
            "owner_provider": "keycloak",
        }

    def test_fields_for_caller_without_id_logs_warning(
        self,
        caplog: pytest.LogCaptureFixture,
    ):
        """A caller with no id creates a record with None fields and one WARNING."""
        with caplog.at_level(logging.WARNING, logger="registry.auth.ownership"):
            fields = owner_fields_for_create(
                _context(auth_method="network-trusted"),
                entity_type="server",
                path="/x",
            )
        assert fields == {"owner_id": None, "owner_provider": None}
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "/x" in warnings[0].getMessage()
        assert "network-trusted" in warnings[0].getMessage()

    def test_fields_for_no_context(self):
        """An internal service caller has no context and no id."""
        assert owner_fields_for_create(None) == {"owner_id": None, "owner_provider": None}

    def test_submitter_fields(self):
        """Batch jobs record the same values under submitter_* names."""
        assert submitter_fields_for_create(_context()) == {
            "submitter_owner_id": KEYCLOAK_SUB,
            "submitter_owner_provider": "keycloak",
        }

    def test_fields_never_log_the_id(
        self,
        caplog: pytest.LogCaptureFixture,
    ):
        """The account id is not written to the application log."""
        with caplog.at_level(logging.DEBUG, logger="registry.auth.ownership"):
            owner_fields_for_create(_context(), entity_type="server", path="/x")
        assert KEYCLOAK_SUB not in caplog.text


@pytest.mark.unit
class TestStripAndClear:
    """Update payloads cannot carry owner fields; peer imports get None."""

    def test_update_payload_owner_fields_dropped(self):
        """Every owner key, snake_case and camelCase, is removed in place."""
        updates = {
            "description": "new",
            "owner_id": "someone-else",
            "ownerId": "someone-else",
            "owner_provider": "github",
            "ownerProvider": "github",
        }
        result = strip_owner_fields(updates)
        assert result is updates
        assert updates == {"description": "new"}

    def test_strip_leaves_name_fields(self):
        """Stripping touches only the id fields; name fields are separate."""
        updates = {"registered_by": "dana", "owner": "dana"}
        assert strip_owner_fields(updates) == {"registered_by": "dana", "owner": "dana"}

    def test_clear_sets_none_and_drops_aliases(self):
        """A peer's owner fields become None, and its aliases go."""
        record = {"name": "x", "owner_id": "peer-sub", "ownerProvider": "keycloak"}
        assert clear_owner_fields(record) == {
            "name": "x",
            "owner_id": None,
            "owner_provider": None,
        }
