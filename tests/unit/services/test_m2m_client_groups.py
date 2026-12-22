"""How a machine client gets its groups -- the authorization surface of M2M sync.

An M2M client's groups become its scopes, so this mapping decides what a
non-interactive caller may do. It is configured out-of-band (an env var per IdP)
rather than read from the IdP, precisely so that influencing the IdP's API
response, pointing the domain at a rogue tenant, or writing to MongoDB is not
enough to grant a client privileged RBAC.

The parser therefore has to fail CLOSED on every malformed shape, and the write
has to reach both collections -- the auth-server enriches an M2M token's groups
from the generic ``idp_m2m_clients`` collection, so a provider-only write would
show new groups in the admin UI while validate kept using the old ones.

Both Okta and Auth0 sync services use this module; before, each had its own copy.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from registry.services.m2m_client_groups import (
    load_client_groups_mapping,
    read_client_groups,
    write_client_groups,
)

pytestmark = [pytest.mark.unit]

ENV = "TEST_M2M_CLIENT_GROUPS"
OTHER_ENV = "OTHER_IDP_M2M_CLIENT_GROUPS"


class TestNothingIsGrantedByDefault:
    """An unlisted or unparseable configuration must grant nothing."""

    def test_unset_variable_grants_no_groups(self, monkeypatch):
        monkeypatch.delenv(ENV, raising=False)

        assert load_client_groups_mapping(ENV) == {}

    def test_blank_variable_grants_no_groups(self, monkeypatch):
        monkeypatch.setenv(ENV, "   ")

        assert load_client_groups_mapping(ENV) == {}

    def test_invalid_json_grants_no_groups(self, monkeypatch):
        """A typo in deployment config must not crash the sync -- nor grant groups.

        Raising here would break the whole M2M sync; granting a default would be
        worse. Empty mapping means every synced client arrives with no groups.
        """
        monkeypatch.setenv(ENV, '{"client-a": ["mcp-registry-admin"')

        assert load_client_groups_mapping(ENV) == {}

    @pytest.mark.parametrize(
        "raw",
        ['["client-a"]', '"mcp-registry-admin"', "42", "null"],
        ids=["array", "string", "number", "null"],
    )
    def test_non_object_json_grants_no_groups(self, monkeypatch, raw):
        monkeypatch.setenv(ENV, raw)

        assert load_client_groups_mapping(ENV) == {}


class TestOnlyWellFormedEntriesAreTrusted:
    """A bad entry is dropped; it does not poison the rest of the mapping."""

    def test_valid_mapping_is_returned(self, monkeypatch):
        monkeypatch.setenv(ENV, '{"client-a": ["mcp-servers-unrestricted/read"]}')

        assert load_client_groups_mapping(ENV) == {"client-a": ["mcp-servers-unrestricted/read"]}

    def test_empty_group_list_is_a_valid_grant_of_nothing(self, monkeypatch):
        monkeypatch.setenv(ENV, '{"client-a": []}')

        assert load_client_groups_mapping(ENV) == {"client-a": []}

    @pytest.mark.parametrize(
        "bad_value",
        ['"mcp-registry-admin"', "{}", "[1, 2]", '["ok", 5]', "null"],
        ids=["string", "object", "ints", "mixed-list", "null"],
    )
    def test_malformed_entry_is_dropped_but_good_entries_survive(self, monkeypatch, bad_value):
        """Partial trust: one broken entry must not silently disable the rest.

        A group name that is not a list of strings could be a config error or an
        injection attempt; either way that client gets nothing while the correctly
        configured clients keep working.
        """
        monkeypatch.setenv(ENV, f'{{"bad": {bad_value}, "good": ["mcp-readonly/read"]}}')

        mapping = load_client_groups_mapping(ENV)

        assert "bad" not in mapping
        assert mapping == {"good": ["mcp-readonly/read"]}


class TestEachIdPReadsItsOwnConfiguration:
    """One IdP's configuration must never grant groups under another."""

    def test_mapping_is_scoped_to_the_named_variable(self, monkeypatch):
        monkeypatch.setenv(ENV, '{"client-a": ["mcp-registry-admin"]}')
        monkeypatch.delenv(OTHER_ENV, raising=False)

        assert load_client_groups_mapping(ENV) == {"client-a": ["mcp-registry-admin"]}
        assert load_client_groups_mapping(OTHER_ENV) == {}


class TestGroupChangesReachTheEnforcementPath:
    """The auth-server reads the GENERIC collection when enriching M2M groups."""

    @pytest.mark.asyncio
    async def test_groups_are_written_to_both_collections(self):
        """A provider-only write would leave validate using the old groups."""
        provider = MagicMock()
        provider.update_one = AsyncMock(return_value=MagicMock(modified_count=1))
        generic = MagicMock()
        generic.update_one = AsyncMock(return_value=MagicMock(modified_count=1))

        updated = await write_client_groups(provider, generic, "client-a", ["mcp-readonly/read"])

        assert updated is True
        for collection in (provider, generic):
            filter_, update = collection.update_one.call_args.args
            assert filter_ == {"client_id": "client-a"}
            assert update["$set"]["groups"] == ["mcp-readonly/read"]

    @pytest.mark.asyncio
    async def test_groups_replace_rather_than_merge(self):
        """Revoking a group must actually revoke it."""
        provider = MagicMock()
        provider.update_one = AsyncMock(return_value=MagicMock(modified_count=1))
        generic = MagicMock()
        generic.update_one = AsyncMock(return_value=MagicMock(modified_count=1))

        await write_client_groups(provider, generic, "client-a", [])

        _filter, update = provider.update_one.call_args.args
        assert update["$set"]["groups"] == []
        assert set(update["$set"]) == {"groups", "updated_at"}

    @pytest.mark.asyncio
    async def test_unknown_client_reports_not_updated(self):
        """The route turns this into a 404 rather than reporting a phantom success."""
        provider = MagicMock()
        provider.update_one = AsyncMock(return_value=MagicMock(modified_count=0))
        generic = MagicMock()
        generic.update_one = AsyncMock(return_value=MagicMock(modified_count=0))

        assert await write_client_groups(provider, generic, "ghost", ["x"]) is False

    @pytest.mark.asyncio
    async def test_reading_an_unknown_client_yields_no_groups(self):
        collection = MagicMock()
        collection.find_one = AsyncMock(return_value=None)

        assert await read_client_groups(collection, "ghost") == []

    @pytest.mark.asyncio
    async def test_reading_a_client_without_groups_yields_no_groups(self):
        """An older document predates the field; that is not an error."""
        collection = MagicMock()
        collection.find_one = AsyncMock(return_value={"client_id": "client-a"})

        assert await read_client_groups(collection, "client-a") == []
