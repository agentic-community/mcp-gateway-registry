"""Tests for the M2M enrichment gate and privileged-grant audit.

M2M group enrichment reads groups from a mutable DB collection. It is a
legitimate authorization source for machine clients (which carry no group
claim), but it must be strictly gated to M2M tokens and must never silently
escalate a normal user token whose groups were legitimately empty. When
enrichment does add a registry-admin group, that grant must be audited so a
write to the collection is attributable.
"""

from unittest.mock import AsyncMock, patch

import pytest

from auth_server import mongodb_groups_enrichment as enrichment


class TestShouldEnrichGroupsGate:
    """The M2M enrichment gate must fail closed for anything that is not a
    genuine M2M token with empty groups."""

    def test_m2m_token_with_empty_groups_enriches(self):
        result = {
            "valid": True,
            "groups": [],
            "client_id": "real-m2m-client",
            "token_type": "m2m",
        }
        assert enrichment.should_enrich_groups(result) is True

    def test_user_generated_token_not_enriched(self):
        # A self-signed user token carries token_type "user_generated"; it is
        # not an M2M client and must not be enriched from idp_m2m_clients even
        # when it happens to carry a client_id and has empty groups.
        result = {
            "valid": True,
            "groups": [],
            "client_id": "some-client",
            "token_type": "user_generated",
        }
        assert enrichment.should_enrich_groups(result) is False

    def test_user_generated_sentinel_client_id_not_enriched(self):
        # Fail closed on the sentinel client_id even if token_type is missing.
        result = {
            "valid": True,
            "groups": [],
            "client_id": "user-generated",
        }
        assert enrichment.should_enrich_groups(result) is False

    def test_non_empty_groups_not_enriched(self):
        result = {
            "valid": True,
            "groups": ["developers"],
            "client_id": "real-m2m-client",
            "token_type": "m2m",
        }
        assert enrichment.should_enrich_groups(result) is False

    def test_missing_client_id_not_enriched(self):
        result = {"valid": True, "groups": [], "client_id": None}
        assert enrichment.should_enrich_groups(result) is False

    def test_invalid_token_not_enriched(self):
        result = {"valid": False, "groups": [], "client_id": "real-m2m-client"}
        assert enrichment.should_enrich_groups(result) is False


def _keycloak_service_account_result(**claim_overrides) -> dict:
    """Keycloak client_credentials result, shaped like a real 26.8.2 token."""
    claims = {
        "azp": "admin-bot",
        "client_id": "admin-bot",
        "preferred_username": "service-account-admin-bot",
        "sub": "0b8f5c1e-service-account-user-id",
    }
    claims.update(claim_overrides)
    claims = {key: value for key, value in claims.items() if value is not None}
    return {
        "valid": True,
        "groups": [],
        "client_id": claims.get("azp", "admin-bot"),
        "method": "keycloak",
        "data": claims,
    }


def _keycloak_user_result() -> dict:
    """Keycloak user login result, shaped like a real 26.8.2 token."""
    return {
        "valid": True,
        "groups": [],
        "client_id": "mcp-gateway-web",
        "method": "keycloak",
        "data": {
            "azp": "mcp-gateway-web",
            "preferred_username": "alice",
            "sid": "3f2a-login-session-id",
            "sub": "7d1c-user-id",
        },
    }


class TestKeycloakServiceAccountGate:
    """Keycloak enrichment requires all three service-account markers."""

    def test_service_account_token_enriches(self):
        assert enrichment.should_enrich_groups(_keycloak_service_account_result()) is True

    def test_user_token_not_enriched(self):
        assert enrichment.should_enrich_groups(_keycloak_user_result()) is False

    def test_missing_client_id_claim_not_enriched(self):
        result = _keycloak_service_account_result(client_id=None)
        assert enrichment.should_enrich_groups(result) is False

    def test_client_id_claim_not_matching_azp_not_enriched(self):
        result = _keycloak_service_account_result(client_id="other-client")
        assert enrichment.should_enrich_groups(result) is False

    def test_login_session_id_not_enriched(self):
        result = _keycloak_service_account_result(sid="3f2a-login-session-id")
        assert enrichment.should_enrich_groups(result) is False

    def test_user_named_like_service_account_not_enriched(self):
        # A person named service-account-<client> still lacks client_id and has a sid.
        result = _keycloak_user_result()
        result["data"]["preferred_username"] = "service-account-mcp-gateway-web"
        assert enrichment.should_enrich_groups(result) is False

    def test_wrong_service_account_username_not_enriched(self):
        result = _keycloak_service_account_result(preferred_username="service-account-other")
        assert enrichment.should_enrich_groups(result) is False

    def test_missing_azp_not_enriched(self):
        result = _keycloak_service_account_result(azp=None)
        assert enrichment.should_enrich_groups(result) is False

    def test_lookup_client_id_must_equal_azp(self):
        result = _keycloak_service_account_result()
        result["client_id"] = "mcp-gateway-web"
        assert enrichment.should_enrich_groups(result) is False

    def test_missing_claims_not_enriched(self):
        result = _keycloak_service_account_result()
        del result["data"]
        assert enrichment.should_enrich_groups(result) is False

    def test_service_account_with_token_groups_not_enriched(self):
        result = _keycloak_service_account_result()
        result["groups"] = ["registry-admins"]
        assert enrichment.should_enrich_groups(result) is False


def _patch_db_single_doc(doc: dict):
    collection = AsyncMock()
    collection.find_one = AsyncMock(return_value=doc)

    class _FakeDB:
        def __getitem__(self, _name: str):
            return collection

    return patch.object(enrichment, "_get_mongodb", AsyncMock(return_value=_FakeDB()))


class TestPrivilegedEnrichmentAudit:
    """A privileged group granted via DB enrichment must be audited."""

    @pytest.mark.asyncio
    async def test_privileged_group_grant_is_audited(self, caplog):
        doc = {"client_id": "svc", "groups": ["registry-admins"], "enabled": True}
        with _patch_db_single_doc(doc), caplog.at_level("WARNING"):
            result = await enrichment.enrich_groups_from_mongodb("svc", [])
        assert result == ["registry-admins"]
        assert any(
            "privileged group" in rec.message and "registry-admins" in rec.message
            for rec in caplog.records
        )

    @pytest.mark.asyncio
    async def test_non_privileged_group_grant_not_audited(self, caplog):
        doc = {"client_id": "svc", "groups": ["developers"], "enabled": True}
        with _patch_db_single_doc(doc), caplog.at_level("WARNING"):
            result = await enrichment.enrich_groups_from_mongodb("svc", [])
        assert result == ["developers"]
        assert not any("privileged group" in rec.message for rec in caplog.records)
