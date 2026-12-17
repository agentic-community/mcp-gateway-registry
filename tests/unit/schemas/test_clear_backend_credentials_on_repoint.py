"""Tests for the repoint helpers in registry.schemas.proxy_mixin.

A stored backend credential, a backend OAuth config and an admin-approved OBO
egress config were each entered or approved for one outbound URL. When an update
changes any outbound URL of a server, they must not follow it.
"""

import logging
from typing import Any

import pytest

from registry.schemas.proxy_mixin import (
    clear_backend_credentials_on_repoint,
    clear_upstream_headers,
    outbound_target_changed,
)

logger = logging.getLogger(__name__)


OLD_URL: str = "https://upstream.example.com/mcp"
NEW_URL: str = "https://other.example.net/mcp"


def _stored(**overrides: Any) -> dict[str, Any]:
    """A stored server record with every kind of credential populated."""
    record: dict[str, Any] = {
        "path": "/victim",
        "proxy_pass_url": OLD_URL,
        "auth_scheme": "bearer",
        "auth_header_name": "Authorization",
        "auth_credential_encrypted": "ciphertext-old",
        "backend_oauth": {"token_url": "https://idp.example.com/token", "client_id": "cc"},
        "egress_auth_mode": "none",
        "egress_oauth": None,
    }
    record.update(overrides)
    return record


def _apply(
    existing: dict[str, Any],
    updates: dict[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Run the helper the way update_server does and return (updates, cleared)."""
    merged = {**existing, **updates}
    cleared = clear_backend_credentials_on_repoint(updates, existing, merged)
    return updates, cleared


@pytest.mark.unit
class TestOutboundTargetChanged:
    """Which updates count as a repoint."""

    @pytest.mark.parametrize(
        "field",
        ["proxy_pass_url", "proxy_target_url", "mcp_endpoint", "sse_endpoint"],
    )
    def test_any_outbound_field_change_is_a_repoint(self, field):
        existing = _stored()
        merged = {**existing, field: NEW_URL}
        assert outbound_target_changed(existing, merged)

    def test_host_case_and_default_port_are_not_a_repoint(self):
        existing = _stored()
        merged = {**existing, "proxy_pass_url": "https://UPSTREAM.example.com:443/mcp"}
        assert not outbound_target_changed(existing, merged)

    def test_trailing_slash_is_a_repoint(self):
        """A path change can reach a different resource, so identity stays strict."""
        existing = _stored()
        merged = {**existing, "proxy_pass_url": OLD_URL + "/"}
        assert outbound_target_changed(existing, merged)

    def test_proxy_opt_in_to_the_same_url_is_not_a_repoint(self):
        """Setting proxy_target_url equal to the effective target changes nothing."""
        existing = _stored()
        merged = {**existing, "is_proxied": True, "proxy_target_url": OLD_URL}
        assert not outbound_target_changed(existing, merged)

    def test_unchanged_record_is_not_a_repoint(self):
        existing = _stored(mcp_endpoint=OLD_URL)
        assert not outbound_target_changed(existing, dict(existing))


@pytest.mark.unit
class TestClearBackendCredentialsOnRepoint:
    """The credential rule itself."""

    def test_repoint_clears_credential_and_oauth(self):
        updates, cleared = _apply(_stored(), {"proxy_pass_url": NEW_URL})
        assert updates["auth_credential_encrypted"] is None
        assert updates["backend_oauth"] is None
        assert set(cleared) == {"auth_credential_encrypted", "backend_oauth"}

    def test_repoint_leaves_header_name(self):
        """Readers expect a missing key, never null, so the name is left alone."""
        updates, _ = _apply(_stored(), {"proxy_pass_url": NEW_URL})
        assert "auth_header_name" not in updates

    def test_repoint_keeps_credential_supplied_in_same_update(self):
        updates, cleared = _apply(
            _stored(),
            {"proxy_pass_url": NEW_URL, "auth_credential_encrypted": "ciphertext-new"},
        )
        assert updates["auth_credential_encrypted"] == "ciphertext-new"
        assert "auth_credential_encrypted" not in cleared

    def test_same_url_keeps_everything(self):
        updates, cleared = _apply(_stored(), {"proxy_pass_url": OLD_URL, "description": "x"})
        assert cleared == ()
        assert "auth_credential_encrypted" not in updates

    def test_nothing_stored_clears_nothing(self):
        existing = _stored(auth_credential_encrypted=None, backend_oauth=None)
        updates, cleared = _apply(existing, {"proxy_pass_url": NEW_URL})
        assert cleared == ()
        assert "auth_credential_encrypted" not in updates

    def test_mcp_endpoint_change_clears(self):
        updates, cleared = _apply(_stored(), {"mcp_endpoint": NEW_URL})
        assert "auth_credential_encrypted" in cleared


@pytest.mark.unit
class TestOboEgressResetOnRepoint:
    """An admin-approved obo_exchange config must not follow a repoint."""

    OBO = {
        "egress_auth_mode": "obo_exchange",
        "egress_oauth": {"target_audience": "api://internal-app", "scopes": []},
        "auth_scheme": "none",
        "auth_credential_encrypted": None,
        "backend_oauth": None,
    }

    def test_repoint_resets_obo_egress(self):
        updates, cleared = _apply(_stored(**self.OBO), {"proxy_pass_url": NEW_URL})
        assert updates["egress_auth_mode"] == "none"
        assert updates["egress_oauth"] is None
        assert set(cleared) == {"egress_auth_mode", "egress_oauth"}

    def test_same_url_keeps_obo_egress(self):
        updates, cleared = _apply(_stored(**self.OBO), {"description": "x"})
        assert cleared == ()
        assert "egress_auth_mode" not in updates

    @pytest.mark.parametrize("mode", ["oauth_user", "pat"])
    def test_repoint_leaves_vault_bound_modes(self, mode):
        """Their per-user tokens are vaulted against the exact approved upstream."""
        existing = _stored(
            egress_auth_mode=mode,
            egress_oauth={"provider": "github", "scopes": ["repo"]},
        )
        updates, cleared = _apply(existing, {"proxy_pass_url": NEW_URL})
        assert "egress_auth_mode" not in updates
        assert "egress_auth_mode" not in cleared

    def test_reset_record_validates(self):
        """obo_exchange without a target audience fails validation; none must not."""
        from registry.core.schemas import ServerInfo

        existing = _stored(**self.OBO)
        updates, _ = _apply(existing, {"proxy_pass_url": NEW_URL})
        record = {
            **existing,
            **updates,
            "server_name": "victim",
            "description": "d",
        }
        record.pop("auth_credential_encrypted", None)
        record.pop("backend_oauth", None)
        info = ServerInfo.model_validate(record)
        assert info.egress_auth_mode == "none"

    async def test_obo_tier_returns_no_token_after_reset(self):
        from registry.core import backend_oauth

        existing = _stored(**self.OBO)
        updates, _ = _apply(existing, {"proxy_pass_url": NEW_URL})
        assert await backend_oauth.resolve_obo_discovery_bearer({**existing, **updates}) is None


@pytest.mark.unit
def test_clear_upstream_headers_returns_all_header_fields():
    updates: dict[str, Any] = {}
    cleared = clear_upstream_headers(updates)
    assert updates["custom_headers_encrypted"] is None
    assert updates["custom_header_names"] == []
    assert "custom_headers_encrypted" in cleared
