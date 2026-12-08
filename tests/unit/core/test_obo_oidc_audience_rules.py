"""obo_exchange target and scope rules when the gateway uses the generic OIDC provider.

With AUTH_PROVIDER=oidc an MCP server is named by its https resource URL
(RFC 8707), and scopes are plain names because the exchange carries the
target in ``resource``. The first-party floor, the operator allowlist and the
gateway's own audiences still apply. Other providers keep their rules.
"""

import pytest
from pydantic import ValidationError

from registry.core.schemas import EgressOAuthConfig, ServerInfo, _validate_obo_egress_config

pytestmark = [pytest.mark.unit, pytest.mark.core]

TARGET = "https://orders-mcp.example.com/mcp"


@pytest.fixture
def oidc_settings(monkeypatch):
    from registry.core.config import settings

    monkeypatch.setattr(settings, "auth_provider", "oidc", raising=False)
    monkeypatch.setattr(settings, "oidc_client_id", "gw-client", raising=False)
    monkeypatch.setattr(settings, "oidc_allowed_audiences", "", raising=False)
    monkeypatch.setattr(settings, "egress_obo_allowed_audiences", "", raising=False)
    monkeypatch.setattr(settings, "registry_url", "https://gateway.example.com", raising=False)
    return settings


def _server(target: str, scopes: list[str] | None = None) -> ServerInfo:
    return ServerInfo(
        server_name="s",
        path="/s",
        proxy_pass_url="http://upstream.test",
        egress_auth_mode="obo_exchange",
        egress_oauth=EgressOAuthConfig(target_audience=target, scopes=scopes or []),
    )


class TestOidcTargets:
    def test_https_resource_url_accepted(self, oidc_settings):
        assert _server(TARGET).egress_oauth.target_audience == TARGET

    def test_bare_client_id_still_accepted(self, oidc_settings):
        _validate_obo_egress_config("orders-api", [])

    @pytest.mark.parametrize(
        "target",
        [
            "http://orders-mcp.example.com/mcp",
            "https://orders-mcp.example.com/mcp?x=1",
            "https://orders-mcp.example.com/mcp#frag",
            "https://user:pw@orders-mcp.example.com/mcp",
        ],
    )
    def test_unusable_resource_urls_rejected(self, oidc_settings, target):
        with pytest.raises(ValueError):
            _validate_obo_egress_config(target, [])

    def test_first_party_floor_still_applies(self, oidc_settings):
        with pytest.raises(ValueError, match="not an allowed"):
            _validate_obo_egress_config("https://graph.microsoft.com", [])

    def test_gateway_registry_url_rejected(self, oidc_settings):
        with pytest.raises(ValueError, match="must differ"):
            _validate_obo_egress_config("https://gateway.example.com/", [])

    def test_gateway_client_id_rejected(self, oidc_settings):
        with pytest.raises(ValueError, match="must differ"):
            _validate_obo_egress_config("gw-client", [])

    def test_configured_gateway_audiences_rejected(self, oidc_settings, monkeypatch):
        monkeypatch.setattr(
            oidc_settings, "oidc_allowed_audiences", "api-a, https://gw-api.example.com/"
        )
        with pytest.raises(ValueError, match="must differ"):
            _validate_obo_egress_config("https://gw-api.example.com", [])
        with pytest.raises(ValueError, match="must differ"):
            _validate_obo_egress_config("api-a", [])

    def test_operator_allowlist_is_authoritative(self, oidc_settings, monkeypatch):
        monkeypatch.setattr(
            oidc_settings, "egress_obo_allowed_audiences", "https://only.example.com"
        )
        _validate_obo_egress_config("https://only.example.com", [])
        with pytest.raises(ValueError, match="not an allowed"):
            _validate_obo_egress_config(TARGET, [])


class TestOidcScopes:
    def test_plain_scope_names_accepted(self, oidc_settings):
        server = _server(TARGET, ["orders.read", "offline_access"])
        assert server.egress_oauth.scopes == ["orders.read", "offline_access"]

    def test_scope_on_the_target_accepted(self, oidc_settings):
        _validate_obo_egress_config(TARGET, [f"{TARGET}/read"])

    def test_scope_for_another_resource_rejected(self, oidc_settings):
        with pytest.raises(ValueError, match="grants against a resource"):
            _validate_obo_egress_config(TARGET, ["https://graph.microsoft.com/.default"])

    def test_scope_with_colon_is_not_plain(self, oidc_settings):
        with pytest.raises(ValueError, match="grants against a resource"):
            _validate_obo_egress_config(TARGET, ["api://other/read"])


class TestOtherProvidersUnchanged:
    def test_keycloak_still_rejects_https_target(self, monkeypatch):
        from registry.core.config import settings

        monkeypatch.setattr(settings, "auth_provider", "keycloak", raising=False)
        monkeypatch.setattr(settings, "egress_obo_allowed_audiences", "", raising=False)
        with pytest.raises(ValidationError, match="not an allowed"):
            _server(TARGET)

    def test_entra_still_binds_plain_scopes_to_target(self, monkeypatch):
        from registry.core.config import settings

        monkeypatch.setattr(settings, "auth_provider", "entra", raising=False)
        monkeypatch.setattr(settings, "egress_obo_allowed_audiences", "", raising=False)
        with pytest.raises(ValueError, match="grants against a resource"):
            _validate_obo_egress_config("api://orders", ["orders.read"])
