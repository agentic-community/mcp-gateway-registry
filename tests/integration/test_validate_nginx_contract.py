"""The /validate response contract that nginx and the registry depend on.

nginx calls /validate as an ``auth_request`` subrequest and copies named response
headers into the upstream request with ``auth_request_set``. That list is the
contract: the proxy configurations capture the routing and identity headers,
the three signed hop tokens and the rate-limit headers. Group membership is
not duplicated in an X-Groups header; the registry consumes the signed token.

Nothing exercised that contract end to end. The endpoint had unit tests for
individual credential paths, and the hop-token helpers had their own tests, but no
test drove /validate and then checked what nginx would actually be able to
forward -- so a dropped header, or a token the registry cannot verify, would only
show up as a broken deployment. The only end-to-end guard was
tests/integration/test_gateway_proxy_e2e.sh plus a manual runbook.

These tests cross the process boundary on purpose: the auth-server mints, and the
registry's own verifiers (registry.auth.proxied_token) are what check the result.
"""

from typing import Any
from unittest.mock import create_autospec, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import auth_server.server as server_module
from common.providers.base import AuthProvider
from registry.auth.proxied_token import (
    verify_generic_proxy_token,
    verify_mcp_proxy_token,
    verify_registry_ui_token,
)

pytestmark = [pytest.mark.integration, pytest.mark.auth]

MARKER = "test-marker-secret-for-testing-only-do-not-use"

# Copied from the nginx configs rather than imported: this is the far side of the
# contract, and a test that read the list from the code under test could not catch
# the code dropping a header.
IDENTITY_HEADERS = (
    "X-User",
    "X-Username",
    "X-Client-Id",
    "X-Auth-Method",
    "X-Scopes",
)
ROUTING_HEADERS = ("X-Server-Name", "X-Tool-Name")

# A token that already carries resolved scopes, and whose method is not one the
# handler re-maps through the group->scope store. Authorization itself is covered
# by tests/auth_server/unit/test_server.py and test_generic_verb_authz.py; these
# tests are about what /validate hands back to nginx once a request is permitted.
IDP_CLAIMS: dict[str, Any] = {
    "valid": True,
    "username": "alice",
    "client_id": "mcp-gateway",
    "groups": ["mcp-servers-unrestricted"],
    "scopes": ["mcp-servers-unrestricted/read", "mcp-servers-unrestricted/execute"],
    "method": "jwt",
    "data": {"sub": "alice-sub"},
}


@pytest.fixture
def client():
    return TestClient(server_module.app)


@pytest.fixture
def provider():
    """An IdP provider that validates any token into IDP_CLAIMS."""
    prov = create_autospec(AuthProvider, instance=True)
    prov.validate_token.return_value = dict(IDP_CLAIMS)
    prov.recover_bearer_groups.return_value = None
    prov.is_delegated_user.return_value = False
    with patch.object(server_module, "get_auth_provider", return_value=prov):
        yield prov


@pytest.fixture(autouse=True)
def _request_is_permitted():
    """Scope enforcement passes; these tests assert the RESPONSE contract."""

    async def _allow(*args: Any, **kwargs: Any) -> bool:
        return True

    with patch.object(server_module, "validate_server_tool_access", side_effect=_allow):
        yield


@pytest.fixture(autouse=True)
def _nginx_marker(monkeypatch):
    """The marker nginx force-sets; without it the hop mints refuse."""
    monkeypatch.setattr(
        server_module.settings, "auth_server_nginx_marker_secret", MARKER, raising=False
    )


@pytest.fixture(autouse=True)
def _disable_audit_sink():
    with patch.object(server_module, "get_mcp_logger", return_value=None):
        yield


def _validate(client, **headers: str):
    base = {
        "Authorization": "Bearer token",
        "X-Original-URL": "https://gw.example.com/currenttime/mcp",
        "X-Validate-Source-Secret": MARKER,
    }
    base.update(headers)
    return client.get("/validate", headers=base)


class TestIdentityReachesTheUpstream:
    """nginx can only forward what /validate returns as a header."""

    def test_every_identity_header_nginx_captures_is_present(self, client, provider):
        response = _validate(client)

        assert response.status_code == 200
        missing = [h for h in IDENTITY_HEADERS + ROUTING_HEADERS if h not in response.headers]
        assert not missing, f"nginx captures these but /validate did not set them: {missing}"

    def test_scopes_are_space_joined_for_nginx(self, client, provider):
        """nginx forwards the raw string; the registry splits on whitespace."""
        response = _validate(client)

        assert response.headers["X-Scopes"].split() == IDP_CLAIMS["scopes"]

    def test_sessionless_groups_use_only_the_signed_registry_header(self, client, provider):
        response = _validate(
            client,
            **{
                "X-Original-URL": "https://gw.example.com/api/servers",
                "X-Registry-Api-Auth": "1",
            },
        )

        assert "X-Groups" not in response.headers
        claims = verify_registry_ui_token(response.headers["X-Internal-Token-Registry"])
        assert claims["groups"] == IDP_CLAIMS["groups"]

    def test_identity_headers_carry_the_validated_principal(self, client, provider):
        response = _validate(client)

        assert response.headers["X-User"] == "alice"
        assert response.headers["X-Username"] == "alice"
        assert response.headers["X-Client-Id"] == "mcp-gateway"
        assert response.headers["X-Auth-Method"] == "jwt"

    def test_routing_headers_name_the_resolved_server(self, client, provider):
        response = _validate(client)

        assert response.headers["X-Server-Name"] == "currenttime"

    def test_headers_are_present_even_with_nothing_to_report(self, client, provider):
        """An empty value still has to be SET, or nginx forwards a stale one.

        auth_request_set copies whatever the subrequest returned; an absent header
        leaves the variable empty in some nginx versions and unset in others, and
        the upstream then sees an inconsistent identity.
        """
        provider.validate_token.return_value = dict(
            IDP_CLAIMS, groups=[], client_id=None, username="bob"
        )

        response = _validate(client)

        assert response.status_code == 200
        assert "X-Groups" not in response.headers
        assert response.headers["X-Client-Id"] == ""
        assert response.headers["X-Tool-Name"] == ""

    def test_no_response_header_echoes_the_callers_credential(self, client, provider):
        """The subrequest's Authorization must not come back out to nginx."""
        response = _validate(client, Authorization="Bearer super-secret-token-value")

        assert "super-secret-token-value" not in str(dict(response.headers))


class TestTheRegistryAcceptsWhatTheAuthServerMints:
    """The hop tokens are a cross-process contract: mint here, verify there."""

    def test_mcp_hop_token_verifies_with_the_registry_verifier(self, client, provider):
        upstream = "https://backend.internal/currenttime/mcp"

        response = _validate(client, **{"X-Resolved-Upstream": upstream})

        token = response.headers["X-Internal-Token"]
        claims = verify_mcp_proxy_token(token)
        assert claims["sub"] == "alice"
        assert claims["upstream_url"] == upstream

    def test_registry_api_hop_token_verifies_with_the_registry_verifier(self, client, provider):
        response = _validate(
            client,
            **{
                "X-Original-URL": "https://gw.example.com/api/servers",
                "X-Registry-Api-Auth": "1",
            },
        )

        claims = verify_registry_ui_token(response.headers["X-Internal-Token-Registry"])
        assert claims["sub"] == "alice"
        assert claims["groups"] == IDP_CLAIMS["groups"]

    def test_generic_hop_token_verifies_with_the_registry_verifier(self, client, provider):
        upstream = "https://backend.internal/hook"

        response = _validate(
            client,
            **{
                "X-Original-URL": "https://gw.example.com/proxy/skill/pdf-tools",
                "X-Resolved-Generic-Upstream": upstream,
                "X-Generic-Proxy-Kind": "skill",
                "X-Entity-Path": "pdf-tools",
                "X-Original-Method": "GET",
            },
        )

        assert response.status_code == 200
        claims = verify_generic_proxy_token(response.headers["X-Internal-Token-Generic"])
        assert claims["upstream_url"] == upstream
        # The vend endpoint resolves the entity from these, so both must survive
        # the hop: entity_type plus the FULL registered path.
        assert claims["entity_type"] == "skill"
        assert claims["server"] == "pdf-tools"


class TestExactlyOneHopTokenPerRequest:
    """The MCP and generic mints have disjoint triggers, by design."""

    def test_an_mcp_request_gets_no_generic_token(self, client, provider):
        """Each mint keys on its OWN resolved-upstream marker.

        The generic metadata headers are sent too: nginx sets these per location,
        and if the generic mint ever fell back to X-Resolved-Upstream it would mint
        a second credential here rather than failing later for want of metadata.
        """
        response = _validate(
            client,
            **{
                "X-Resolved-Upstream": "https://backend.internal/mcp",
                "X-Generic-Proxy-Kind": "skill",
                "X-Entity-Path": "pdf-tools",
                "X-Original-Method": "GET",
            },
        )

        assert "X-Internal-Token" in response.headers
        assert "X-Internal-Token-Generic" not in response.headers

    def test_a_proxy_request_gets_no_registry_api_token(self, client, provider):
        """A proxy hop must not carry a registry /api/ credential.

        The registry token asserts identity to the registry's own API; handing one
        to an MCP hop would let a compromised upstream act on the registry.
        """
        response = _validate(client, **{"X-Resolved-Upstream": "https://backend.internal/mcp"})

        assert "X-Internal-Token-Registry" not in response.headers

    def test_a_generic_request_gets_no_mcp_token(self, client, provider):
        """Otherwise a generic hop would carry an MCP-scoped credential."""
        response = _validate(
            client,
            **{
                "X-Original-URL": "https://gw.example.com/proxy/skill/pdf-tools",
                "X-Resolved-Generic-Upstream": "https://backend.internal/hook",
                "X-Generic-Proxy-Kind": "skill",
                "X-Entity-Path": "pdf-tools",
                "X-Original-Method": "GET",
            },
        )

        assert "X-Internal-Token-Generic" in response.headers
        assert "X-Internal-Token" not in response.headers

    def test_a_ui_request_gets_only_the_registry_token(self, client, provider):
        response = _validate(
            client,
            **{
                "X-Original-URL": "https://gw.example.com/api/servers",
                "X-Registry-Api-Auth": "1",
            },
        )

        assert "X-Internal-Token-Registry" in response.headers
        assert "X-Internal-Token" not in response.headers
        assert "X-Internal-Token-Generic" not in response.headers


class TestTokensAreNotMintedForUnmarkedCallers:
    """A caller that reaches :8888 directly must not obtain a hop credential."""

    def test_mcp_token_is_refused_without_the_nginx_marker(self, client, provider):
        """The marker is force-set by nginx, so its absence means a bypass attempt."""
        response = _validate(
            client,
            **{"X-Resolved-Upstream": "https://backend.internal/mcp"},
            **{"X-Validate-Source-Secret": "wrong"},
        )

        assert response.status_code == 200
        assert "X-Internal-Token" not in response.headers

    def test_generic_token_is_refused_without_the_nginx_marker(self, client, provider):
        response = _validate(
            client,
            **{
                "X-Original-URL": "https://gw.example.com/proxy/skill/pdf-tools",
                "X-Resolved-Generic-Upstream": "https://backend.internal/hook",
                "X-Generic-Proxy-Kind": "skill",
                "X-Entity-Path": "pdf-tools",
                "X-Original-Method": "GET",
                "X-Validate-Source-Secret": "wrong",
            },
        )

        assert "X-Internal-Token-Generic" not in response.headers


class TestThrottlingReachesTheClient:
    """nginx forwards the rate-limit headers off the 403; without them a client
    retries immediately and amplifies the overload."""

    def test_a_throttled_request_carries_retry_guidance(self, client, provider):
        async def _throttle(*args: Any, **kwargs: Any) -> None:
            raise HTTPException(
                status_code=403,
                detail="rate limit exceeded",
                headers={
                    "Retry-After": "30",
                    "X-RateLimit-Throttled": "caller",
                    "X-RateLimit-Limit": "10",
                    "X-RateLimit-Reset": "30",
                },
            )

        with patch.object(server_module, "_enforce_rate_limit", side_effect=_throttle):
            response = _validate(client)

        assert response.status_code == 403
        assert response.headers["Retry-After"] == "30"
        assert response.headers["X-RateLimit-Throttled"] == "caller"


class TestFailuresTellTheClientHowToRecover:
    """MCP clients re-run OAuth discovery off a 401 + WWW-Authenticate."""

    def test_missing_credential_is_401_with_a_challenge(self, client):
        response = client.get(
            "/validate", headers={"X-Original-URL": "https://gw.example.com/currenttime/mcp"}
        )

        assert response.status_code == 401
        assert "WWW-Authenticate" in response.headers

    def test_rejected_token_is_401_with_a_challenge(self, client, provider):
        provider.validate_token.side_effect = ValueError("signature mismatch")

        response = _validate(client)

        assert response.status_code == 401
        assert "WWW-Authenticate" in response.headers

    def test_a_denied_request_mints_no_hop_token(self, client, provider):
        """A 403 must not hand out a credential the caller could reuse."""

        async def _deny(*args: Any, **kwargs: Any) -> bool:
            return False

        with patch.object(server_module, "validate_server_tool_access", side_effect=_deny):
            response = _validate(client, **{"X-Resolved-Upstream": "https://backend.internal/mcp"})

        assert response.status_code == 403
        assert "X-Internal-Token" not in response.headers
