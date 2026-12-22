"""The generic-proxy hop's decisions, taken through the real /validate endpoint.

The generic hop reverse-proxies non-MCP proxied entities (skills, agents, custom
types) at ``/proxy/{entity_type}/{path}``. Inside validate_request it does three
things that nothing exercised end to end:

1. it rewrites the authorization key to ``<entity_type>/<registered path>``,
   because the URL-derived name would collapse distinct entities together;
2. it authorizes the HTTP VERB (not a JSON-RPC method), with is_http_verb set so
   scope rules are read as verb rules;
3. it refuses a state-changing verb under ambient cookie auth as a CSRF defense,
   before any scope check or token mint.

Those were covered only at the helper level: test_generic_validate_wiring.py's 19
tests all call _attach_generic_proxy_token / _is_cookie_auth_method /
_generic_write_csrf_refused directly, and its own docstring says the
validate_request round trip is covered by the integration suite -- which, for
/validate, meant a shell script and a manual runbook. So the helpers were tested
and their WIRING was not: the CSRF gate could have been bypassed, or the authz key
left as the URL-derived name, with every unit test still green.
"""

from typing import Any
from unittest.mock import AsyncMock, create_autospec, patch

import pytest
from fastapi.testclient import TestClient

import auth_server.server as server_module
from common.providers.base import AuthProvider

pytestmark = [pytest.mark.integration, pytest.mark.auth]

MARKER = "test-marker-secret-for-testing-only-do-not-use"
GATEWAY_ORIGIN = "https://gw.example.com"

BEARER_CLAIMS: dict[str, Any] = {
    "valid": True,
    "username": "alice",
    "client_id": "mcp-gateway",
    "groups": [],
    "scopes": ["proxy-users/execute"],
    "method": "jwt",
    "data": {"sub": "alice-sub"},
}
COOKIE_CLAIMS: dict[str, Any] = dict(BEARER_CLAIMS, method="session_cookie")


@pytest.fixture
def client():
    return TestClient(server_module.app)


@pytest.fixture(autouse=True)
def _nginx_marker(monkeypatch):
    monkeypatch.setattr(
        server_module.settings, "auth_server_nginx_marker_secret", MARKER, raising=False
    )
    monkeypatch.setenv("REGISTRY_URL", GATEWAY_ORIGIN)


@pytest.fixture(autouse=True)
def _disable_audit_sink():
    with patch.object(server_module, "get_mcp_logger", return_value=None):
        yield


def _provider(claims: dict[str, Any]) -> AuthProvider:
    provider = create_autospec(AuthProvider, instance=True)
    provider.validate_token.return_value = dict(claims)
    provider.recover_bearer_groups.return_value = None
    provider.is_delegated_user.return_value = False
    return provider


@pytest.fixture
def authz():
    """Records what the scope check was asked, and allows by default."""
    seen: dict[str, Any] = {}

    async def _record(server_name, method, tool_name, user_scopes, **kwargs):
        seen["server"] = server_name
        seen["method"] = method
        seen["tool"] = tool_name
        seen["scopes"] = user_scopes
        seen["is_http_verb"] = kwargs.get("is_http_verb")
        return seen.get("allow", True)

    with patch.object(server_module, "validate_server_tool_access", side_effect=_record):
        yield seen


def _generic_request(
    client,
    *,
    verb: str = "GET",
    kind: str = "skill",
    entity_path: str = "skills/proxy-demo",
    claims: dict[str, Any] | None = None,
    marker: str = MARKER,
):
    credential = claims or BEARER_CLAIMS
    headers = {
        "Authorization": "Bearer token",
        "X-Original-URL": f"{GATEWAY_ORIGIN}/proxy/{kind}/{entity_path}",
        "X-Generic-Proxy-Kind": kind,
        "X-Entity-Path": entity_path,
        "X-Original-Method": verb,
        "X-Resolved-Generic-Upstream": "https://backend.internal/hook",
        "X-Validate-Source-Secret": marker,
    }
    if credential["method"] == "session_cookie":
        headers.pop("Authorization")
        headers["Cookie"] = f"{server_module.settings.session_cookie_effective_name}=test-session"
        headers["Origin"] = GATEWAY_ORIGIN
        with patch.object(
            server_module, "validate_session_cookie", new=AsyncMock(return_value=credential)
        ):
            return client.get("/validate", headers=headers)
    with patch.object(server_module, "get_auth_provider", return_value=_provider(credential)):
        return client.get("/validate", headers=headers)


class TestTheAuthorizationKey:
    """A generic entity is scoped by type AND its full registered path."""

    def test_authz_key_is_the_entity_type_and_registered_path(self, client, authz):
        response = _generic_request(client, kind="skill", entity_path="skills/proxy-demo")

        assert response.status_code == 200
        assert authz["server"] == "skill/skills/proxy-demo"

    def test_the_key_is_not_the_url_derived_name(self, client, authz):
        """The URL form would collapse containers: two skills under the same
        parent path would share one authz key, so a scope rule for one would
        authorize the other."""
        _generic_request(client, kind="skill", entity_path="skills/proxy-demo")

        assert authz["server"] != "proxy"
        assert authz["server"].startswith("skill/")

    def test_two_entities_of_the_same_type_get_distinct_keys(self, client, authz):
        _generic_request(client, kind="skill", entity_path="skills/alpha")
        first = authz["server"]
        _generic_request(client, kind="skill", entity_path="skills/beta")

        assert first != authz["server"]

    def test_the_same_path_under_a_different_type_gets_a_distinct_key(self, client, authz):
        """An agent and a skill registered at the same path are different entities."""
        _generic_request(client, kind="skill", entity_path="shared/name")
        as_skill = authz["server"]
        _generic_request(client, kind="agent", entity_path="shared/name")

        assert as_skill != authz["server"]


class TestTheVerbIsWhatGetsAuthorized:
    """Generic scope rules name HTTP verbs, not JSON-RPC methods."""

    @pytest.mark.parametrize("verb", ["GET", "POST", "PUT", "PATCH", "DELETE"])
    def test_the_http_verb_is_the_authorized_method(self, client, authz, verb):
        _generic_request(client, verb=verb, claims=BEARER_CLAIMS)

        assert authz["method"] == verb

    def test_scope_rules_are_read_as_verb_rules(self, client, authz):
        """is_http_verb changes how a rule's method list is interpreted.

        Losing it would silently compare an HTTP verb against MCP tool rules,
        which is a different (and wrong) allow-list.
        """
        _generic_request(client)

        assert authz["is_http_verb"] is True

    def test_a_denied_verb_is_403_and_mints_nothing(self, client, authz):
        authz["allow"] = False

        response = _generic_request(client, verb="DELETE")

        assert response.status_code == 403
        assert "X-Internal-Token-Generic" not in response.headers


class TestCsrfDefenceOnStateChangingVerbs:
    """A browser session must not be usable for a cross-site write."""

    @pytest.mark.parametrize("verb", ["POST", "PUT", "PATCH", "DELETE"])
    def test_cookie_authenticated_writes_are_refused(self, client, authz, verb):
        """The refusal happens BEFORE the scope check and before any mint."""
        response = _generic_request(client, verb=verb, claims=COOKIE_CLAIMS)

        assert response.status_code == 403
        assert "Bearer" in response.json()["detail"]
        assert "X-Internal-Token-Generic" not in response.headers
        assert "server" not in authz, "CSRF refusal must precede the scope check"

    @pytest.mark.parametrize("verb", ["GET", "HEAD", "OPTIONS"])
    def test_cookie_authenticated_safe_verbs_are_allowed(self, client, authz, verb):
        """Reads are not the CSRF risk; refusing them would break the UI."""
        response = _generic_request(client, verb=verb, claims=COOKIE_CLAIMS)

        assert response.status_code == 200
        assert authz["method"] == verb

    @pytest.mark.parametrize("verb", ["POST", "DELETE"])
    def test_bearer_authenticated_writes_are_allowed(self, client, authz, verb):
        """A programmatic client sets Authorization explicitly; that is not CSRF."""
        response = _generic_request(client, verb=verb, claims=BEARER_CLAIMS)

        assert response.status_code == 200
        assert authz["method"] == verb

    def test_an_operator_can_relax_the_control(self, client, authz, monkeypatch):
        """GATEWAY_GENERIC_REQUIRE_BEARER_FOR_WRITES exists for same-site deploys.

        Pinned so the gate stays configurable rather than hard-coded, and so the
        relaxed path is known to work.
        """
        monkeypatch.setattr(
            server_module.settings,
            "gateway_generic_require_bearer_for_writes",
            False,
            raising=False,
        )

        response = _generic_request(client, verb="DELETE", claims=COOKIE_CLAIMS)

        assert response.status_code == 200
        assert authz["method"] == "DELETE"


class TestOnlyGenericRequestsTakeTheGenericPath:
    """The phase keys on nginx's entity-kind marker."""

    def test_an_mcp_request_keeps_its_own_authz_key_and_method(self, client, authz):
        with patch.object(
            server_module, "get_auth_provider", return_value=_provider(BEARER_CLAIMS)
        ):
            response = client.get(
                "/validate",
                headers={
                    "Authorization": "Bearer token",
                    "X-Original-URL": "https://gw.example.com/currenttime/mcp",
                    "X-Body": '{"jsonrpc":"2.0","method":"tools/list"}',
                    "X-Validate-Source-Secret": MARKER,
                },
            )

        assert response.status_code == 200
        assert authz["server"] == "currenttime"
        assert authz["method"] == "tools/list"
        assert authz["is_http_verb"] is False

    def test_a_cookie_authenticated_mcp_write_is_not_refused_as_csrf(self, client, authz):
        """The CSRF gate is scoped to the generic hop; MCP has its own model."""
        with patch.object(
            server_module, "validate_session_cookie", new=AsyncMock(return_value=COOKIE_CLAIMS)
        ):
            response = client.get(
                "/validate",
                headers={
                    "Cookie": f"{server_module.settings.session_cookie_effective_name}=test-session",
                    "Origin": GATEWAY_ORIGIN,
                    "X-Original-URL": f"{GATEWAY_ORIGIN}/currenttime/mcp",
                    "X-Original-Method": "POST",
                    "X-Body": '{"jsonrpc":"2.0","method":"tools/call",'
                    '"params":{"name":"current_time_by_timezone"}}',
                    "X-Validate-Source-Secret": MARKER,
                },
            )

        assert response.status_code == 200
