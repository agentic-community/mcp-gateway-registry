"""Cross-provider contract tests for the shared OIDC flows.

The authorization-code exchange, refresh grant, userinfo fetch and the two URL
builders live once on ``AuthProvider`` (``common/providers/base.py``) and are
inherited by all six IdP adapters. Each test here states an invariant that holds
for EVERY provider, or a deviation that a specific IdP genuinely requires, and
each one maps to a user-visible failure if it breaks:

- a leaked client secret is a credential disclosure;
- a grant or userinfo call that fails open lets a failed login look successful;
- a login that forgets ``openid`` gets no id_token, so there is no identity;
- Okta/PingFederate logins that forget ``groups`` authorize the caller as if
  they were in no groups;
- a logout URL with the wrong return parameter strands the user on the IdP;
- an Auth0 login without ``audience`` gets an opaque token the gateway cannot
  validate, so every subsequent request 401s;
- a discovery-driven endpoint that is resolved once at construction breaks the
  moment PingFederate's metadata changes.

These are deliberately about the CONTRACT, not the call shape: per-provider
success/error paths are already covered in the sibling test_<provider>.py files.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pytest
import requests

from common.providers.auth0 import Auth0Provider
from common.providers.cognito import CognitoProvider
from common.providers.entra import EntraIdProvider
from common.providers.keycloak import KeycloakProvider
from common.providers.okta import OktaProvider
from common.providers.pingfederate import PingFederateProvider

pytestmark = [pytest.mark.unit, pytest.mark.auth]

SECRET = "s3cret-client-secret-value"  # nosec B105 - test fixture, not a real credential

_PF_DISCOVERY: dict[str, str] = {
    "issuer": "https://pf.example.com",
    "authorization_endpoint": "https://pf.example.com/as/authorization.oauth2",
    "token_endpoint": "https://pf.example.com/as/token.oauth2",
    "userinfo_endpoint": "https://pf.example.com/idp/userinfo.openid",
    "jwks_uri": "https://pf.example.com/pf/JWKS",
    "end_session_endpoint": "https://pf.example.com/idp/startSLO.ping",
}


def _build(name: str) -> Any:
    """Construct one provider of each kind with the same client credentials."""
    if name == "keycloak":
        return KeycloakProvider(
            keycloak_url="https://kc.example.com",
            realm="mcp",
            client_id="mcp-gateway",
            client_secret=SECRET,
        )
    if name == "cognito":
        return CognitoProvider(
            user_pool_id="us-east-1_ABCDEFGHI",
            client_id="mcp-gateway",
            client_secret=SECRET,
            region="us-east-1",
            domain="mcp-gateway",
        )
    if name == "entra":
        return EntraIdProvider(
            tenant_id="00000000-0000-0000-0000-000000000000",
            client_id="mcp-gateway",
            client_secret=SECRET,
        )
    if name == "okta":
        return OktaProvider(
            okta_domain="example.okta.com",
            client_id="mcp-gateway",
            client_secret=SECRET,
        )
    if name == "auth0":
        return Auth0Provider(
            domain="example.auth0.com",
            client_id="mcp-gateway",
            client_secret=SECRET,
        )
    if name == "pingfederate":
        return PingFederateProvider(
            base_url="https://pf.example.com",
            client_id="mcp-gateway",
            client_secret=SECRET,
        )
    raise AssertionError(f"unknown provider {name}")


ALL_PROVIDERS = ("keycloak", "cognito", "entra", "okta", "auth0", "pingfederate")


@pytest.fixture
def provider(request):
    """A provider of the parametrized kind, with PingFederate discovery stubbed."""
    name = request.param
    if name == "pingfederate":
        response = MagicMock(status_code=200)
        response.json.return_value = dict(_PF_DISCOVERY)
        response.raise_for_status = MagicMock()
        with patch("common.providers.pingfederate.requests.get", return_value=response):
            built = _build(name)
            # Warm the discovery cache so later patches of requests.get in a test
            # do not have to serve the metadata document too.
            _ = built.token_url, built.userinfo_url, built.auth_url, built.logout_url
            yield built
        return
    yield _build(name)


def _ok(payload: dict[str, Any]) -> MagicMock:
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    response.raise_for_status = MagicMock()
    return response


def _http_error() -> MagicMock:
    response = MagicMock(status_code=401)
    response.raise_for_status.side_effect = requests.HTTPError("401 Unauthorized")
    return response


class TestCredentialsNeverLeaveTheBody:
    """The client secret is a confidential-client credential."""

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_browser_facing_urls_carry_no_client_secret(self, provider):
        """Login and logout URLs are handed to the user's browser.

        A secret here leaks into browser history, Referer headers and every proxy
        log on the path.
        """
        urls = [
            provider.get_auth_url(redirect_uri="https://gw.example.com/cb", state="xyz"),
            provider.get_logout_url(redirect_uri="https://gw.example.com/bye"),
        ]

        for url in urls:
            assert SECRET not in url
            assert "client_secret" not in url

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_grants_send_credentials_in_the_form_body_not_the_query(self, provider):
        """Query strings are logged by proxies; request bodies are not."""
        module = type(provider).__module__
        with patch(f"{module}.requests.post", return_value=_ok({"access_token": "at"})) as post:
            provider.exchange_code_for_token(code="auth-code", redirect_uri="https://gw/cb")

        called_url = post.call_args.args[0] if post.call_args.args else post.call_args.kwargs["url"]
        assert urlparse(called_url).query == ""
        assert SECRET not in called_url

        body = post.call_args.kwargs["data"]
        assert body["client_id"] == "mcp-gateway"
        assert body["client_secret"] == SECRET

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_failure_message_does_not_echo_the_secret(self, provider):
        """The ValueError propagates into logs and, historically, into responses."""
        module = type(provider).__module__
        with patch(f"{module}.requests.post", return_value=_http_error()):
            with pytest.raises(ValueError) as exc:
                provider.exchange_code_for_token(code="c", redirect_uri="https://gw/cb")

        assert SECRET not in str(exc.value)


class TestFailClosed:
    """A failed IdP call must never look like a successful one."""

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_userinfo_failure_raises_instead_of_returning_a_partial_identity(self, provider):
        """Returning {} here would authenticate a request with no principal."""
        module = type(provider).__module__
        with patch(f"{module}.requests.get", return_value=_http_error()):
            with pytest.raises(ValueError):
                provider.get_user_info("access-token")

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_refresh_failure_raises_so_the_caller_reauthenticates(self, provider):
        """A silent empty refresh would strand the session with no usable token."""
        module = type(provider).__module__
        with patch(f"{module}.requests.post", return_value=_http_error()):
            with pytest.raises(ValueError):
                provider.refresh_token("refresh-token")

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_transport_failure_is_also_terminal(self, provider):
        """A connection error must not be swallowed into an empty token response."""
        module = type(provider).__module__
        with patch(
            f"{module}.requests.post",
            side_effect=requests.ConnectionError("no route to host"),
        ):
            with pytest.raises(ValueError):
                provider.exchange_code_for_token(code="c", redirect_uri="https://gw/cb")


class TestLoginRequestsWhatAuthorizationNeeds:
    """The scope decides whether the gateway gets an identity and permissions."""

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_login_always_requests_openid(self, provider):
        """Without openid there is no id_token, so there is no verified identity."""
        url = provider.get_auth_url(redirect_uri="https://gw.example.com/cb", state="xyz")

        scope = parse_qs(urlparse(url).query)["scope"][0].split()
        assert "openid" in scope

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_login_carries_state_and_redirect_uri_for_the_callback_check(self, provider):
        """The callback validates both; dropping either breaks CSRF protection."""
        url = provider.get_auth_url(redirect_uri="https://gw.example.com/cb", state="csrf-state")

        query = parse_qs(urlparse(url).query)
        assert query["state"] == ["csrf-state"]
        assert query["redirect_uri"] == ["https://gw.example.com/cb"]
        assert query["response_type"] == ["code"]

    @pytest.mark.parametrize("provider", ("okta", "pingfederate"), indirect=True)
    def test_group_carrying_idps_request_groups(self, provider):
        """Okta and PingFederate resolve permissions from a groups claim.

        Losing ``groups`` from the default scope does not fail the login -- it
        silently authorizes the caller as a member of nothing.
        """
        url = provider.get_auth_url(redirect_uri="https://gw.example.com/cb", state="xyz")

        assert "groups" in parse_qs(urlparse(url).query)["scope"][0].split()

    @pytest.mark.parametrize("provider", ALL_PROVIDERS, indirect=True)
    def test_caller_supplied_scope_wins(self, provider):
        """The auth-server overrides the scope for per-server resource logins."""
        url = provider.get_auth_url(
            redirect_uri="https://gw.example.com/cb",
            state="xyz",
            scope="openid custom/scope",
        )

        assert parse_qs(urlparse(url).query)["scope"] == ["openid custom/scope"]


class TestLogoutReturnsTheUserToTheApp:
    """Each IdP honors a different return-URL parameter; the wrong one is silent."""

    @pytest.mark.parametrize(
        ("provider", "expected_param"),
        [
            ("keycloak", "post_logout_redirect_uri"),
            ("entra", "post_logout_redirect_uri"),
            ("okta", "post_logout_redirect_uri"),
            ("pingfederate", "post_logout_redirect_uri"),
            ("cognito", "logout_uri"),
            ("auth0", "returnTo"),
        ],
        indirect=["provider"],
    )
    def test_logout_uses_the_parameter_this_idp_honors(self, provider, expected_param):
        url = provider.get_logout_url(redirect_uri="https://gw.example.com/bye")

        query = parse_qs(urlparse(url).query)
        assert query[expected_param] == ["https://gw.example.com/bye"]
        assert query["client_id"] == ["mcp-gateway"]


class TestAuth0Audience:
    """Auth0 mints an opaque token unless an audience is requested."""

    def test_audience_is_requested_when_configured(self):
        provider = Auth0Provider(
            domain="example.auth0.com",
            client_id="mcp-gateway",
            client_secret=SECRET,
            audience="https://api.example.com",
        )

        url = provider.get_auth_url(redirect_uri="https://gw/cb", state="xyz")

        assert parse_qs(urlparse(url).query)["audience"] == ["https://api.example.com"]

    def test_no_empty_audience_is_sent_when_unconfigured(self):
        """An empty audience parameter is rejected by Auth0 outright."""
        provider = _build("auth0")

        url = provider.get_auth_url(redirect_uri="https://gw/cb", state="xyz")

        assert "audience" not in parse_qs(urlparse(url).query)


class TestDiscoveryDrivenEndpoints:
    """PingFederate resolves its endpoints from metadata, not from config."""

    def test_token_requests_follow_a_rotated_discovery_endpoint(self):
        """The shared flow must read the endpoint per call, not snapshot it.

        PingFederate deployments move endpoints (upgrades, path changes). If the
        base class captured token_url at construction, the gateway would keep
        POSTing to a stale URL until the process restarted.
        """
        rotated = dict(_PF_DISCOVERY, token_endpoint="https://pf.example.com/as/token-v2.oauth2")
        discovery = _ok(rotated)

        with patch("common.providers.pingfederate.requests.get", return_value=discovery):
            provider = PingFederateProvider(
                base_url="https://pf.example.com",
                client_id="mcp-gateway",
                client_secret=SECRET,
            )
            with patch(
                "common.providers.pingfederate.requests.post",
                return_value=_ok({"access_token": "at"}),
            ) as post:
                provider.exchange_code_for_token(code="c", redirect_uri="https://gw/cb")

        called_url = post.call_args.args[0] if post.call_args.args else post.call_args.kwargs["url"]
        assert called_url == "https://pf.example.com/as/token-v2.oauth2"
