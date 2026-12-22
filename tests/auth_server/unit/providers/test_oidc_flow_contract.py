"""Cross-provider contract tests for login and logout URL builders.

`AuthProvider` builds browser URLs without exposing client secrets. Login
requests the scopes and audience needed for identity and authorization.
Logout uses the return parameter each IdP honors.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import pytest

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


class TestBrowserUrlsKeepCredentialsPrivate:
    """Login and logout URLs go to the browser, so they cannot carry secrets."""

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
