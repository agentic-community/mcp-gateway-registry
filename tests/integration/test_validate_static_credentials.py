"""The two static-credential paths through /validate, covered symmetrically.

Two long-lived shared secrets can authenticate at the gateway without an IdP:

- FEDERATION_STATIC_TOKEN, for peer-registry data sync, scoped to /api/federation;
- REGISTRY_API_KEYS / REGISTRY_API_TOKEN ("network-trusted"), scoped to /api.

Both short-circuit validate_request with a synthesized identity and mint hop
tokens, in two ~90-line blocks that are near-identical. Coverage was not: the
network-trusted block had 8 behavioural tests, federation-static had 3, and the
asymmetry sat on a credential-minting path -- which is why the duplication between
them was left alone rather than deduplicated blind.

This file states the properties BOTH must satisfy, side by side, plus the places
they deliberately differ (federation-static answers 401 on a missing or non-Bearer
credential; network-trusted falls through to session/JWT validation so IdP tokens
keep working on the same paths).

Neither path may become a general-purpose bypass: each is confined to its own URL
prefix, is refused when a browser session is present, is off unless explicitly
enabled, and falls through -- never 403s -- on a wrong token so a real credential
still gets its chance.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import auth_server.server as server_module
from registry.auth.proxied_token import verify_registry_ui_token

pytestmark = [pytest.mark.integration, pytest.mark.auth]

FEDERATION_TOKEN = "f" * 40
REGISTRY_TOKEN = "r" * 40  # nosec B105 - test fixture
NGINX_MARKER = "test-marker-secret-for-testing-only-do-not-use"

FEDERATION_URL = "https://gw.example.com/api/federation/peers"
REGISTRY_API_URL = "https://gw.example.com/api/servers"
MCP_URL = "https://gw.example.com/currenttime/mcp"


def _registry_key_map() -> dict[str, dict[str, Any]]:
    """One named API key. Its NAME becomes the identity, which is the point of
    multi-key support: two keys are two principals in the audit trail."""
    return {
        "monitoring": {
            "key_bytes": REGISTRY_TOKEN.encode(),
            "groups": ["mcp-registry-monitor"],
        }
    }


class _Path:
    """One static-credential path, so both can be driven by the same tests."""

    def __init__(self, name: str, token: str, url: str, username: str, method: str) -> None:
        self.name = name
        self.token = token
        self.url = url
        self.username = username
        self.method = method

    def __repr__(self) -> str:  # pragma: no cover - test ids only
        return self.name


FEDERATION = _Path(
    "federation-static", FEDERATION_TOKEN, FEDERATION_URL, "federation-peer", "federation-static"
)
NETWORK_TRUSTED = _Path(
    "network-trusted", REGISTRY_TOKEN, REGISTRY_API_URL, "monitoring", "network-trusted"
)
BOTH = [FEDERATION, NETWORK_TRUSTED]


def _enabled(path: _Path):
    """Enable just this path's credential."""
    if path is FEDERATION:
        return (
            patch.object(server_module, "FEDERATION_STATIC_TOKEN_AUTH_ENABLED", True),
            patch.object(server_module, "FEDERATION_STATIC_TOKEN", FEDERATION_TOKEN),
        )
    repo = AsyncMock()
    repo.get_group_mappings_bulk.return_value = ["mcp-servers-unrestricted/read"]
    return (
        patch.object(server_module, "REGISTRY_STATIC_TOKEN_AUTH_ENABLED", True),
        patch.object(server_module, "REGISTRY_API_TOKEN", REGISTRY_TOKEN),
        patch.object(server_module, "_STATIC_TOKEN_MAP", _registry_key_map()),
        patch.object(server_module, "get_scope_repository", return_value=repo),
    )


def _validate(path: _Path, *, token: str | None = None, url: str | None = None, **headers: str):
    """Drive /validate for one static path, with the IdP guaranteed to reject.

    A rejecting provider makes fall-through observable: if the static path did not
    authenticate the request, the response is a 401 from JWT validation.
    """
    provider = MagicMock()
    provider.validate_token = MagicMock(side_effect=ValueError("not an IdP token"))
    provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

    request_headers = {"X-Original-URL": url or path.url}
    if token is not None:
        request_headers["Authorization"] = f"Bearer {token}"
    request_headers.update(headers)

    ctx = _enabled(path)
    with patch.object(server_module, "get_auth_provider", return_value=provider):
        if len(ctx) == 2:
            with ctx[0], ctx[1]:
                return TestClient(server_module.app).get("/validate", headers=request_headers)
        with ctx[0], ctx[1], ctx[2], ctx[3]:
            return TestClient(server_module.app).get("/validate", headers=request_headers)


class TestTheCredentialAuthenticates:
    """The happy path, and the identity it synthesizes."""

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_matching_token_authenticates(self, path):
        response = _validate(path, token=path.token)

        assert response.status_code == 200
        body = response.json()
        assert body["valid"] is True
        assert body["method"] == path.method
        assert body["username"] == path.username

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_identity_headers_match_the_body(self, path):
        """nginx forwards the headers; the registry reads the body. They must agree."""
        response = _validate(path, token=path.token)

        body = response.json()
        assert response.headers["X-Username"] == body["username"]
        assert response.headers["X-Auth-Method"] == body["method"]
        assert response.headers["X-Scopes"].split() == body["scopes"]

    def test_federation_token_grants_read_only(self):
        """A long-lived sync credential must not be able to manage peers."""
        response = _validate(FEDERATION, token=FEDERATION_TOKEN)

        assert response.json()["scopes"] == ["federation/read"]

    def test_network_trusted_key_grants_its_configured_scopes(self):
        response = _validate(NETWORK_TRUSTED, token=REGISTRY_TOKEN)

        assert response.json()["scopes"] == ["mcp-servers-unrestricted/read"]
        assert response.json()["groups"] == ["mcp-registry-monitor"]

    def test_each_named_key_is_its_own_principal(self):
        """The key's NAME is the identity, so the audit trail can tell two keys
        apart. A shared "network-user" identity would make them indistinguishable."""
        response = _validate(NETWORK_TRUSTED, token=REGISTRY_TOKEN)

        assert response.json()["username"] == "monitoring"
        assert response.json()["client_id"] == "monitoring"


class TestNeitherPathIsAGeneralBypass:
    """Each credential is confined; otherwise it is an admin backdoor."""

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_the_credential_is_refused_outside_its_url_prefix(self, path):
        """A federation token must not open an MCP server, and vice versa."""
        response = _validate(path, token=path.token, url=MCP_URL)

        assert response.status_code == 401

    def test_federation_token_does_not_authenticate_general_registry_api(self):
        response = _validate(FEDERATION, token=FEDERATION_TOKEN, url=REGISTRY_API_URL)

        assert response.status_code == 401

    def test_network_trusted_key_does_not_authenticate_federation_endpoints(self):
        """/api/federation is checked first and separately; the API key is not it.

        The API key would still be accepted here as a REGISTRY API credential --
        what must not happen is it being treated as a federation peer.
        """
        response = _validate(NETWORK_TRUSTED, token=REGISTRY_TOKEN, url=FEDERATION_URL)

        if response.status_code == 200:
            assert response.json()["method"] != "federation-static"

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_a_browser_session_does_not_take_the_static_path(self, path):
        """Ambient cookie auth must go through session validation, not a shared secret.

        Otherwise a cookie carried alongside a leaked static token would be
        upgraded to the static identity.
        """
        response = _validate(
            path, token=path.token, Cookie="mcp_gateway_session=some-session-value"
        )

        if response.status_code == 200:
            assert response.json()["method"] != path.method

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_a_wrong_token_falls_through_instead_of_answering_403(self, path):
        """A near-miss must not be terminal: a real IdP token on the same path
        still has to get its chance, so the answer is a 401 from JWT validation
        (this request's IdP rejects), never a 403 that pre-empts it."""
        response = _validate(path, token="x" * 40)

        assert response.status_code == 401

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_a_token_that_differs_by_one_byte_is_refused(self, path):
        near_miss = path.token[:-1] + ("z" if path.token[-1] != "z" else "y")

        response = _validate(path, token=near_miss)

        assert response.status_code == 401


class TestDisabledByDefault:
    """Neither credential works unless an operator turned it on."""

    def test_federation_static_is_inert_when_disabled(self):
        provider = MagicMock()
        provider.validate_token = MagicMock(side_effect=ValueError("not an IdP token"))
        provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

        with (
            patch.object(server_module, "get_auth_provider", return_value=provider),
            patch.object(server_module, "FEDERATION_STATIC_TOKEN_AUTH_ENABLED", False),
            patch.object(server_module, "FEDERATION_STATIC_TOKEN", FEDERATION_TOKEN),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "Authorization": f"Bearer {FEDERATION_TOKEN}",
                    "X-Original-URL": FEDERATION_URL,
                },
            )

        assert response.status_code == 401

    def test_network_trusted_is_inert_when_disabled(self):
        provider = MagicMock()
        provider.validate_token = MagicMock(side_effect=ValueError("not an IdP token"))
        provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

        with (
            patch.object(server_module, "get_auth_provider", return_value=provider),
            patch.object(server_module, "REGISTRY_STATIC_TOKEN_AUTH_ENABLED", False),
            patch.object(server_module, "_STATIC_TOKEN_MAP", _registry_key_map()),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "Authorization": f"Bearer {REGISTRY_TOKEN}",
                    "X-Original-URL": REGISTRY_API_URL,
                },
            )

        assert response.status_code == 401


class TestMissingOrMalformedCredential:
    """Where the two paths deliberately differ."""

    def test_federation_endpoint_without_a_credential_is_401_immediately(self):
        """The federation path answers directly: these endpoints have no UI flow."""
        response = _validate(FEDERATION)

        assert response.status_code == 401
        assert "WWW-Authenticate" in response.headers

    def test_federation_endpoint_with_a_non_bearer_scheme_is_401(self):
        provider = MagicMock()
        provider.validate_token = MagicMock(side_effect=ValueError("not an IdP token"))
        provider.get_provider_info = MagicMock(return_value={"provider_type": "keycloak"})

        with (
            patch.object(server_module, "get_auth_provider", return_value=provider),
            patch.object(server_module, "FEDERATION_STATIC_TOKEN_AUTH_ENABLED", True),
            patch.object(server_module, "FEDERATION_STATIC_TOKEN", FEDERATION_TOKEN),
        ):
            response = TestClient(server_module.app).get(
                "/validate",
                headers={
                    "Authorization": f"Basic {FEDERATION_TOKEN}",
                    "X-Original-URL": FEDERATION_URL,
                },
            )

        assert response.status_code == 401

    def test_registry_api_without_a_credential_falls_through_to_session_validation(self):
        """The registry API is also reached by browsers and IdP clients, so a
        missing static credential must not pre-empt those paths."""
        response = _validate(NETWORK_TRUSTED)

        assert response.status_code == 401
        assert "WWW-Authenticate" in response.headers


class TestStaticPathsMintOnlyWhatTheyShould:
    """Both blocks run BEFORE the generic hop's CSRF gate."""

    @pytest.fixture(autouse=True)
    def _nginx_marker(self, monkeypatch):
        """Supply the marker nginx force-sets.

        Without it the generic mint refuses for a DIFFERENT reason (bypass guard),
        which would let this test pass even if a static path did try to mint.
        """
        monkeypatch.setattr(
            server_module.settings,
            "auth_server_nginx_marker_secret",
            NGINX_MARKER,
            raising=False,
        )

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_no_generic_hop_token_is_minted(self, path):
        """A generic token here would skip the CSRF gate these paths never run.

        The request carries everything a generic mint needs -- resolved upstream,
        entity kind and path, a state-changing verb, and the nginx marker -- so the
        absent token is the static path declining, not a missing precondition.
        """
        response = _validate(
            path,
            token=path.token,
            **{
                "X-Generic-Proxy-Kind": "skill",
                "X-Entity-Path": "skills/proxy-demo",
                "X-Original-Method": "DELETE",
                "X-Resolved-Generic-Upstream": "https://backend.internal/hook",
                "X-Validate-Source-Secret": NGINX_MARKER,
            },
        )

        assert response.status_code == 200
        assert "X-Internal-Token-Generic" not in response.headers

    @pytest.mark.parametrize("path", BOTH, ids=repr)
    def test_registry_api_hop_token_is_minted_for_the_api_marker(self, path):
        """Both identities need to reach /api/*, which requires this token."""
        response = _validate(
            path,
            token=path.token,
            **{
                "X-Registry-Api-Auth": "1",
                "X-Validate-Source-Secret": NGINX_MARKER,
            },
        )

        assert response.status_code == 200
        claims = verify_registry_ui_token(response.headers["X-Internal-Token-Registry"])
        assert claims.get("named_api_key", False) is (path is NETWORK_TRUSTED)
