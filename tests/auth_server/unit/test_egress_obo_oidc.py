"""Unit tests for the generic OIDC branch of the OBO token-exchange engine.

Covers the RFC 8693 request body (``resource`` for an https target,
``audience`` for a bare client id, ``scope`` only when configured), token
endpoint client authentication taken from discovery, the exchanged-token
verification that runs before anything is forwarded, and discovery failures
staying inside the typed error family. One test runs the real OidcProvider
verifier end to end against a signed token.
"""

import base64
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

from auth_server import egress_obo
from auth_server.egress_obo import (
    OboConfigError,
    OboExchangeError,
    OboReauthRequired,
    obo_exchange,
)

pytestmark = [pytest.mark.unit]

TARGET_URL: str = "https://orders-mcp.example.com/mcp"
TOKEN_URL: str = "https://idp.example.com/connect/token"
JWKS_URL: str = "https://idp.example.com/.well-known/jwks"


class OidcProvider:
    """Stand-in for auth_server.providers.oidc.OidcProvider (the class name sets the kind)."""

    def __init__(
        self,
        method: str = "client_secret_basic",
        leaked: list[str] | None = None,
        verify_error: Exception | None = None,
        discovery_error: bool = False,
    ):
        self.client_id = "gw-client"
        self.client_secret = "gw:secret"  # noqa: S105 - test fixture
        self._method = method
        self.leaked = leaked or []
        self.verify_error = verify_error
        self.discovery_error = discovery_error
        self.checked: list[tuple[str, str, str]] = []

    @property
    def token_url(self) -> str:
        if self.discovery_error:
            raise ValueError("OpenID configuration retrieval failed")
        return TOKEN_URL

    @property
    def jwks_url(self) -> str:
        if self.discovery_error:
            raise ValueError("OpenID configuration retrieval failed")
        return JWKS_URL

    def token_endpoint_auth_method(self) -> str:
        if self._method == "unsupported":
            raise ValueError("neither client_secret_basic nor client_secret_post")
        return self._method

    def exchanged_token_gateway_audiences(
        self, token: str, target_audience: str, subject_token: str
    ) -> list[str]:
        self.checked.append((token, target_audience, subject_token))
        if self.verify_error is not None:
            raise self.verify_error
        return list(self.leaked)


class _FakeResponse:
    def __init__(self, status_code: int, payload: object):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


def _patch_post(monkeypatch, response) -> dict:
    """Patch the guarded client; return a dict that records each POST."""
    capture: dict = {"calls": 0}

    async def _post(url, data=None, headers=None, **kwargs):
        capture["calls"] += 1
        capture["url"] = url
        capture["data"] = data
        capture["headers"] = headers or {}
        return response

    def _fake_shared(*, profile, verify=True):
        client = MagicMock()
        client.post = AsyncMock(side_effect=_post)
        return client

    monkeypatch.setattr("registry.utils.url_guard.shared_guarded_async_client", _fake_shared)
    return capture


class TestOidcKind:
    def test_exact_class_name_is_oidc(self):
        assert egress_obo._idp_kind(OidcProvider()) == "oidc"

    def test_other_names_stay_unsupported(self):
        class OidcLikeProvider:
            pass

        assert egress_obo._idp_kind(OidcLikeProvider()) == "unsupported"


class TestOidcExchangeBody:
    @pytest.mark.asyncio
    async def test_https_target_goes_in_resource(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x", "expires_in": 60}))
        token, expires_in = await obo_exchange(
            OidcProvider(), subject_token="ingress", target_audience=TARGET_URL, scopes=[]
        )
        assert (token, expires_in) == ("x", 60)
        assert cap["url"] == TOKEN_URL
        assert cap["data"] == {
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "subject_token": "ingress",
            "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "requested_token_type": "urn:ietf:params:oauth:token-type:access_token",
            "resource": TARGET_URL,
        }

    @pytest.mark.asyncio
    async def test_bare_client_id_goes_in_audience(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        await obo_exchange(
            OidcProvider(), subject_token="ingress", target_audience="orders-api", scopes=[]
        )
        assert cap["data"]["audience"] == "orders-api"
        assert "resource" not in cap["data"]

    @pytest.mark.asyncio
    async def test_scope_sent_only_when_configured(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        await obo_exchange(
            OidcProvider(),
            subject_token="ingress",
            target_audience=TARGET_URL,
            scopes=["orders.read", "orders.write"],
        )
        assert cap["data"]["scope"] == "orders.read orders.write"

    @pytest.mark.asyncio
    async def test_basic_client_auth_uses_header(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        await obo_exchange(OidcProvider(), subject_token="s", target_audience=TARGET_URL)
        assert "client_secret" not in cap["data"]
        assert "client_id" not in cap["data"]
        encoded = cap["headers"]["Authorization"].removeprefix("Basic ")
        assert base64.b64decode(encoded).decode() == "gw-client:gw%3Asecret"

    @pytest.mark.asyncio
    async def test_post_client_auth_uses_body(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        await obo_exchange(
            OidcProvider(method="client_secret_post"), subject_token="s", target_audience=TARGET_URL
        )
        assert cap["data"]["client_id"] == "gw-client"
        assert cap["data"]["client_secret"] == "gw:secret"  # noqa: S105 - test fixture
        assert "Authorization" not in cap["headers"]

    @pytest.mark.asyncio
    async def test_unsupported_client_auth_sends_nothing(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        with pytest.raises(OboConfigError):
            await obo_exchange(
                OidcProvider(method="unsupported"), subject_token="s", target_audience=TARGET_URL
            )
        assert cap["calls"] == 0

    @pytest.mark.asyncio
    async def test_discovery_failure_is_typed_and_sends_nothing(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        with pytest.raises(OboExchangeError, match="discovery"):
            await obo_exchange(
                OidcProvider(discovery_error=True), subject_token="s", target_audience=TARGET_URL
            )
        assert cap["calls"] == 0

    @pytest.mark.asyncio
    async def test_missing_target_sends_nothing(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "x"}))
        with pytest.raises(OboConfigError):
            await obo_exchange(OidcProvider(), subject_token="s", target_audience="  ")
        assert cap["calls"] == 0

    @pytest.mark.asyncio
    async def test_invalid_grant_maps_to_reauth(self, monkeypatch):
        _patch_post(monkeypatch, _FakeResponse(400, {"error": "invalid_grant"}))
        with pytest.raises(OboReauthRequired):
            await obo_exchange(OidcProvider(), subject_token="s", target_audience=TARGET_URL)

    @pytest.mark.asyncio
    async def test_invalid_client_maps_to_config(self, monkeypatch):
        _patch_post(monkeypatch, _FakeResponse(401, {"error": "invalid_client"}))
        with pytest.raises(OboConfigError):
            await obo_exchange(OidcProvider(), subject_token="s", target_audience=TARGET_URL)


class TestOidcExchangedTokenGuard:
    @pytest.mark.asyncio
    async def test_verifier_runs_on_the_returned_token(self, monkeypatch):
        _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "minted"}))
        provider = OidcProvider()
        await obo_exchange(provider, subject_token="ingress", target_audience=TARGET_URL)
        assert provider.checked == [("minted", TARGET_URL, "ingress")]

    @pytest.mark.asyncio
    async def test_refuses_token_the_gateway_would_accept(self, monkeypatch):
        _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "minted"}))
        with pytest.raises(OboConfigError, match="itself would accept"):
            await obo_exchange(
                OidcProvider(leaked=["https://gateway.example.com"]),
                subject_token="ingress",
                target_audience=TARGET_URL,
            )

    @pytest.mark.asyncio
    async def test_refuses_token_that_fails_verification(self, monkeypatch):
        _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "minted"}))
        with pytest.raises(OboExchangeError, match="failed verification"):
            await obo_exchange(
                OidcProvider(verify_error=ValueError("sub mismatch")),
                subject_token="ingress",
                target_audience=TARGET_URL,
            )

    @pytest.mark.asyncio
    async def test_provider_without_verifier_sends_nothing(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "minted"}))
        provider = OidcProvider()
        provider.exchanged_token_gateway_audiences = None
        with pytest.raises(OboConfigError, match="cannot verify"):
            await obo_exchange(provider, subject_token="ingress", target_audience=TARGET_URL)
        assert cap["calls"] == 0

    @pytest.mark.asyncio
    async def test_http_jwks_url_is_blocked(self, monkeypatch):
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": "minted"}))
        provider = OidcProvider()
        with patch.object(OidcProvider, "jwks_url", "http://idp.example.com/jwks"):
            with pytest.raises(OboExchangeError, match="JWKS"):
                await obo_exchange(provider, subject_token="ingress", target_audience=TARGET_URL)
        assert cap["calls"] == 0


class TestRealOidcProviderEndToEnd:
    """Drive obo_exchange with the real OidcProvider and a signed exchanged token."""

    @pytest.fixture(scope="class")
    def signing(self):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
        jwk["kid"] = "k1"
        return key, {"keys": [jwk]}

    def _provider(self, jwks):
        from auth_server.providers.oidc import OidcProvider as RealOidcProvider

        provider = RealOidcProvider(
            issuer="https://idp.example.com",
            client_id="gw-client",
            client_secret="gw-secret",  # noqa: S106 - test fixture
            allowed_audiences=["https://gateway.example.com"],
        )
        discovery = {
            "issuer": "https://idp.example.com",
            "token_endpoint": TOKEN_URL,
            "jwks_uri": JWKS_URL,
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
        }
        return provider, discovery

    def _minted(self, key, aud) -> str:
        now = int(time.time())
        claims = {
            "iss": "https://idp.example.com",
            "sub": "user-1",
            "aud": aud,
            "iat": now,
            "exp": now + 300,
        }
        return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})

    @pytest.mark.asyncio
    async def test_safe_token_is_returned(self, monkeypatch, signing):
        key, jwks = signing
        provider, discovery = self._provider(jwks)
        subject = jwt.encode({"sub": "user-1"}, "k" * 32, algorithm="HS256")
        minted = self._minted(key, TARGET_URL)
        cap = _patch_post(monkeypatch, _FakeResponse(200, {"access_token": minted}))
        with (
            patch.object(provider, "_fetch_shared_openid_configuration", return_value=discovery),
            patch.object(provider, "get_jwks", return_value=jwks),
        ):
            token, _ = await obo_exchange(
                provider, subject_token=subject, target_audience=TARGET_URL
            )
        assert token == minted
        assert cap["data"]["client_secret"] == "gw-secret"  # noqa: S105 - test fixture

    @pytest.mark.asyncio
    async def test_token_also_audienced_to_gateway_is_refused(self, monkeypatch, signing):
        key, jwks = signing
        provider, discovery = self._provider(jwks)
        subject = jwt.encode({"sub": "user-1"}, "k" * 32, algorithm="HS256")
        minted = self._minted(key, [TARGET_URL, "https://gateway.example.com"])
        _patch_post(monkeypatch, _FakeResponse(200, {"access_token": minted}))
        with (
            patch.object(provider, "_fetch_shared_openid_configuration", return_value=discovery),
            patch.object(provider, "get_jwks", return_value=jwks),
        ):
            with pytest.raises(OboConfigError):
                await obo_exchange(provider, subject_token=subject, target_audience=TARGET_URL)

    @pytest.mark.asyncio
    async def test_token_for_another_user_is_refused(self, monkeypatch, signing):
        key, jwks = signing
        provider, discovery = self._provider(jwks)
        subject = jwt.encode({"sub": "someone-else"}, "k" * 32, algorithm="HS256")
        minted = self._minted(key, TARGET_URL)
        _patch_post(monkeypatch, _FakeResponse(200, {"access_token": minted}))
        with (
            patch.object(provider, "_fetch_shared_openid_configuration", return_value=discovery),
            patch.object(provider, "get_jwks", return_value=jwks),
        ):
            with pytest.raises(OboExchangeError, match="failed verification"):
                await obo_exchange(provider, subject_token=subject, target_audience=TARGET_URL)


class TestOboSubjectPrincipalWithOidcUsernameClaim:
    """The OBO subject binding accepts the generic OIDC provider's username claim.

    /validate mints the internal token over OIDC_USERNAME_CLAIM. An IdP that sends
    no preferred_username (and a GUID sub) must still match on that claim.
    """

    @staticmethod
    def _subject(claims: dict) -> str:
        import jwt as _jwt

        return _jwt.encode(claims, "test-secret", algorithm="HS256")

    def test_matches_on_configured_claim(self, monkeypatch):
        from auth_server.server import _obo_subject_matches_principal

        monkeypatch.setenv("AUTH_PROVIDER", "oidc")
        monkeypatch.setenv("OIDC_USERNAME_CLAIM", "email")
        token = self._subject({"sub": "5f0c-guid", "email": "user@example.com"})
        assert _obo_subject_matches_principal(token, {"sub": "user@example.com"})

    def test_other_user_still_refused(self, monkeypatch):
        from auth_server.server import _obo_subject_matches_principal

        monkeypatch.setenv("AUTH_PROVIDER", "oidc")
        monkeypatch.setenv("OIDC_USERNAME_CLAIM", "email")
        token = self._subject({"sub": "5f0c-guid", "email": "other@example.com"})
        assert not _obo_subject_matches_principal(token, {"sub": "user@example.com"})

    def test_claim_ignored_for_other_providers(self, monkeypatch):
        from auth_server.server import _obo_subject_matches_principal

        monkeypatch.setenv("AUTH_PROVIDER", "keycloak")
        monkeypatch.setenv("OIDC_USERNAME_CLAIM", "email")
        token = self._subject({"sub": "5f0c-guid", "email": "user@example.com"})
        assert not _obo_subject_matches_principal(token, {"sub": "user@example.com"})

    def test_non_string_claim_ignored(self, monkeypatch):
        from auth_server.server import _obo_subject_matches_principal

        monkeypatch.setenv("AUTH_PROVIDER", "oidc")
        monkeypatch.setenv("OIDC_USERNAME_CLAIM", "email")
        token = self._subject({"sub": "5f0c-guid", "email": ["user@example.com"]})
        assert not _obo_subject_matches_principal(token, {"sub": "user@example.com"})
