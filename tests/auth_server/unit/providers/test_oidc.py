"""Unit tests for the generic OpenID Connect provider (AUTH_PROVIDER=oidc).

Tokens are signed with real RSA and EC keys and verified through the real
PyJWT path; only discovery, the JWKS fetch and outbound HTTP are patched.
"""

import base64
import json
import time
from unittest.mock import MagicMock, patch

import jwt
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from jwt.algorithms import ECAlgorithm, RSAAlgorithm

from auth_server.providers.base import IdTokenVerificationError
from auth_server.providers.oidc import (
    CLIENT_SECRET_BASIC,
    CLIENT_SECRET_POST,
    DEFAULT_ALLOWED_ALGORITHMS,
    OidcProvider,
    client_auth_request_parts,
    parse_allowed_algorithms,
    select_client_auth_method,
)

pytestmark = [pytest.mark.unit, pytest.mark.auth]

ISSUER: str = "https://idp.example.com"
CLIENT_ID: str = "gateway-web"
CLIENT_SECRET: str = "web-secret"  # noqa: S105 - test fixture, not a real secret
GATEWAY_AUDIENCE: str = "https://gateway.example.com"
TARGET_AUDIENCE: str = "https://orders-mcp.example.com/mcp"
USER_SUB: str = "user-123"

DISCOVERY: dict = {
    "issuer": ISSUER,
    "authorization_endpoint": f"{ISSUER}/connect/authorize",
    "token_endpoint": f"{ISSUER}/connect/token",
    "userinfo_endpoint": f"{ISSUER}/connect/userinfo",
    "jwks_uri": f"{ISSUER}/.well-known/jwks",
    "end_session_endpoint": f"{ISSUER}/connect/endsession",
    "token_endpoint_auth_methods_supported": ["client_secret_basic", "client_secret_post"],
}


def _rsa_keys(kid: str) -> tuple[rsa.RSAPrivateKey, dict]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk.update({"kid": kid, "use": "sig"})
    return private_key, jwk


def _ec_keys(kid: str) -> tuple[ec.EllipticCurvePrivateKey, dict]:
    private_key = ec.generate_private_key(ec.SECP256R1())
    jwk = json.loads(ECAlgorithm.to_jwk(private_key.public_key()))
    jwk.update({"kid": kid, "use": "sig"})
    return private_key, jwk


@pytest.fixture(scope="module")
def keys() -> dict:
    """An RSA key, an EC key, a key the IdP does not publish, and the JWKS."""
    rsa_key, rsa_jwk = _rsa_keys("rsa-1")
    ec_key, ec_jwk = _ec_keys("ec-1")
    foreign_key, _ = _rsa_keys("rsa-1")
    return {
        "rsa": rsa_key,
        "ec": ec_key,
        "foreign": foreign_key,
        "jwks": {"keys": [rsa_jwk, ec_jwk]},
    }


def _claims(**overrides) -> dict:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "aud": GATEWAY_AUDIENCE,
        "sub": USER_SUB,
        "iat": now,
        "exp": now + 300,
        "preferred_username": "alice",
        "email": "alice@example.com",
        "groups": ["mcp-users"],
        "scope": "openid orders.read",
        "client_id": "some-client",
    }
    claims.update(overrides)
    return {key: value for key, value in claims.items() if value is not None}


def _sign(key, claims: dict, alg: str = "RS256", kid: str = "rsa-1") -> str:
    return jwt.encode(claims, key, algorithm=alg, headers={"kid": kid})


def _provider(**overrides) -> OidcProvider:
    kwargs = {
        "issuer": ISSUER,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "allowed_audiences": [GATEWAY_AUDIENCE],
    }
    kwargs.update(overrides)
    return OidcProvider(**kwargs)


@pytest.fixture
def provider(keys):
    """A provider with discovery and the JWKS patched."""
    instance = _provider()
    with (
        patch.object(instance, "_fetch_shared_openid_configuration", return_value=dict(DISCOVERY)),
        patch.object(instance, "get_jwks", return_value=keys["jwks"]),
    ):
        yield instance


def _response(payload: dict, status: int = 200) -> MagicMock:
    response = MagicMock()
    response.json.return_value = payload
    response.status_code = status
    if status >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(f"{status}")
    return response


# =============================================================================
# CONFIGURATION HELPERS
# =============================================================================


class TestParseAllowedAlgorithms:
    def test_empty_gives_default(self):
        assert parse_allowed_algorithms("") == DEFAULT_ALLOWED_ALGORITHMS
        assert parse_allowed_algorithms(None) == DEFAULT_ALLOWED_ALGORITHMS

    def test_comma_and_space_separated(self):
        assert parse_allowed_algorithms("RS256, ES384 RS256") == ("RS256", "ES384")

    @pytest.mark.parametrize("raw", ["none", "RS256 none", "HS256", "RS256,hs512"])
    def test_refuses_none_and_hmac(self, raw):
        with pytest.raises(ValueError):
            parse_allowed_algorithms(raw)

    def test_refuses_list_with_no_names(self):
        with pytest.raises(ValueError):
            parse_allowed_algorithms(" , ")


class TestClientAuthMethod:
    def test_absent_defaults_to_basic(self):
        assert select_client_auth_method({}) == CLIENT_SECRET_BASIC

    def test_post_only(self):
        doc = {"token_endpoint_auth_methods_supported": ["client_secret_post"]}
        assert select_client_auth_method(doc) == CLIENT_SECRET_POST

    def test_prefers_basic_when_both(self):
        assert select_client_auth_method(DISCOVERY) == CLIENT_SECRET_BASIC

    def test_unsupported_methods_raise(self):
        doc = {"token_endpoint_auth_methods_supported": ["private_key_jwt"]}
        with pytest.raises(ValueError):
            select_client_auth_method(doc)

    def test_non_list_raises(self):
        with pytest.raises(ValueError):
            select_client_auth_method({"token_endpoint_auth_methods_supported": "basic"})

    def test_basic_form_encodes_before_base64(self):
        fields, headers = client_auth_request_parts("my client", "p:ss%", CLIENT_SECRET_BASIC)
        assert fields == {}
        encoded = headers["Authorization"].removeprefix("Basic ")
        assert base64.b64decode(encoded).decode() == "my%20client:p%3Ass%25"

    def test_post_puts_credentials_in_body(self):
        fields, headers = client_auth_request_parts("id", "secret", CLIENT_SECRET_POST)
        assert fields == {"client_id": "id", "client_secret": "secret"}
        assert headers == {}

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            client_auth_request_parts("id", "secret", "private_key_jwt")


# =============================================================================
# INITIALIZATION AND DISCOVERY
# =============================================================================


class TestInitAndDiscovery:
    def test_requires_an_audience(self):
        with pytest.raises(ValueError):
            _provider(allowed_audiences=["", ""])

    def test_config_url_from_issuer(self):
        assert _provider(issuer=f"{ISSUER}/").config_url == (
            f"{ISSUER}/.well-known/openid-configuration"
        )

    def test_m2m_has_no_web_client_fallback(self):
        instance = _provider()
        assert instance.m2m_client_id == ""
        assert instance.m2m_client_secret == ""

    def test_endpoints_from_discovery(self, provider):
        assert provider.token_url == DISCOVERY["token_endpoint"]
        assert provider.jwks_url == DISCOVERY["jwks_uri"]
        assert provider.auth_url == DISCOVERY["authorization_endpoint"]
        assert provider.userinfo_url == DISCOVERY["userinfo_endpoint"]
        assert provider.logout_url == DISCOVERY["end_session_endpoint"]
        assert provider.token_endpoint_auth_method() == CLIENT_SECRET_BASIC

    def test_discovery_issuer_must_match(self):
        instance = _provider()
        doc = {**DISCOVERY, "issuer": f"{ISSUER}/"}
        with patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc):
            with pytest.raises(ValueError, match="issuer"):
                _ = instance.token_url

    def test_missing_endpoint_raises(self):
        instance = _provider()
        doc = {k: v for k, v in DISCOVERY.items() if k != "end_session_endpoint"}
        with patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc):
            with pytest.raises(ValueError, match="end_session_endpoint"):
                instance.get_logout_url("https://gateway.example.com/login")

    def test_jwks_cache_keyed_by_discovery_url(self):
        instance = _provider()
        assert instance._jwks_cache_key() == instance.config_url


# =============================================================================
# ACCESS TOKEN VALIDATION
# =============================================================================


class TestValidateToken:
    def test_valid_rs256_token(self, provider, keys):
        result = provider.validate_token(_sign(keys["rsa"], _claims()))
        assert result["valid"] is True
        assert result["method"] == "oidc"
        assert result["username"] == "alice"
        assert result["email"] == "alice@example.com"
        assert result["groups"] == ["mcp-users"]
        assert result["scopes"] == ["openid", "orders.read"]
        assert result["client_id"] == "some-client"

    def test_valid_es256_token(self, provider, keys):
        token = _sign(keys["ec"], _claims(), alg="ES256", kid="ec-1")
        assert provider.validate_token(token)["valid"] is True

    def test_audience_list_containing_gateway(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=["other-api", GATEWAY_AUDIENCE]))
        assert provider.validate_token(token)["valid"] is True

    def test_scp_list_claim(self, provider, keys):
        token = _sign(keys["rsa"], _claims(scope=None, scp=["a", "b"]))
        assert provider.validate_token(token)["scopes"] == ["a", "b"]

    def test_username_falls_back_to_sub(self, provider, keys):
        token = _sign(keys["rsa"], _claims(preferred_username=None))
        assert provider.validate_token(token)["username"] == USER_SUB

    def test_custom_claim_names(self, keys):
        instance = _provider(groups_claim="roles", username_claim="upn", email_claim="mail")
        claims = _claims(roles=["r1"], upn="alice@corp", mail="a@example.com", groups=None)
        with (
            patch.object(
                instance, "_fetch_shared_openid_configuration", return_value=dict(DISCOVERY)
            ),
            patch.object(instance, "get_jwks", return_value=keys["jwks"]),
        ):
            result = instance.validate_token(_sign(keys["rsa"], claims))
        assert result["groups"] == ["r1"]
        assert result["username"] == "alice@corp"
        assert result["email"] == "a@example.com"

    def test_rejects_token_for_another_api(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud="https://other-api.example.com"))
        with pytest.raises(ValueError):
            provider.validate_token(token)

    def test_rejects_issuer_that_is_not_exact(self, provider, keys):
        token = _sign(keys["rsa"], _claims(iss=f"{ISSUER}/"))
        with pytest.raises(ValueError):
            provider.validate_token(token)

    def test_rejects_algorithm_outside_allowlist(self, keys):
        instance = _provider(allowed_algorithms=("RS256",))
        token = _sign(keys["ec"], _claims(), alg="ES256", kid="ec-1")
        with (
            patch.object(
                instance, "_fetch_shared_openid_configuration", return_value=dict(DISCOVERY)
            ),
            patch.object(instance, "get_jwks", return_value=keys["jwks"]),
        ):
            with pytest.raises(ValueError, match="not allowed"):
                instance.validate_token(token)

    def test_rejects_hs256_signed_with_public_material(self, provider):
        token = jwt.encode(_claims(), "a" * 32, algorithm="HS256", headers={"kid": "rsa-1"})
        with pytest.raises(ValueError, match="not allowed"):
            provider.validate_token(token)

    def test_rejects_alg_none(self, provider):
        token = jwt.encode(_claims(), None, algorithm="none", headers={"kid": "rsa-1"})
        with pytest.raises(ValueError):
            provider.validate_token(token)

    def test_rejects_unknown_kid(self, provider, keys):
        with pytest.raises(ValueError, match="kid"):
            provider.validate_token(_sign(keys["rsa"], _claims(), kid="unknown"))

    def test_rejects_missing_kid(self, provider, keys):
        token = jwt.encode(_claims(), keys["rsa"], algorithm="RS256")
        with pytest.raises(ValueError, match="kid"):
            provider.validate_token(token)

    def test_rejects_foreign_signature(self, provider, keys):
        with pytest.raises(ValueError):
            provider.validate_token(_sign(keys["foreign"], _claims()))

    def test_rejects_expired(self, provider, keys):
        now = int(time.time())
        token = _sign(keys["rsa"], _claims(iat=now - 600, exp=now - 300))
        with pytest.raises(ValueError, match="expired"):
            provider.validate_token(token)

    def test_rejects_missing_sub(self, provider, keys):
        with pytest.raises(ValueError):
            provider.validate_token(_sign(keys["rsa"], _claims(sub=None)))

    def test_single_string_groups_claim_is_one_group(self, provider, keys):
        result = provider.validate_token(_sign(keys["rsa"], _claims(groups="mcp-users")))
        assert result["groups"] == ["mcp-users"]

    def test_single_string_groups_claim_is_not_split(self, provider, keys):
        result = provider.validate_token(_sign(keys["rsa"], _claims(groups="mcp users,admins")))
        assert result["groups"] == ["mcp users,admins"]

    @pytest.mark.parametrize("bad", [42, {"g": "admins"}, ["ok", 7]])
    def test_rejects_malformed_groups_claim(self, provider, keys, bad):
        with pytest.raises(ValueError, match="groups"):
            provider.validate_token(_sign(keys["rsa"], _claims(groups=bad)))

    def test_rejects_malformed_token(self, provider):
        with pytest.raises(ValueError):
            provider.validate_token("not-a-jwt")

    def test_ignores_per_server_extra_audiences(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=TARGET_AUDIENCE))
        with pytest.raises(ValueError):
            provider.validate_token(token, extra_audiences=[TARGET_AUDIENCE])

    def test_validate_m2m_token_uses_same_rules(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud="https://other-api.example.com"))
        with pytest.raises(ValueError):
            provider.validate_m2m_token(token)

    def test_self_signed_token(self, provider):
        now = int(time.time())
        claims = {
            "iss": "mcp-auth-server",
            "aud": "mcp-registry",
            "sub": "alice",
            "iat": now,
            "exp": now + 300,
            "token_use": "access",
            "groups": ["g"],
            "scope": "a b",
        }
        secret = "s" * 40
        token = jwt.encode(claims, secret, algorithm="HS256")
        with patch("auth_server.providers.oidc.SECRET_KEY", secret):
            result = provider.validate_token(token)
        assert result["method"] == "self_signed"
        assert result["groups"] == ["g"]
        assert result["scopes"] == ["a", "b"]

    def test_self_signed_token_without_secret_key(self, provider):
        now = int(time.time())
        claims = {"iss": "mcp-auth-server", "aud": "mcp-registry", "exp": now + 300}
        token = jwt.encode(claims, "s" * 40, algorithm="HS256")
        with patch("auth_server.providers.oidc.SECRET_KEY", None):
            with pytest.raises(ValueError):
                provider.validate_token(token)

    def test_accepted_audiences(self, provider):
        assert provider.accepted_audiences() == [GATEWAY_AUDIENCE]


# =============================================================================
# ID TOKEN VERIFICATION
# =============================================================================


class TestValidateIdToken:
    def _id_claims(self, **overrides) -> dict:
        return _claims(aud=CLIENT_ID, nonce="n-1", **overrides)

    def test_valid_with_nonce(self, provider, keys):
        token = _sign(keys["rsa"], self._id_claims())
        claims = provider.validate_id_token(token, expected_nonce="n-1")
        assert claims["sub"] == USER_SUB

    def test_es256_id_token(self, provider, keys):
        token = _sign(keys["ec"], self._id_claims(), alg="ES256", kid="ec-1")
        assert provider.validate_id_token(token, expected_nonce="n-1")["sub"] == USER_SUB

    def test_nonce_mismatch(self, provider, keys):
        token = _sign(keys["rsa"], self._id_claims())
        with pytest.raises(IdTokenVerificationError):
            provider.validate_id_token(token, expected_nonce="other")

    def test_wrong_audience(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud="someone-else", nonce="n-1"))
        with pytest.raises(IdTokenVerificationError):
            provider.validate_id_token(token, expected_nonce="n-1")

    def test_several_audiences_need_azp(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=[CLIENT_ID, "other"], nonce="n-1"))
        with pytest.raises(IdTokenVerificationError, match="azp"):
            provider.validate_id_token(token, expected_nonce="n-1")

    def test_several_audiences_with_our_azp(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=[CLIENT_ID, "other"], azp=CLIENT_ID, nonce="n-1"))
        assert provider.validate_id_token(token, expected_nonce="n-1")["sub"] == USER_SUB

    def test_foreign_signature(self, provider, keys):
        token = _sign(keys["foreign"], self._id_claims())
        with pytest.raises(IdTokenVerificationError):
            provider.validate_id_token(token, expected_nonce="n-1")

    def test_missing_sub(self, provider, keys):
        token = _sign(keys["rsa"], self._id_claims(sub=None))
        with pytest.raises(IdTokenVerificationError, match="sub"):
            provider.validate_id_token(token, expected_nonce="n-1")

    def test_hs256_refused(self, provider):
        token = jwt.encode(self._id_claims(), "a" * 32, algorithm="HS256", headers={"kid": "x"})
        with pytest.raises(IdTokenVerificationError, match="algorithm"):
            provider.validate_id_token(token, expected_nonce="n-1")


# =============================================================================
# OBO EXCHANGED TOKEN VERIFICATION
# =============================================================================


def _subject_token(sub: str = USER_SUB) -> str:
    return jwt.encode({"iss": ISSUER, "sub": sub}, "k" * 32, algorithm="HS256")


class TestExchangedTokenGatewayAudiences:
    def test_target_only_is_safe(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=TARGET_AUDIENCE))
        assert (
            provider.exchanged_token_gateway_audiences(token, TARGET_AUDIENCE, _subject_token())
            == []
        )

    def test_reports_gateway_audience(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=[TARGET_AUDIENCE, GATEWAY_AUDIENCE]))
        assert provider.exchanged_token_gateway_audiences(
            token, TARGET_AUDIENCE, _subject_token()
        ) == [GATEWAY_AUDIENCE]

    def test_missing_target_audience(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud="https://elsewhere.example.com"))
        with pytest.raises(IdTokenVerificationError):
            provider.exchanged_token_gateway_audiences(token, TARGET_AUDIENCE, _subject_token())

    def test_subject_mismatch(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=TARGET_AUDIENCE, sub="someone-else"))
        with pytest.raises(IdTokenVerificationError, match="sub"):
            provider.exchanged_token_gateway_audiences(token, TARGET_AUDIENCE, _subject_token())

    def test_missing_sub(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=TARGET_AUDIENCE, sub=None))
        with pytest.raises(IdTokenVerificationError):
            provider.exchanged_token_gateway_audiences(token, TARGET_AUDIENCE, _subject_token())

    def test_wrong_issuer(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=TARGET_AUDIENCE, iss="https://evil.example.com"))
        with pytest.raises(IdTokenVerificationError):
            provider.exchanged_token_gateway_audiences(token, TARGET_AUDIENCE, _subject_token())

    def test_undecodable_subject_token(self, provider, keys):
        token = _sign(keys["rsa"], _claims(aud=TARGET_AUDIENCE))
        with pytest.raises(IdTokenVerificationError):
            provider.exchanged_token_gateway_audiences(token, TARGET_AUDIENCE, "garbage")


# =============================================================================
# OAUTH FLOWS
# =============================================================================


class TestFlows:
    def test_code_exchange_with_basic_auth(self, provider):
        with patch("auth_server.providers.oidc.requests.post") as post:
            post.return_value = _response({"access_token": "at"})
            assert provider.exchange_code_for_token("code-1", "https://gw/cb") == {
                "access_token": "at"
            }
        _, kwargs = post.call_args
        assert post.call_args.args[0] == DISCOVERY["token_endpoint"]
        assert kwargs["data"] == {
            "grant_type": "authorization_code",
            "code": "code-1",
            "redirect_uri": "https://gw/cb",
        }
        assert kwargs["headers"]["Authorization"].startswith("Basic ")

    def test_code_exchange_with_post_auth(self):
        instance = _provider()
        doc = {**DISCOVERY, "token_endpoint_auth_methods_supported": ["client_secret_post"]}
        with (
            patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc),
            patch("auth_server.providers.oidc.requests.post") as post,
        ):
            post.return_value = _response({"access_token": "at"})
            instance.exchange_code_for_token("code-1", "https://gw/cb")
        _, kwargs = post.call_args
        assert kwargs["data"]["client_secret"] == CLIENT_SECRET
        assert "Authorization" not in kwargs["headers"]

    def test_code_exchange_failure(self, provider):
        with patch("auth_server.providers.oidc.requests.post") as post:
            post.return_value = _response({}, status=400)
            with pytest.raises(ValueError, match="Token exchange failed"):
                provider.exchange_code_for_token("code-1", "https://gw/cb")

    def test_refresh_token(self, provider):
        with patch("auth_server.providers.oidc.requests.post") as post:
            post.return_value = _response({"access_token": "new"})
            assert provider.refresh_token("rt")["access_token"] == "new"
        assert post.call_args.kwargs["data"]["grant_type"] == "refresh_token"

    def test_refresh_failure(self, provider):
        with patch("auth_server.providers.oidc.requests.post") as post:
            post.return_value = _response({}, status=401)
            with pytest.raises(ValueError, match="refresh"):
                provider.refresh_token("rt")

    def test_m2m_requires_explicit_credentials(self, provider):
        with pytest.raises(ValueError, match="OIDC_M2M_CLIENT_ID"):
            provider.get_m2m_token()

    def test_m2m_with_configured_credentials(self, keys):
        instance = _provider(m2m_client_id="m2m", m2m_client_secret="m2m-secret")  # noqa: S106
        with (
            patch.object(
                instance, "_fetch_shared_openid_configuration", return_value=dict(DISCOVERY)
            ),
            patch("auth_server.providers.oidc.requests.post") as post,
        ):
            post.return_value = _response({"access_token": "m2m-token"})
            assert instance.get_m2m_token(scope="orders.read")["access_token"] == "m2m-token"
        data = post.call_args.kwargs["data"]
        assert data == {"grant_type": "client_credentials", "scope": "orders.read"}
        encoded = post.call_args.kwargs["headers"]["Authorization"].removeprefix("Basic ")
        assert base64.b64decode(encoded).decode() == "m2m:m2m-secret"

    def test_m2m_failure(self, provider):
        with patch("auth_server.providers.oidc.requests.post") as post:
            post.return_value = _response({}, status=401)
            with pytest.raises(ValueError, match="M2M"):
                provider.get_m2m_token(client_id="a", client_secret="b")  # noqa: S106

    def test_user_info(self, provider):
        with patch("auth_server.providers.oidc.requests.get") as get:
            get.return_value = _response({"sub": USER_SUB})
            assert provider.get_user_info("at") == {"sub": USER_SUB}
        assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer at"}

    def test_user_info_failure(self, provider):
        with patch("auth_server.providers.oidc.requests.get") as get:
            get.return_value = _response({}, status=401)
            with pytest.raises(ValueError):
                provider.get_user_info("at")

    def test_auth_url(self, provider):
        url = provider.get_auth_url("https://gw/cb", "state-1")
        assert url.startswith(DISCOVERY["authorization_endpoint"] + "?")
        assert "scope=openid+profile+email" in url
        assert "state=state-1" in url

    def test_logout_url(self, provider):
        url = provider.get_logout_url("https://gw/login")
        assert url.startswith(DISCOVERY["end_session_endpoint"] + "?")
        assert "post_logout_redirect_uri=https%3A%2F%2Fgw%2Flogin" in url

    def test_metadata_is_discovery(self, provider):
        assert provider.authorization_server_metadata()["issuer"] == ISSUER
        assert provider.authorization_server_issuer() == ISSUER

    def test_provider_info_has_no_secret(self, provider):
        info = provider.get_provider_info()
        assert info["provider_type"] == "oidc"
        assert CLIENT_SECRET not in json.dumps(info)

    def test_provider_info_when_discovery_fails(self):
        instance = _provider()
        with patch.object(
            instance, "_fetch_shared_openid_configuration", side_effect=ValueError("down")
        ):
            assert instance.get_provider_info()["status"] == "discovery_unavailable"


class TestGetJwks:
    def test_fetches_and_caches(self, keys):
        instance = _provider(issuer="https://jwks-cache.example.com")
        doc = {**DISCOVERY, "issuer": "https://jwks-cache.example.com"}
        with (
            patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc),
            patch("auth_server.providers.oidc.requests.get") as get,
        ):
            get.return_value = _response(keys["jwks"])
            assert instance.get_jwks() == keys["jwks"]
            assert instance.get_jwks() == keys["jwks"]
        assert get.call_count == 1
        instance._jwks_cache = None

    def test_stale_copy_on_failure(self, keys):
        instance = _provider(issuer="https://jwks-stale.example.com")
        doc = {**DISCOVERY, "issuer": "https://jwks-stale.example.com"}
        instance._jwks_cache = keys["jwks"]
        instance._jwks_cache_time = 0.0
        with (
            patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc),
            patch(
                "auth_server.providers.oidc.requests.get",
                side_effect=requests.ConnectionError("down"),
            ),
        ):
            assert instance.get_jwks() == keys["jwks"]
        instance._jwks_cache = None

    def test_failure_without_cache(self):
        instance = _provider(issuer="https://jwks-none.example.com")
        doc = {**DISCOVERY, "issuer": "https://jwks-none.example.com"}
        with (
            patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc),
            patch(
                "auth_server.providers.oidc.requests.get",
                side_effect=requests.ConnectionError("down"),
            ),
        ):
            with pytest.raises(ValueError, match="JWKS"):
                instance.get_jwks()

    def test_rejects_document_without_keys(self):
        instance = _provider(issuer="https://jwks-bad.example.com")
        doc = {**DISCOVERY, "issuer": "https://jwks-bad.example.com"}
        with (
            patch.object(instance, "_fetch_shared_openid_configuration", return_value=doc),
            patch("auth_server.providers.oidc.requests.get") as get,
        ):
            get.return_value = _response({"nope": []})
            with pytest.raises(ValueError, match="keys"):
                instance.get_jwks()


# =============================================================================
# FACTORY
# =============================================================================


class TestFactory:
    @pytest.fixture
    def env(self, monkeypatch):
        for name in (
            "OIDC_ALLOWED_AUDIENCES",
            "OIDC_SCOPES",
            "OIDC_ALLOWED_ALGS",
            "OIDC_GROUPS_CLAIM",
            "OIDC_M2M_CLIENT_ID",
            "OIDC_M2M_CLIENT_SECRET",
            "AUTH_SERVER_EXTERNAL_URL",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("OIDC_ISSUER", ISSUER)
        monkeypatch.setenv("OIDC_CLIENT_ID", CLIENT_ID)
        monkeypatch.setenv("OIDC_CLIENT_SECRET", CLIENT_SECRET)
        monkeypatch.setenv("REGISTRY_URL", "https://gateway.example.com/")
        return monkeypatch

    def test_creates_provider_with_defaults(self, env):
        from auth_server.providers.factory import get_auth_provider

        instance = get_auth_provider("oidc")
        assert type(instance).__name__ == "OidcProvider"
        assert instance.allowed_audiences == [GATEWAY_AUDIENCE, f"{GATEWAY_AUDIENCE}/"]
        assert instance.scopes == ["openid", "profile", "email"]
        assert instance.allowed_algorithms == DEFAULT_ALLOWED_ALGORITHMS
        assert instance.groups_claim == "groups"
        assert instance.m2m_client_id == ""

    def test_external_url_wins_over_registry_url(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.setenv("AUTH_SERVER_EXTERNAL_URL", "https://public.example.com")
        assert get_auth_provider("oidc").allowed_audiences == [
            "https://public.example.com",
            "https://public.example.com/",
        ]

    def test_default_accepts_the_trailing_slash_form(self, env):
        """A client that parses the bare-origin resource as a URL sends it with a
        trailing slash, and an exact-match IdP puts that in aud."""
        from auth_server.providers.factory import get_auth_provider

        audiences = get_auth_provider("oidc").allowed_audiences
        assert "https://gateway.example.com/" in audiences
        assert all(a.startswith("https://gateway.example.com") for a in audiences)

    def test_explicit_audiences(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.setenv("OIDC_ALLOWED_AUDIENCES", "api-a, https://b.example.com api-a")
        assert get_auth_provider("oidc").allowed_audiences == ["api-a", "https://b.example.com"]

    def test_missing_required_vars(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.delenv("OIDC_ISSUER")
        env.delenv("OIDC_CLIENT_SECRET")
        with pytest.raises(ValueError, match="OIDC_ISSUER, OIDC_CLIENT_SECRET"):
            get_auth_provider("oidc")

    def test_no_audience_source(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.delenv("REGISTRY_URL")
        with pytest.raises(ValueError, match="OIDC_ALLOWED_AUDIENCES"):
            get_auth_provider("oidc")

    def test_scopes_must_include_openid(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.setenv("OIDC_SCOPES", "profile email")
        with pytest.raises(ValueError, match="openid"):
            get_auth_provider("oidc")

    def test_hmac_algorithm_refused(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.setenv("OIDC_ALLOWED_ALGS", "RS256 HS256")
        with pytest.raises(ValueError, match="HS256"):
            get_auth_provider("oidc")

    def test_m2m_credentials(self, env):
        from auth_server.providers.factory import get_auth_provider

        env.setenv("OIDC_M2M_CLIENT_ID", "m2m")
        env.setenv("OIDC_M2M_CLIENT_SECRET", "m2m-secret")
        instance = get_auth_provider("oidc")
        assert (instance.m2m_client_id, instance.m2m_client_secret) == ("m2m", "m2m-secret")
