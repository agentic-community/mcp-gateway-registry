"""Unit tests for the auth server's generic OIDC browser login wiring.

Covers endpoint resolution from discovery at startup, the callback's user
mapping (verified id_token first, UserInfo for groups only when the subjects
match), token endpoint client authentication on the code exchange, and the
RP-initiated logout parameters.
"""

import asyncio
import base64
import urllib.parse
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest
from fastapi import HTTPException

import auth_server.server as server_module

pytestmark = [pytest.mark.unit, pytest.mark.auth]

PROVIDER_CONFIG: dict = {
    "client_id": "gw-client",
    "client_secret": "gw-secret",
    "token_url": "https://idp.example.com/connect/token",
    "user_info_url": "https://idp.example.com/connect/userinfo",
    "grant_type": "authorization_code",
    "token_endpoint_auth_method": "client_secret_basic",
}

ID_CLAIMS: dict = {
    "sub": "user-1",
    "preferred_username": "alice",
    "email": "alice@example.com",
    "name": "Alice",
    "groups": ["mcp-users"],
}


def _map(token_data: dict, claims: dict, user_info: object = None, user_info_error=None):
    verify = Mock(return_value=claims)
    get_info = AsyncMock(return_value=user_info, side_effect=user_info_error)
    with (
        patch.object(server_module, "_verify_id_token_or_deny", verify),
        patch.object(server_module, "get_user_info", get_info),
    ):
        result = asyncio.run(server_module._map_oidc_login(token_data, PROVIDER_CONFIG, "n-1"))
    return result, verify, get_info


class TestProviderSets:
    def test_oidc_is_an_oidc_login_provider(self):
        assert "oidc" in server_module._OIDC_LOGIN_PROVIDERS

    def test_oidc_bearer_can_use_the_obo_cache(self):
        assert "oidc" in server_module._OBO_SUBJECT_VERIFIED_METHODS


class TestMapOidcLogin:
    def test_groups_from_verified_id_token(self, monkeypatch):
        monkeypatch.delenv("OIDC_GROUPS_CLAIM", raising=False)
        result, verify, get_info = _map({"id_token": "idt", "access_token": "at"}, ID_CLAIMS)
        assert result == {
            "username": "alice",
            "email": "alice@example.com",
            "name": "Alice",
            "subject": "user-1",
            "groups": ["mcp-users"],
        }
        verify.assert_called_once_with("oidc", "idt", expected_nonce="n-1")
        get_info.assert_not_called()

    def test_single_string_groups_claim_is_one_group(self, monkeypatch):
        monkeypatch.delenv("OIDC_GROUPS_CLAIM", raising=False)
        claims = {**ID_CLAIMS, "groups": "mcp-users"}
        result, _verify, _get_info = _map({"id_token": "idt", "access_token": "at"}, claims)
        assert result["groups"] == ["mcp-users"]

    def test_missing_id_token_denies(self):
        with pytest.raises(HTTPException) as exc:
            _map({"access_token": "at"}, ID_CLAIMS)
        assert exc.value.status_code == 401

    def test_groups_from_userinfo_when_subject_matches(self, monkeypatch):
        monkeypatch.delenv("OIDC_GROUPS_CLAIM", raising=False)
        claims = {k: v for k, v in ID_CLAIMS.items() if k != "groups"}
        user_info = {"sub": "user-1", "groups": ["from-userinfo"]}
        result, _, get_info = _map({"id_token": "idt", "access_token": "at"}, claims, user_info)
        assert result["groups"] == ["from-userinfo"]
        assert result["subject"] == "user-1"
        get_info.assert_awaited_once()

    def test_userinfo_subject_mismatch_denies(self):
        claims = {k: v for k, v in ID_CLAIMS.items() if k != "groups"}
        with pytest.raises(HTTPException) as exc:
            _map(
                {"id_token": "idt", "access_token": "at"},
                claims,
                {"sub": "someone-else", "groups": ["admins"]},
            )
        assert exc.value.status_code == 401

    def test_userinfo_failure_denies(self):
        claims = {k: v for k, v in ID_CLAIMS.items() if k != "groups"}
        with pytest.raises(HTTPException) as exc:
            _map(
                {"id_token": "idt", "access_token": "at"},
                claims,
                user_info_error=RuntimeError("down"),
            )
        assert exc.value.status_code == 401

    def test_malformed_groups_claim_denies(self):
        claims = {**ID_CLAIMS, "groups": {"name": "mcp-users"}}
        with pytest.raises(HTTPException) as exc:
            _map({"id_token": "idt", "access_token": "at"}, claims)
        assert exc.value.status_code == 401

    def test_custom_claim_names(self, monkeypatch):
        monkeypatch.setenv("OIDC_GROUPS_CLAIM", "role")
        monkeypatch.setenv("OIDC_USERNAME_CLAIM", "upn")
        monkeypatch.setenv("OIDC_EMAIL_CLAIM", "mail")
        claims = {"sub": "user-1", "role": ["r1"], "upn": "alice@corp", "mail": "a@example.com"}
        result, _, _ = _map({"id_token": "idt", "access_token": "at"}, claims)
        assert result["groups"] == ["r1"]
        assert result["username"] == "alice@corp"
        assert result["email"] == "a@example.com"

    def test_username_falls_back_to_sub(self, monkeypatch):
        monkeypatch.delenv("OIDC_USERNAME_CLAIM", raising=False)
        claims = {"sub": "user-1", "groups": []}
        result, _, _ = _map({"id_token": "idt", "access_token": "at"}, claims)
        assert result["username"] == "user-1"


class TestResolveOidcEndpoints:
    def _config(self) -> dict:
        return {"providers": {"oidc": {"auth_url": "", "token_url": "", "scopes": ["openid"]}}}

    def test_disabled_leaves_entry_alone(self, monkeypatch):
        monkeypatch.setenv("OIDC_ENABLED", "false")
        config = self._config()
        server_module._resolve_oidc_endpoints(config)
        assert config == self._config()

    def test_enabled_fills_from_discovery(self, monkeypatch):
        monkeypatch.setenv("OIDC_ENABLED", "true")
        fake = SimpleNamespace(
            auth_url="https://idp.example.com/authorize",
            token_url="https://idp.example.com/token",
            userinfo_url="https://idp.example.com/userinfo",
            logout_url="https://idp.example.com/logout",
            scopes=["openid", "profile", "groups"],
            token_endpoint_auth_method=lambda: "client_secret_post",
        )
        config = self._config()
        with patch("providers.factory._create_oidc_provider", return_value=fake):
            server_module._resolve_oidc_endpoints(config)
        entry = config["providers"]["oidc"]
        assert entry["auth_url"] == fake.auth_url
        assert entry["token_url"] == fake.token_url
        assert entry["user_info_url"] == fake.userinfo_url
        assert entry["logout_url"] == fake.logout_url
        assert entry["scopes"] == ["openid", "profile", "groups"]
        assert entry["token_endpoint_auth_method"] == "client_secret_post"

    def test_logout_is_optional(self, monkeypatch):
        monkeypatch.setenv("OIDC_ENABLED", "true")

        class _NoLogout(SimpleNamespace):
            @property
            def logout_url(self):
                raise ValueError("no end_session_endpoint")

        fake = _NoLogout(
            auth_url="a",
            token_url="t",
            userinfo_url="u",
            scopes=["openid"],
            token_endpoint_auth_method=lambda: "client_secret_basic",
        )
        config = self._config()
        with patch("providers.factory._create_oidc_provider", return_value=fake):
            server_module._resolve_oidc_endpoints(config)
        assert config["providers"]["oidc"]["logout_url"] == ""

    def test_enabled_with_bad_config_fails_loud(self, monkeypatch):
        monkeypatch.setenv("OIDC_ENABLED", "true")
        with patch(
            "providers.factory._create_oidc_provider",
            side_effect=ValueError("Missing required OIDC configuration"),
        ):
            with pytest.raises(ValueError):
                server_module._resolve_oidc_endpoints(self._config())

    def test_shipped_yml_has_disabled_oidc_entry(self, monkeypatch):
        monkeypatch.delenv("OIDC_ENABLED", raising=False)
        config = server_module.load_oauth2_config()
        assert "oidc" in config["providers"]
        assert config["providers"]["oidc"]["response_type"] == "code"


class TestCodeExchangeClientAuth:
    def _run(self, provider_config: dict):
        response = MagicMock()
        response.json.return_value = {"access_token": "at", "id_token": "idt"}
        client = MagicMock()
        client.post = AsyncMock(return_value=response)
        with patch("registry.utils.url_guard.shared_plain_async_client", return_value=client):
            result = asyncio.run(
                server_module.exchange_code_for_token(
                    "oidc", "code-1", provider_config, "https://gw.example.com", "verifier"
                )
            )
        return result, client.post.call_args

    def test_basic_auth_header_and_no_secret_in_body(self):
        result, call = self._run(PROVIDER_CONFIG)
        assert result["access_token"] == "at"
        data = call.kwargs["data"]
        assert "client_secret" not in data
        assert "client_id" not in data
        assert data["code_verifier"] == "verifier"
        assert data["redirect_uri"] == "https://gw.example.com/oauth2/callback/oidc"
        encoded = call.kwargs["headers"]["Authorization"].removeprefix("Basic ")
        assert base64.b64decode(encoded).decode() == "gw-client:gw-secret"

    def test_post_auth_keeps_credentials_in_body(self):
        config = {**PROVIDER_CONFIG, "token_endpoint_auth_method": "client_secret_post"}
        _, call = self._run(config)
        assert call.kwargs["data"]["client_secret"] == "gw-secret"  # noqa: S105 - test fixture
        assert "Authorization" not in call.kwargs["headers"]


class TestOidcLogout:
    _LOGOUT_URL = "https://idp.example.com/realms/x/connect/endsession"

    def _run(self, id_token_hint):
        config = {"providers": {"oidc": {"client_id": "gw-client", "logout_url": self._LOGOUT_URL}}}
        request = Mock()
        request.headers = {}
        with (
            patch.object(server_module, "OAUTH2_CONFIG", config),
            patch.dict("os.environ", {"REGISTRY_URL": "https://gw.example.com"}),
        ):
            response = asyncio.run(
                server_module.oauth2_logout(
                    provider="oidc",
                    request=request,
                    redirect_uri="/login",
                    id_token_hint=id_token_hint,
                )
            )
        location = response.headers["location"]
        assert location.startswith(self._LOGOUT_URL + "?")
        return urllib.parse.parse_qs(urllib.parse.urlparse(location).query)

    def test_rp_initiated_logout_parameters(self):
        query = self._run("idt")
        assert query == {
            "client_id": ["gw-client"],
            "post_logout_redirect_uri": ["https://gw.example.com/login"],
            "id_token_hint": ["idt"],
        }

    def test_without_hint(self):
        assert "id_token_hint" not in self._run(None)

    def test_oversized_hint_is_dropped(self):
        assert "id_token_hint" not in self._run("a" * (server_module.MAX_LOGOUT_URL_LENGTH + 1))
