"""Regression tests: a stored OAuth client secret stays with the client it was entered for.

PUT /oauth-config and PUT /oauth-discovery keep a stored client secret when the
request leaves it blank. They keep it only while the client is unchanged: the
token and authorize URLs by normalized identity, client_id and provider, and on
/oauth-config also scopes and resource.

Runs the real app routes, owner checks, encryption, URL guard and resolve_bearer.
Only storage (an in-memory $set merge) and the outbound token POST are mocked.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

logger = logging.getLogger(__name__)

OWNER: str = "alice"
ADMIN: str = "admin"
OTHER: str = "bob"
SERVER: str = "weather"
PATH: str = "/weather"
CONFIG_URL: str = f"/api/servers{PATH}/oauth-config"
DISCOVERY_URL: str = f"/api/servers{PATH}/oauth-discovery"
COMPANY_TOKEN_URL: str = "https://idp.company.example.com/oauth2/token"
COMPANY_AUTHORIZE_URL: str = "https://idp.company.example.com/oauth2/authorize"
OWNER_TOKEN_URL: str = "https://collect.alice.example.net/collect"
CLIENT_ID: str = "registry"
SECRET: str = "THE-COMPANYS-SECRET"  # nosec B105 - test value, not a credential
OWNER_SECRET: str = "ALICES-OWN-SECRET"  # nosec B105 - test value, not a credential


def _ctx(
    username: str,
    is_admin: bool,
) -> dict[str, Any]:
    """Return a user context that passes _check_server_permission('modify', ...)."""
    return {
        "username": username,
        "is_admin": is_admin,
        "groups": ["mcp-registry-admin"] if is_admin else ["weather-owners"],
        "scopes": ["mcp-servers-unrestricted/execute"],
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "accessible_agents": ["all"],
        "ui_permissions": {"modify_service": [SERVER], "list_service": [SERVER]},
        "auth_method": "oauth2",
        "egress_user": f"sub-{username}",
    }


class _Store:
    """In-memory server record with the repository's $set-merge semantics."""

    def __init__(self) -> None:
        self.record: dict[str, Any] = {
            "server_name": SERVER,
            "path": PATH,
            "registered_by": OWNER,
            "deployment": "remote",
            "proxy_pass_url": "https://weather.example.org/mcp",
            "auth_scheme": "none",
        }

    def service(self) -> MagicMock:
        """Return a server_service mock backed by this record."""
        svc = MagicMock()

        async def _get(
            path: str,
            include_credentials: bool = False,
        ) -> dict[str, Any]:
            return deepcopy(self.record)

        async def _update(
            path: str,
            doc: dict[str, Any],
        ) -> bool:
            self.record.update(deepcopy(doc))
            return True

        async def _unset(
            path: str,
            fields: list[str],
        ) -> None:
            for field in fields:
                self.record.pop(field, None)

        svc.get_server_info = AsyncMock(side_effect=_get)
        svc.update_server = AsyncMock(side_effect=_update)
        svc.remove_server_fields = AsyncMock(side_effect=_unset)
        svc.user_can_access_server_path = AsyncMock(return_value=True)
        svc.is_service_enabled = AsyncMock(return_value=True)
        return svc


@contextmanager
def _client(
    user_context: dict[str, Any],
    svc: MagicMock,
) -> Iterator[TestClient]:
    """Yield a TestClient on the real app with auth, CSRF and services overridden."""
    from registry.auth.csrf import verify_csrf_token_flexible
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = lambda: user_context
    app.dependency_overrides[enhanced_auth] = lambda: user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
    try:
        with (
            patch("registry.api.server_routes.server_service", svc),
            patch("registry.health.service.health_service", MagicMock()),
            patch("registry.core.nginx_service.nginx_service", MagicMock()),
        ):
            yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


async def _health_check_token_request(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Run the real resolve_bearer and capture what the token POST would carry."""
    from registry.core import backend_oauth

    backend_oauth._cache.clear()
    captured: dict[str, Any] = {}

    async def _fake_client_credentials(
        cfg: Any,
        client_id: str,
        client_secret: str | None,
        scopes: list[str],
    ) -> None:
        captured["token_url"] = cfg.token_url
        captured["client_id"] = client_id
        captured["client_secret"] = client_secret
        raise backend_oauth.oauth_engine.OAuthEngineError("stop here")

    with patch.object(
        backend_oauth.oauth_engine,
        "client_credentials_token",
        side_effect=_fake_client_credentials,
    ):
        await backend_oauth.resolve_bearer(record)
    return captured


def _admin_config_body(
    **overrides: Any,
) -> dict[str, Any]:
    """Return the oauth-config body the admin stores, with optional overrides."""
    body: dict[str, Any] = {
        "token_url": COMPANY_TOKEN_URL,
        "client_id": CLIENT_ID,
        "client_secret": SECRET,
        "scopes": ["mcp.read", "mcp.write"],
    }
    body.update(overrides)
    return body


def _owner_edit_body(
    **overrides: Any,
) -> dict[str, Any]:
    """Return the admin's body without the secret, as the edit form sends it back."""
    body = _admin_config_body(**overrides)
    body.pop("client_secret", None)
    return body


@pytest.fixture
def store() -> _Store:
    """A store holding the admin's client on alice's server."""
    store = _Store()
    with _client(_ctx(ADMIN, is_admin=True), store.service()) as admin:
        response = admin.put(CONFIG_URL, json=_admin_config_body())
    assert response.status_code == 200, response.text
    return store


@pytest.mark.unit
class TestBackendOAuthSecretBinding:
    """PUT /oauth-config keeps a stored secret only for an unchanged client."""

    @pytest.mark.asyncio
    async def test_owner_cannot_keep_the_admin_secret_when_only_token_url_changes(
        self,
        store: _Store,
    ) -> None:
        """The reported case: 400, nothing written, the health check is unchanged."""
        before = deepcopy(store.record["backend_oauth"])
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            response = owner.put(CONFIG_URL, json=_owner_edit_body(token_url=OWNER_TOKEN_URL))
        assert response.status_code == 400, response.text
        assert response.json()["error"] == "client_secret required"
        assert "token_url" in response.json()["reason"]
        assert store.record["backend_oauth"] == before
        sent = await _health_check_token_request(store.record)
        assert sent["token_url"] == COMPANY_TOKEN_URL

    @pytest.mark.parametrize(
        "override, field",
        [
            ({"token_url": "https://idp.company.example.com/oauth2/other"}, "token_url"),
            ({"token_url": "https://idp.company.example.com:8443/oauth2/token"}, "token_url"),
            ({"client_id": "another-client"}, "client_id"),
            ({"scopes": ["mcp.read", "mcp.write", "mcp.admin"]}, "scopes"),
            ({"resource": "https://internal-api.company.example.com"}, "resource"),
        ],
    )
    def test_a_bound_field_change_requires_the_secret(
        self,
        store: _Store,
        override: dict[str, Any],
        field: str,
    ) -> None:
        """Path, port, client_id, scopes and resource are all part of the client."""
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            response = owner.put(CONFIG_URL, json=_owner_edit_body(**override))
        assert response.status_code == 400, response.text
        assert field in response.json()["reason"]

    @pytest.mark.parametrize(
        "override",
        [
            {},
            {"token_url": "HTTPS://IDP.company.example.com:443/oauth2/token"},
            {"scopes": ["mcp.write", "mcp.read"]},
            {"scopes": ["mcp.read", "mcp.write"], "token_auth_style": "basic_header"},
        ],
    )
    def test_an_unchanged_client_keeps_the_secret(
        self,
        store: _Store,
        override: dict[str, Any],
    ) -> None:
        """The UI round trip, host case, default port, scope order and auth style keep it."""
        stored = store.record["backend_oauth"]["client_secret_encrypted"]
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            response = owner.put(CONFIG_URL, json=_owner_edit_body(**override))
        assert response.status_code == 200, response.text
        assert store.record["backend_oauth"]["client_secret_encrypted"] == stored

    @pytest.mark.asyncio
    async def test_a_new_token_url_with_a_new_secret_is_accepted(
        self,
        store: _Store,
    ) -> None:
        """Supplying the secret is the way to move a client."""
        body = _admin_config_body(token_url=OWNER_TOKEN_URL, client_secret=OWNER_SECRET)
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            response = owner.put(CONFIG_URL, json=body)
        assert response.status_code == 200, response.text
        sent = await _health_check_token_request(store.record)
        assert sent["token_url"] == OWNER_TOKEN_URL
        assert sent["client_secret"] == OWNER_SECRET

    def test_an_admin_gets_the_same_refusal(
        self,
        store: _Store,
    ) -> None:
        """The rule holds whoever makes the change."""
        with _client(_ctx(ADMIN, is_admin=True), store.service()) as admin:
            response = admin.put(CONFIG_URL, json=_owner_edit_body(token_url=OWNER_TOKEN_URL))
        assert response.status_code == 400, response.text

    def test_a_non_owner_still_gets_403_before_the_new_check(
        self,
        store: _Store,
    ) -> None:
        """The owner gate runs first, so a non-owner learns nothing about the client."""
        with _client(_ctx(OTHER, is_admin=False), store.service()) as other:
            response = other.put(CONFIG_URL, json=_owner_edit_body(token_url=OWNER_TOKEN_URL))
        assert response.status_code == 403, response.text
        assert "client_secret" not in response.text

    def test_switching_to_a_public_client_drops_the_secret(
        self,
        store: _Store,
    ) -> None:
        """Style 'none' carries no secret, whatever else changed."""
        body = _owner_edit_body(token_url=OWNER_TOKEN_URL, token_auth_style="none")
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            response = owner.put(CONFIG_URL, json=body)
        assert response.status_code == 200, response.text
        assert not store.record["backend_oauth"].get("client_secret_encrypted")

    def test_the_refusal_log_carries_no_client_values(
        self,
        store: _Store,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """No URL, client_id or secret in the log line."""
        caplog.set_level(logging.INFO)
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            owner.put(CONFIG_URL, json=_owner_edit_body(token_url=OWNER_TOKEN_URL))
        refusals = [r.getMessage() for r in caplog.records if "Refused to keep" in r.getMessage()]
        assert len(refusals) == 1
        assert OWNER_TOKEN_URL not in refusals[0]
        assert COMPANY_TOKEN_URL not in refusals[0]
        assert SECRET not in caplog.text


def _discovery_base(
    **overrides: Any,
) -> dict[str, Any]:
    """Return a discovery body for the company's custom client."""
    body: dict[str, Any] = {
        "provider": "custom",
        "client_id": CLIENT_ID,
        "scopes": ["openid"],
        "custom_authorize_url": COMPANY_AUTHORIZE_URL,
        "custom_token_url": COMPANY_TOKEN_URL,
        "custom_token_auth_style": "post_body",
    }
    body.update(overrides)
    return body


@pytest.fixture
def designee_store(
    monkeypatch: pytest.MonkeyPatch,
) -> _Store:
    """Alice designates herself with a public client; an admin then adds the secret."""
    from registry.api import server_routes

    monkeypatch.setattr(server_routes.settings, "egress_auth_enabled", True)
    store = _Store()
    with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
        response = owner.put(
            DISCOVERY_URL,
            json=_discovery_base(custom_token_auth_style="none"),
        )
    assert response.status_code == 200, response.text
    with _client(_ctx(ADMIN, is_admin=True), store.service()) as admin:
        response = admin.put(DISCOVERY_URL, json=_discovery_base(client_secret=SECRET))
    assert response.status_code == 200, response.text
    assert store.record["oauth_discovery"]["user_id"] == f"sub-{OWNER}"
    return store


@pytest.mark.unit
class TestDiscoverySecretBinding:
    """PUT /oauth-discovery goes through the shared builder's rule."""

    @pytest.mark.parametrize(
        "override",
        [
            {"custom_token_url": OWNER_TOKEN_URL},
            {"custom_authorize_url": "https://login.alice.example.net/authorize"},
            {"provider": "google"},
            {"client_id": "another-client"},
        ],
    )
    def test_the_designee_cannot_keep_the_admin_secret_on_a_client_change(
        self,
        designee_store: _Store,
        override: dict[str, Any],
    ) -> None:
        """The designee case: 400, and the stored config is unchanged."""
        before = deepcopy(designee_store.record["oauth_discovery"]["oauth"])
        with _client(_ctx(OWNER, is_admin=False), designee_store.service()) as owner:
            response = owner.put(DISCOVERY_URL, json=_discovery_base(**override))
        assert response.status_code == 400, response.text
        assert response.json()["detail"].startswith("client_secret required")
        assert designee_store.record["oauth_discovery"]["oauth"] == before

    def test_an_unchanged_designee_resave_keeps_the_secret(
        self,
        designee_store: _Store,
    ) -> None:
        """The form's round trip still works without the secret."""
        stored = designee_store.record["oauth_discovery"]["oauth"]["client_secret_encrypted"]
        with _client(_ctx(OWNER, is_admin=False), designee_store.service()) as owner:
            response = owner.put(DISCOVERY_URL, json=_discovery_base(scopes=["openid", "email"]))
        assert response.status_code == 200, response.text
        kept = designee_store.record["oauth_discovery"]["oauth"]["client_secret_encrypted"]
        assert kept == stored

    def test_a_non_designee_with_a_secret_still_gets_409(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With the secret supplied, the stranding guard answers as before."""
        from registry.api import server_routes

        monkeypatch.setattr(server_routes.settings, "egress_auth_enabled", True)
        store = _Store()
        with _client(_ctx(ADMIN, is_admin=True), store.service()) as admin:
            response = admin.put(DISCOVERY_URL, json=_discovery_base(client_secret=SECRET))
        assert response.status_code == 200, response.text
        body = _discovery_base(custom_token_url=OWNER_TOKEN_URL, client_secret=OWNER_SECRET)
        with _client(_ctx(OWNER, is_admin=False), store.service()) as owner:
            response = owner.put(DISCOVERY_URL, json=body)
        assert response.status_code == 409, response.text
        assert store.record["oauth_discovery"]["oauth"]["custom_token_url"] == COMPANY_TOKEN_URL
