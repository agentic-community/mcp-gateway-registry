"""Two accounts with the same username must not share server ownership.

The first part is the overwrite case: an enabled server registered by dana,
and a second account that also signs in as dana. The second part runs the
owner-only server routes through the same matrix: the owner's account,
another account with the same name, a record with no owner id in each
OWNERSHIP_ID_MATCH_MODE, and an admin.
"""

import logging
from contextlib import contextmanager
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from registry.auth import ownership
from tests.unit.api.test_server_routes import (  # noqa: F401
    mock_auth_regular,
    mock_health_service,
    mock_nginx_reload_scheduler,
    mock_nginx_service,
    mock_search_repo,
    mock_security_scanner_service,
    mock_server_service,
    regular_user_context,
    test_client_regular,
)

APPROVED_URL: str = "https://approved.example.com/mcp"
NEW_URL: str = "https://new-dana.example.net/mcp"
DANA_ACCOUNT_ID: str = "kc-sub-dana-original"
OTHER_DANA_ACCOUNT_ID: str = "kc-sub-dana-different-person"
MODE_SETTING: str = "registry.auth.ownership.settings.ownership_id_match_mode"
FORM: dict[str, str] = {
    "name": "Dana Service",
    "description": "desc",
    "path": "/dana-service",
    "proxy_pass_url": NEW_URL,
    "overwrite": "true",
}


@pytest.fixture(autouse=True)
def _fresh_warn_log():
    """Each test starts with an empty warn-log suppression map."""
    ownership._last_warned.clear()
    yield
    ownership._last_warned.clear()


def _existing_server(
    owner_id: str | None,
) -> dict:
    """A stored, enabled server registered by dana."""
    return {
        "path": "/dana-service",
        "server_name": "Dana Service",
        "registered_by": "dana",
        "owner_id": owner_id,
        "proxy_pass_url": APPROVED_URL,
        "is_enabled": True,
    }


def _act_as(
    ctx: dict,
    username: str,
    account_id: str,
) -> None:
    """Make the regular test user a non-admin registrant with this identity."""
    ctx["username"] = username
    ctx["auth_method"] = "keycloak"
    ctx["egress_user"] = account_id
    ctx["ui_permissions"]["register_service"] = ["*"]


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
def test_other_account_cannot_overwrite_id_record(
    mode,
    test_client_regular,
    mock_server_service,
    regular_user_context,
):
    mock_server_service.get_server_info.return_value = _existing_server(DANA_ACCOUNT_ID)
    _act_as(regular_user_context, "dana", OTHER_DANA_ACCOUNT_ID)

    with patch(MODE_SETTING, mode):
        response = test_client_regular.post("/api/servers/register", data=FORM)

    assert response.status_code == 403
    assert not mock_server_service.update_server.called
    assert "owned by dana" not in response.text


@pytest.mark.unit
def test_owner_account_can_overwrite_after_rename(
    test_client_regular,
    mock_server_service,
    regular_user_context,
):
    mock_server_service.get_server_info.return_value = _existing_server(DANA_ACCOUNT_ID)
    _act_as(regular_user_context, "dana.smith", DANA_ACCOUNT_ID)

    with patch(MODE_SETTING, "strict"):
        response = test_client_regular.post("/api/servers/register", data=FORM)

    assert response.status_code != 403
    assert mock_server_service.update_server.called


@pytest.mark.unit
def test_legacy_record_is_admin_only_in_strict(
    test_client_regular,
    mock_server_service,
    regular_user_context,
):
    mock_server_service.get_server_info.return_value = _existing_server(None)
    _act_as(regular_user_context, "dana", DANA_ACCOUNT_ID)

    with patch(MODE_SETTING, "strict"):
        response = test_client_regular.post("/api/servers/register", data=FORM)

    assert response.status_code == 403


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["legacy", "warn"])
def test_legacy_name_match_writes_no_owner_id(
    mode,
    test_client_regular,
    mock_server_service,
    regular_user_context,
):
    mock_server_service.get_server_info.return_value = _existing_server(None)
    _act_as(regular_user_context, "dana", OTHER_DANA_ACCOUNT_ID)

    with patch(MODE_SETTING, mode):
        response = test_client_regular.post("/api/servers/register", data=FORM)

    assert response.status_code != 403
    written = mock_server_service.update_server.call_args.args[1]
    assert "owner_id" not in written
    assert written.get("registered_by") in (None, "dana")


@pytest.mark.unit
def test_warn_mode_logs_the_name_match(
    test_client_regular,
    mock_server_service,
    regular_user_context,
    caplog: pytest.LogCaptureFixture,
):
    mock_server_service.get_server_info.return_value = _existing_server(None)
    _act_as(regular_user_context, "dana", OTHER_DANA_ACCOUNT_ID)

    with (
        patch(MODE_SETTING, "warn"),
        caplog.at_level(logging.WARNING, logger="registry.auth.ownership"),
    ):
        test_client_regular.post("/api/servers/register", data=FORM)

    lines = [r.getMessage() for r in caplog.records if r.name == "registry.auth.ownership"]
    assert any("path=/dana-service" in line and "username=dana" in line for line in lines)


@pytest.mark.unit
def test_other_name_is_refused(
    test_client_regular,
    mock_server_service,
    regular_user_context,
):
    mock_server_service.get_server_info.return_value = _existing_server(None)
    _act_as(regular_user_context, "bob", "kc-sub-bob")

    with patch(MODE_SETTING, "legacy"):
        response = test_client_regular.post("/api/servers/register", data=FORM)

    assert response.status_code == 403
    assert not mock_server_service.update_server.called


# ---------------------------------------------------------------------------
# Owner-only routes, through the real app
# ---------------------------------------------------------------------------

SERVER_PATH: str = "/dana-service"


def _ctx(
    username: str,
    account_id: str | None,
    is_admin: bool = False,
) -> dict[str, Any]:
    """A caller who holds every server grant, so only ownership decides."""
    return {
        "username": username,
        "is_admin": is_admin,
        "groups": ["test-group"],
        "scopes": [],
        "accessible_servers": ["all"],
        "accessible_services": ["all"],
        "accessible_agents": ["all"],
        "ui_permissions": {
            "modify_service": ["all"],
            "delete_service": ["all"],
            "list_service": ["all"],
        },
        "auth_method": "keycloak" if account_id else "network-trusted",
        "egress_user": account_id or "",
    }


def _record(
    owner_id: str | None,
) -> dict[str, Any]:
    """A remote, multi-version server registered by dana."""
    return {
        "server_name": "dana-service",
        "path": SERVER_PATH,
        "registered_by": "dana",
        "owner_id": owner_id,
        "deployment": "remote",
        "proxy_pass_url": APPROVED_URL,
        "version": "v1",
        "version_group": "dana-service",
        "other_version_ids": ["/dana-service:v2"],
        "backend_oauth": {"token_url": "https://idp.example.com/token", "client_id": "c"},
        "oauth_discovery": {"enabled": True, "oauth": {"provider": "custom"}},
    }


def _service(
    record: dict[str, Any],
) -> MagicMock:
    """A server_service mock that returns the record and accepts every write."""
    service = MagicMock()
    service.get_server_info = AsyncMock(side_effect=lambda *a, **k: deepcopy(record))
    service.update_server = AsyncMock(return_value=True)
    service.remove_server = AsyncMock(return_value=True)
    service.remove_server_fields = AsyncMock(return_value=None)
    service.remove_server_version = AsyncMock(return_value=True)
    service.set_default_version = AsyncMock(return_value=True)
    service.is_service_enabled = AsyncMock(return_value=True)
    service.user_can_access_server_path = AsyncMock(return_value=True)
    return service


@contextmanager
def _client(
    user_context: dict[str, Any],
    service: MagicMock,
):
    """A TestClient on the real app with auth, CSRF and services overridden."""
    from registry.auth.csrf import verify_csrf_token_flexible
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = lambda: user_context
    app.dependency_overrides[enhanced_auth] = lambda: user_context
    app.dependency_overrides[verify_csrf_token_flexible] = lambda: None
    try:
        with (
            patch("registry.api.server_routes.server_service", service),
            patch("registry.health.service.health_service", MagicMock()),
            patch("registry.core.nginx_service.nginx_service", MagicMock()),
        ):
            # A failure after the ownership gate shows as a 500, not an exception:
            # these tests are about the gate only.
            yield TestClient(app, raise_server_exceptions=False)
    finally:
        app.dependency_overrides.clear()


ROUTES: list[tuple[str, str, dict[str, Any]]] = [
    ("GET", "/api/servers/dana-service/oauth-config", {}),
    ("GET", "/api/servers/dana-service/oauth-discovery", {}),
    ("DELETE", "/api/servers/dana-service/oauth-discovery", {}),
    ("POST", "/api/servers/remove", {"data": {"path": SERVER_PATH}}),
    ("DELETE", "/api/servers/dana-service/versions/v2", {}),
    ("PUT", "/api/servers/dana-service/versions/default", {"json": {"version": "v2"}}),
    (
        "PATCH",
        "/api/servers/dana-service/auth-credential",
        {"json": {"auth_scheme": "bearer", "auth_credential": "new-value"}},
    ),
    ("PATCH", "/api/servers/dana-service", {"json": {"description": "patched"}}),
]
ROUTE_IDS: list[str] = [f"{method} {url}" for method, url, _ in ROUTES]


def _call(
    caller: dict[str, Any],
    record: dict[str, Any],
    route: tuple[str, str, dict[str, Any]],
    mode: str,
) -> int:
    """Send one request through the real app and return its status code."""
    method, url, kwargs = route
    with _client(caller, _service(record)) as client, patch(MODE_SETTING, mode):
        return client.request(method, url, **kwargs).status_code


@pytest.mark.unit
@pytest.mark.parametrize("route", ROUTES, ids=ROUTE_IDS)
class TestOwnerRouteMatrix:
    """Each owner-only server route follows the account id rule."""

    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    def test_owner_account_allowed(self, route, mode):
        caller = _ctx("dana", DANA_ACCOUNT_ID)
        assert _call(caller, _record(DANA_ACCOUNT_ID), route, mode) != 403

    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    def test_same_name_other_account_refused(self, route, mode):
        caller = _ctx("dana", OTHER_DANA_ACCOUNT_ID)
        assert _call(caller, _record(DANA_ACCOUNT_ID), route, mode) == 403

    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    def test_id_less_caller_refused_on_id_record(self, route, mode):
        caller = _ctx("dana", None)
        assert _call(caller, _record(DANA_ACCOUNT_ID), route, mode) == 403

    @pytest.mark.parametrize("mode", ["legacy", "warn"])
    def test_legacy_record_name_match_allowed(self, route, mode):
        caller = _ctx("dana", OTHER_DANA_ACCOUNT_ID)
        assert _call(caller, _record(None), route, mode) != 403

    def test_legacy_record_refused_in_strict(self, route):
        caller = _ctx("dana", DANA_ACCOUNT_ID)
        assert _call(caller, _record(None), route, "strict") == 403

    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    def test_admin_allowed(self, route, mode):
        caller = _ctx("root", "kc-sub-root", is_admin=True)
        assert _call(caller, _record(DANA_ACCOUNT_ID), route, mode) != 403
        assert _call(caller, _record(None), route, mode) != 403


@pytest.mark.unit
class TestOAuthConfigRedaction:
    """GET /server_details keeps backend OAuth config only for the owner or an admin."""

    @pytest.mark.parametrize("mode", ["legacy", "warn", "strict"])
    def test_redaction_follows_account_id(self, mode):
        from registry.services.visibility import redact_oauth_config_for_non_owner

        with patch(MODE_SETTING, mode):
            owner = redact_oauth_config_for_non_owner(
                _record(DANA_ACCOUNT_ID), _ctx("dana.smith", DANA_ACCOUNT_ID)
            )
            other = redact_oauth_config_for_non_owner(
                _record(DANA_ACCOUNT_ID), _ctx("dana", OTHER_DANA_ACCOUNT_ID)
            )
        assert "backend_oauth" in owner
        assert "backend_oauth" not in other
        assert "oauth_discovery" not in other

    def test_legacy_record_redacted_in_strict(self):
        from registry.services.visibility import redact_oauth_config_for_non_owner

        with patch(MODE_SETTING, "strict"):
            result = redact_oauth_config_for_non_owner(_record(None), _ctx("dana", DANA_ACCOUNT_ID))
        assert "backend_oauth" not in result
