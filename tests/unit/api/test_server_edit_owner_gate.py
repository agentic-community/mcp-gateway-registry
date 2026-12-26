"""Owner-or-admin on the legacy edit form and the server toggle routes.

docs/scopes-mgmt.md requires a non-admin to hold the scope AND own the server to
modify or toggle it. These tests run the real app routes with storage mocked:

- a user with a delegated modify grant on a server they do not own is refused
  on the edit form;
- the edit form keeps the stored visibility and backend URL when the UI omits
  them, and refuses federated servers;
- every server toggle route refuses a non-owner;
- the can_edit / can_toggle flags the list returns agree with the routes.
"""

import logging
from contextlib import contextmanager
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

logger = logging.getLogger(__name__)


OWNER: str = "owner-user"
DELEGATE: str = "delegated-editor"
STRANGER: str = "stranger"
PATH: str = "/victim-server"
SERVER_NAME: str = "Victim Server"
ORIGINAL_URL: str = "https://upstream.example.com/mcp"
NEW_URL: str = "https://other.example.net/mcp"


def _user(
    username: str,
    is_admin: bool = False,
    granted: bool = True,
) -> dict[str, Any]:
    """A user context. ``granted`` gives named modify and toggle grants on the server."""
    names = [SERVER_NAME] if granted else []
    return {
        "username": username,
        "is_admin": is_admin,
        "groups": ["server-editors"],
        "scopes": ["server-editors"],
        "accessible_servers": [PATH.strip("/")] if granted else [],
        "accessible_services": [PATH.strip("/")] if granted else [],
        "accessible_agents": [],
        "ui_permissions": {
            "list_service": names,
            "modify_service": names,
            "toggle_service": names,
        },
        "auth_method": "session",
    }


ADMIN_CTX = _user("admin", is_admin=True)
OWNER_CTX = _user(OWNER)
DELEGATE_CTX = _user(DELEGATE)
STRANGER_CTX = _user(STRANGER, granted=False)
# Read-only admin (issue #2099): sees every server, may change none of them.
VIEW_ALL_CTX = {
    **_user("read-only-admin", granted=False),
    "ui_permissions": {"view_all": ["all"]},
}


def _record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "server_name": SERVER_NAME,
        "path": PATH,
        "registered_by": OWNER,
        "deployment": "remote",
        "proxy_pass_url": ORIGINAL_URL,
        "visibility": "group-restricted",
        "allowed_groups": ["team-a"],
        "auth_scheme": "bearer",
        "auth_header_name": "Authorization",
        "auth_credential_encrypted": "ciphertext-old",
        "tool_list": [{"name": "search"}],
    }
    record.update(overrides)
    return record


def _service(record: dict[str, Any]) -> MagicMock:
    """A server_service mock over one stored record, with the real access check."""
    from registry.services.server_service import path_in_accessible_servers

    service = MagicMock()

    async def _get(path, include_credentials=False):
        stored = deepcopy(record)
        if not include_credentials:
            stored.pop("auth_credential_encrypted", None)
        return stored

    async def _can_access(path, accessible_servers):
        return path_in_accessible_servers(path, accessible_servers)

    service.get_server_info = AsyncMock(side_effect=_get)
    service.user_can_access_server_path = AsyncMock(side_effect=_can_access)
    service.update_server = AsyncMock(return_value=True)
    service.remove_server_fields = AsyncMock(return_value=None)
    service.is_service_enabled = AsyncMock(return_value=True)
    service.toggle_service = AsyncMock(return_value=True)
    service.set_tool_blocked = AsyncMock(return_value=True)
    service.is_safe_override_key = MagicMock(return_value=True)
    return service


@contextmanager
def _client(
    user_context: dict[str, Any],
    service: MagicMock,
):
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app

    app.dependency_overrides[nginx_proxied_auth] = lambda: user_context
    app.dependency_overrides[enhanced_auth] = lambda: user_context
    try:
        with (
            patch("registry.api.server_routes.server_service", service),
            patch("registry.health.service.health_service", AsyncMock()),
            patch("registry.core.nginx_service.nginx_service", MagicMock()),
            patch("registry.core.nginx_service.nginx_reload_scheduler", AsyncMock()),
            patch("registry.repositories.factory.get_search_repository", return_value=AsyncMock()),
        ):
            yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _edit_form(**overrides: str) -> dict[str, str]:
    """The fields the web UI's edit modal sends (no visibility, no groups)."""
    form = {
        "name": SERVER_NAME,
        "description": "routine edit",
        "tags": "",
        "license": "N/A",
        "num_tools": "0",
        "deployment": "remote",
        "status": "active",
        "proxy_pass_url": ORIGINAL_URL,
        "auth_scheme": "bearer",
    }
    form.update(overrides)
    return form


def _fake_encrypt(
    server_dict: dict[str, Any],
) -> None:
    """Stand-in for encrypt_credential_in_server_dict: swap plaintext for ciphertext."""
    server_dict.pop("auth_credential", None)
    server_dict["auth_credential_encrypted"] = "ciphertext-new"


def _post_edit(
    user_context: dict[str, Any],
    service: MagicMock,
    form: dict[str, str],
):
    with _client(user_context, service) as client:
        return client.post(f"/api/edit{PATH}", headers={"accept": "application/json"}, data=form)


@pytest.mark.unit
class TestEditFormOwnerGate:
    def test_delegate_with_named_grant_is_refused(self):
        """Repoint + widen visibility, scheme unchanged, blank credential: refused."""
        service = _service(_record())
        resp = _post_edit(
            DELEGATE_CTX,
            service,
            _edit_form(proxy_pass_url=NEW_URL, visibility="public", auth_credential=""),
        )
        assert resp.status_code == 403, resp.text
        assert "owner or an admin" in resp.json()["detail"]
        service.update_server.assert_not_awaited()

    def test_delegate_refused_even_without_any_risky_change(self):
        service = _service(_record())
        resp = _post_edit(DELEGATE_CTX, service, _edit_form(description="typo fix"))
        assert resp.status_code == 403
        service.update_server.assert_not_awaited()

    def test_delegate_refused_on_the_edit_form_get(self):
        with _client(DELEGATE_CTX, _service(_record())) as client:
            resp = client.get(f"/api/edit{PATH}")
        assert resp.status_code == 403

    def test_missing_registered_by_is_refused_for_non_admin(self):
        """Ownership that cannot be established denies."""
        service = _service(_record(registered_by=None))
        resp = _post_edit(OWNER_CTX, service, _edit_form())
        assert resp.status_code == 403

    @pytest.mark.parametrize("ctx", [OWNER_CTX, ADMIN_CTX], ids=["owner", "admin"])
    def test_owner_and_admin_can_edit(self, ctx):
        service = _service(_record())
        resp = _post_edit(ctx, service, _edit_form())
        assert resp.status_code == 200, resp.text
        service.update_server.assert_awaited_once()

    def test_federated_server_is_refused_even_for_admin(self):
        service = _service(
            _record(sync_metadata={"is_federated": True, "source_peer_id": "peer-1"})
        )
        resp = _post_edit(ADMIN_CTX, service, _edit_form())
        assert resp.status_code == 403
        assert "synced from peer-1" in resp.json()["detail"]
        service.update_server.assert_not_awaited()


@pytest.mark.unit
class TestEditFormKeepsWhatTheUiOmits:
    def test_omitted_visibility_keeps_stored_value_and_groups(self):
        service = _service(_record())
        resp = _post_edit(OWNER_CTX, service, _edit_form())
        assert resp.status_code == 200, resp.text
        written = service.update_server.await_args.args[1]
        assert written["visibility"] == "group-restricted"
        assert written["allowed_groups"] == ["team-a"]

    def test_sent_visibility_still_applies(self):
        service = _service(_record())
        resp = _post_edit(OWNER_CTX, service, _edit_form(visibility="public"))
        assert resp.status_code == 200, resp.text
        written = service.update_server.await_args.args[1]
        assert written["visibility"] == "public"
        assert written["allowed_groups"] == []

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_proxy_pass_url_keeps_stored_url(self, blank):
        """A non-admin owner in with-gateway mode never sees the URL and posts it blank."""
        service = _service(_record())
        resp = _post_edit(OWNER_CTX, service, _edit_form(proxy_pass_url=blank))
        assert resp.status_code == 200, resp.text
        written = service.update_server.await_args.args[1]
        assert written["proxy_pass_url"] == ORIGINAL_URL
        assert "credentials_cleared" not in resp.json()

    def test_omitted_proxy_pass_url_keeps_stored_url(self):
        service = _service(_record())
        form = _edit_form()
        del form["proxy_pass_url"]
        resp = _post_edit(OWNER_CTX, service, form)
        assert resp.status_code == 200, resp.text
        assert service.update_server.await_args.args[1]["proxy_pass_url"] == ORIGINAL_URL


@pytest.mark.unit
class TestEditResponseReportsTheClear:
    def test_repoint_reports_credentials_cleared(self):
        service = _service(_record())
        resp = _post_edit(OWNER_CTX, service, _edit_form(proxy_pass_url=NEW_URL))
        assert resp.status_code == 200, resp.text
        assert resp.json().get("credentials_cleared") is True

    @pytest.mark.parametrize("url", [ORIGINAL_URL, NEW_URL])
    def test_legacy_edit_queues_a_scan_only_on_repoint(self, url):
        service = _service(_record())
        with patch(
            "registry.api.server_routes._perform_security_scan_on_registration", AsyncMock()
        ) as scan:
            response = _post_edit(OWNER_CTX, service, _edit_form(proxy_pass_url=url))
        assert response.status_code == 200
        changed = url != ORIGINAL_URL
        assert service.update_server.await_args.kwargs["scan_on_registration"] is True
        assert scan.call_count == int(changed)

    def test_unchanged_url_reports_nothing(self):
        service = _service(_record())
        resp = _post_edit(OWNER_CTX, service, _edit_form())
        assert "credentials_cleared" not in resp.json()

    def test_repoint_with_new_credential_reports_nothing(self):
        service = _service(_record())
        with patch(
            "registry.api.server_routes.encrypt_credential_in_server_dict",
            side_effect=_fake_encrypt,
        ):
            resp = _post_edit(
                OWNER_CTX,
                service,
                _edit_form(proxy_pass_url=NEW_URL, auth_credential="new-secret"),
            )
        assert resp.status_code == 200, resp.text
        assert "credentials_cleared" not in resp.json()


TOGGLE_REQUESTS = [
    ("post", f"/api/toggle{PATH}", {"data": {"enabled": "on"}}),
    ("post", "/api/servers/toggle", {"data": {"path": PATH, "new_state": "true"}}),
    ("post", f"/api/toggle-tool{PATH}", {"json": {"tool_name": "search", "enabled": False}}),
    (
        "post",
        f"/api/servers/toggle-tool{PATH}",
        {"json": {"tool_name": "search", "enabled": False}},
    ),
]


def _call(
    user_context: dict[str, Any],
    service: MagicMock,
    request: tuple[str, str, dict[str, Any]],
):
    method, url, kwargs = request
    with _client(user_context, service) as client:
        return getattr(client, method)(url, **kwargs)


@pytest.mark.unit
class TestToggleRoutesOwnerGate:
    @pytest.mark.parametrize("request_", TOGGLE_REQUESTS, ids=[r[1] for r in TOGGLE_REQUESTS])
    def test_delegate_is_refused(self, request_):
        service = _service(_record())
        resp = _call(DELEGATE_CTX, service, request_)
        assert resp.status_code == 403, resp.text
        service.toggle_service.assert_not_awaited()

    @pytest.mark.parametrize("request_", TOGGLE_REQUESTS, ids=[r[1] for r in TOGGLE_REQUESTS])
    def test_owner_passes_the_authorization_checks(self, request_):
        resp = _call(OWNER_CTX, _service(_record()), request_)
        assert resp.status_code != 403, resp.text


FLAG_USERS = {
    "admin": ADMIN_CTX,
    "owner": OWNER_CTX,
    "delegate": DELEGATE_CTX,
    "stranger": STRANGER_CTX,
    "view_all": VIEW_ALL_CTX,
}
FLAG_RECORDS = {
    "normal": {},
    "federated": {"sync_metadata": {"is_federated": True, "source_peer_id": "peer-1"}},
    "openapi": {"metadata": {"openapi_server": {"slug": "petstore"}}},
    "local": {"deployment": "local", "proxy_pass_url": None},
}


def _refused(status_code: int) -> bool:
    """Authorization refusal. Validation errors (400, 422) mean the checks passed."""
    return status_code in (403, 409)


@pytest.mark.unit
@pytest.mark.parametrize("user_key", list(FLAG_USERS))
@pytest.mark.parametrize("record_key", list(FLAG_RECORDS))
def test_action_flags_match_routes(user_key, record_key):
    """can_edit and can_toggle must equal what the edit and toggle routes decide."""
    from registry.api.server_routes import _server_action_flags
    from registry.services.openapi_ownership import OPENAPI_METADATA_KEY

    overrides = deepcopy(FLAG_RECORDS[record_key])
    if "metadata" in overrides:
        overrides["metadata"] = {OPENAPI_METADATA_KEY: overrides["metadata"]["openapi_server"]}
    record = _record(**overrides)
    ctx = FLAG_USERS[user_key]

    flags = _server_action_flags(PATH, record, ctx)

    form = _edit_form()
    if record_key == "local":
        # A local edit sends no deployment change and no backend URL.
        del form["deployment"]
        del form["proxy_pass_url"]
    edit = _post_edit(ctx, _service(record), form)
    toggle = _call(ctx, _service(record), TOGGLE_REQUESTS[0])
    assert flags["can_edit"] is not _refused(edit.status_code), (edit.status_code, edit.text)
    assert flags["can_toggle"] is not _refused(toggle.status_code), (
        toggle.status_code,
        toggle.text,
    )


@pytest.mark.unit
async def test_security_scan_uses_stored_record_not_callers_snapshot():
    """The scan reads the stored record, not the caller's pre-write dict.

    After a repoint, update_server clears the credential in storage, but a caller
    that wrote with updated_fields keeps its own dict, which still holds the old
    ciphertext. The scan must read the stored record, so it never sends the old
    credential to the new URL.
    """
    from registry.api import server_routes
    from registry.utils.credential_encryption import encrypt_credential

    # An IP literal: the scan's destination check resolves hostnames, and a test
    # host that does not resolve would withhold the credential with or without
    # the fix. The scanner itself is mocked, so nothing is sent anywhere.
    new_url = "https://1.1.1.1/mcp"
    stale_snapshot = _record(
        proxy_pass_url=new_url,
        auth_credential_encrypted=encrypt_credential("old-secret-must-not-leave"),
    )
    stored_after_clear = _record(proxy_pass_url=new_url, auth_credential_encrypted=None)
    service = _service(stored_after_clear)

    scan_config = MagicMock(
        enabled=True,
        scan_on_registration=True,
        analyzers=["yara"],
        llm_api_key=None,
        scan_timeout_seconds=5,
        add_security_pending_tag=False,
        block_unsafe_servers=False,
    )
    scanner = MagicMock()
    scanner.get_scan_config = MagicMock(return_value=scan_config)
    scanner.scan_server = AsyncMock(return_value=MagicMock(is_safe=True))
    scanner.save_scan_result = AsyncMock()

    with (
        patch.object(server_routes, "server_service", service),
        patch.object(server_routes, "security_scanner_service", scanner),
        patch.object(server_routes, "fire_scan_complete_event", MagicMock()),
    ):
        await server_routes._perform_security_scan_on_registration(
            PATH,
            new_url,
            stale_snapshot,
            [],
        )

    kwargs = scanner.scan_server.await_args.kwargs
    assert kwargs["server_url"] == new_url
    assert "old-secret-must-not-leave" not in str(kwargs.get("headers"))
    assert not kwargs.get("headers")
