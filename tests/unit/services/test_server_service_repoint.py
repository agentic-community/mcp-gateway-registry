"""update_server must not let stored credentials follow a change of outbound URL.

Runs the real ServerService.update_server against a small in-memory repository,
so the check, the clear and the field-scoped write are exercised together.
"""

import logging
from copy import deepcopy
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

logger = logging.getLogger(__name__)


PATH: str = "/repoint-srv"
OLD_URL: str = "https://upstream.example.com/mcp"
NEW_URL: str = "https://other.example.net/mcp"


class _InMemoryServerRepo:
    """Just enough of the server repository for update_server."""

    def __init__(
        self,
        doc: dict[str, Any],
    ) -> None:
        self.doc = deepcopy(doc)
        self.writes: list[tuple[dict[str, Any], list[str] | None]] = []

    async def get(self, path: str) -> dict[str, Any] | None:
        return deepcopy(self.doc)

    async def update(
        self,
        path: str,
        server_info: dict[str, Any],
        updated_fields: list[str] | None = None,
        expected_updated_at: Any = None,
    ) -> bool:
        self.writes.append((deepcopy(server_info), updated_fields))
        if updated_fields is None:
            self.doc.update(server_info)
        else:
            for field in updated_fields:
                if field in server_info:
                    self.doc[field] = server_info[field]
        return True

    async def get_state(self, path: str) -> bool:
        return True


def _stored(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "path": PATH,
        "server_name": "repoint-srv",
        "description": "d",
        "deployment": "remote",
        "proxy_pass_url": OLD_URL,
        "registered_by": "owner",
        "auth_scheme": "bearer",
        "auth_header_name": "Authorization",
        "auth_credential_encrypted": "ciphertext-old",
        "backend_oauth": {"token_url": "https://idp.example.com/token", "client_id": "cc"},
        "custom_headers_encrypted": [{"name": "X-Key", "value_encrypted": "enc"}],
        "custom_header_names": ["X-Key"],
        "egress_auth_mode": "none",
    }
    record.update(overrides)
    return record


@pytest.fixture
def make_service():
    """Build a ServerService over an in-memory repo holding ``doc``."""

    def _make(doc: dict[str, Any]):
        from registry.services.server_service import ServerService

        repo = _InMemoryServerRepo(doc)
        with (
            patch("registry.services.server_service.get_server_repository", return_value=repo),
            patch("registry.repositories.factory.get_search_repository", return_value=MagicMock()),
        ):
            service = ServerService()
        return service, repo

    return _make


@pytest.mark.unit
class TestUpdateServerRepoint:
    async def test_repoint_clears_credential_oauth_and_headers(self, make_service):
        service, repo = make_service(_stored())
        with patch("registry.core.backend_oauth.invalidate") as invalidate:
            assert await service.update_server(PATH, {"proxy_pass_url": NEW_URL})
        assert repo.doc["proxy_pass_url"] == NEW_URL
        assert repo.doc["auth_credential_encrypted"] is None
        assert repo.doc["backend_oauth"] is None
        assert repo.doc["custom_headers_encrypted"] is None
        invalidate.assert_called_once_with(PATH)

    async def test_unchanged_url_keeps_everything(self, make_service):
        service, repo = make_service(_stored())
        with patch("registry.core.backend_oauth.invalidate") as invalidate:
            assert await service.update_server(
                PATH, {"proxy_pass_url": OLD_URL, "description": "new text"}
            )
        assert repo.doc["auth_credential_encrypted"] == "ciphertext-old"
        assert repo.doc["custom_headers_encrypted"]
        invalidate.assert_not_called()

    async def test_mcp_endpoint_only_change_clears(self, make_service):
        """An explicit mcp_endpoint is the outbound URL, so changing it is a repoint."""
        service, repo = make_service(_stored())
        with patch("registry.core.backend_oauth.invalidate"):
            assert await service.update_server(PATH, {"mcp_endpoint": NEW_URL})
        assert repo.doc["auth_credential_encrypted"] is None
        assert repo.doc["custom_headers_encrypted"] is None

    async def test_new_credential_in_same_update_survives(self, make_service):
        service, repo = make_service(_stored())
        with patch("registry.core.backend_oauth.invalidate"):
            assert await service.update_server(
                PATH,
                {"proxy_pass_url": NEW_URL, "auth_credential_encrypted": "ciphertext-new"},
            )
        assert repo.doc["auth_credential_encrypted"] == "ciphertext-new"

    async def test_field_scoped_write_persists_the_clear(self, make_service):
        """A caller passing updated_fields must still write the cleared fields."""
        service, repo = make_service(_stored())
        with patch("registry.core.backend_oauth.invalidate"):
            assert await service.update_server(
                PATH,
                {"proxy_pass_url": NEW_URL},
                updated_fields=["proxy_pass_url"],
            )
        _, written_fields = repo.writes[-1]
        assert "auth_credential_encrypted" in written_fields
        assert "custom_headers_encrypted" in written_fields
        assert repo.doc["auth_credential_encrypted"] is None

    async def test_tool_list_write_never_clears(self, make_service):
        """Health and discovery writes carry no URL field and must not trigger."""
        service, repo = make_service(_stored())
        with patch("registry.core.backend_oauth.invalidate") as invalidate:
            assert await service.update_server(
                PATH,
                {"tool_list": [], "num_tools": 0},
                updated_fields=["tool_list", "num_tools"],
            )
        assert repo.doc["auth_credential_encrypted"] == "ciphertext-old"
        invalidate.assert_not_called()

    async def test_repoint_resets_obo_egress_and_evicts_token(self, make_service):
        stored = _stored(
            auth_scheme="none",
            auth_credential_encrypted=None,
            backend_oauth=None,
            egress_auth_mode="obo_exchange",
            egress_oauth={"target_audience": "api://internal-app", "scopes": []},
        )
        service, repo = make_service(stored)
        with patch("registry.core.backend_oauth.invalidate") as invalidate:
            assert await service.update_server(PATH, {"proxy_pass_url": NEW_URL})
        assert repo.doc["egress_auth_mode"] == "none"
        assert repo.doc["egress_oauth"] is None
        invalidate.assert_called_once_with(PATH)


@pytest.mark.unit
async def test_health_headers_after_repoint_have_no_credential(make_service):
    """End to end: after a repoint nothing is decrypted for the new URL."""
    from registry.health.service import HealthMonitoringService
    from registry.utils.credential_encryption import encrypt_credential

    secret = "owner-pat-must-not-leave"
    service, repo = make_service(_stored(auth_credential_encrypted=encrypt_credential(secret)))
    with patch("registry.core.backend_oauth.invalidate"):
        assert await service.update_server(PATH, {"proxy_pass_url": NEW_URL})

    headers = HealthMonitoringService()._build_headers_for_server(
        dict(repo.doc), destination_url=NEW_URL
    )
    assert "Authorization" not in headers
    assert secret not in str(headers)


@pytest.mark.unit
async def test_discovery_headers_after_repoint_have_no_credential(make_service):
    """Tool discovery builds its own headers; it must find nothing to send either."""
    from registry.core.mcp_client import _build_headers_for_server
    from registry.utils.credential_encryption import encrypt_credential

    secret = "owner-pat-must-not-leave"
    service, repo = make_service(_stored(auth_credential_encrypted=encrypt_credential(secret)))
    with patch("registry.core.backend_oauth.invalidate"):
        assert await service.update_server(PATH, {"proxy_pass_url": NEW_URL})

    headers = _build_headers_for_server(dict(repo.doc), destination_url=NEW_URL)
    assert "Authorization" not in headers
    assert secret not in str(headers)
