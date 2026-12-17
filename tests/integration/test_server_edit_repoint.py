"""The edit form against real MongoDB: an unchanged save keeps the credential.

Runs POST /api/edit through the real app, the real ServerService and the real
DocumentDBServerRepository, then reads the raw stored document. The unit tests
mock storage; this proves the $set merge, the repoint check and the field
handling agree on a real collection. Skips when MongoDB is not reachable.
"""

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from registry.repositories.documentdb.server_repository import (
    DocumentDBServerRepository,
)

logger = logging.getLogger(__name__)

pytestmark = [pytest.mark.integration]


OWNER: str = "owner-user"
ORIGINAL_URL: str = "https://upstream.example.com/mcp"
NEW_URL: str = "https://other.example.net/mcp"


def _owner_context(server_name: str, path: str) -> dict[str, Any]:
    return {
        "username": OWNER,
        "is_admin": False,
        "groups": ["server-editors"],
        "scopes": ["server-editors"],
        "accessible_servers": [path.strip("/")],
        "accessible_services": [path.strip("/")],
        "accessible_agents": [],
        "ui_permissions": {
            "list_service": [server_name],
            "modify_service": [server_name],
        },
        "auth_method": "session",
    }


def _ui_form(server_name: str, **overrides: str) -> dict[str, str]:
    """Exactly the fields the web UI's edit modal sends."""
    form = {
        "name": server_name,
        "description": "owner changed only the description",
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


@pytest.fixture
async def stored_server():
    """Insert one server with a real encrypted credential; remove it afterwards."""
    from registry.utils.credential_encryption import encrypt_credential

    repo = DocumentDBServerRepository()
    try:
        collection = await repo._get_collection()
        await collection.database.command("ping")
    except Exception as e:
        pytest.skip(f"MongoDB not reachable: {e}")

    path = f"/edit-repoint-{uuid.uuid4().hex[:8]}"
    server_name = f"edit-repoint-{uuid.uuid4().hex[:6]}"
    doc = {
        "_id": path,
        "path": path,
        "server_name": server_name,
        "description": "initial",
        "tags": [],
        "license": "N/A",
        "deployment": "remote",
        "proxy_pass_url": ORIGINAL_URL,
        "registered_by": OWNER,
        "is_enabled": False,
        "is_active": True,
        "visibility": "group-restricted",
        "allowed_groups": ["team-a"],
        "auth_scheme": "bearer",
        "auth_header_name": "Authorization",
        "auth_credential_encrypted": encrypt_credential("owner-secret-value"),
        "id": f"asset-{uuid.uuid4().hex[:8]}",
        "registered_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }
    await collection.insert_one(doc)
    yield repo, collection, doc
    await collection.delete_one({"_id": path})


@asynccontextmanager
async def _client(
    user_context: dict[str, Any],
    repo: DocumentDBServerRepository,
):
    """The real app, with a ServerService over the real repository.

    An in-loop ASGI client, not TestClient: the Mongo client is bound to the
    test's event loop, and TestClient runs the app on a loop of its own.
    """
    from registry.auth.dependencies import enhanced_auth, nginx_proxied_auth
    from registry.main import app
    from registry.services.server_service import ServerService

    with (
        patch("registry.services.server_service.get_server_repository", return_value=repo),
        patch("registry.repositories.factory.get_search_repository", return_value=AsyncMock()),
    ):
        service = ServerService()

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
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                yield client
    finally:
        app.dependency_overrides.clear()


async def _post(
    client: AsyncClient,
    path: str,
    form: dict[str, str],
):
    return await client.post(f"/api/edit{path}", headers={"accept": "application/json"}, data=form)


async def test_ui_shaped_unchanged_save_keeps_credential(stored_server):
    repo, collection, doc = stored_server
    ctx = _owner_context(doc["server_name"], doc["path"])
    async with _client(ctx, repo) as client:
        resp = await _post(client, doc["path"], _ui_form(doc["server_name"]))
    assert resp.status_code == 200, resp.text
    assert "credentials_cleared" not in resp.json()

    stored = await collection.find_one({"_id": doc["path"]})
    assert stored["auth_credential_encrypted"] == doc["auth_credential_encrypted"]
    assert stored["proxy_pass_url"] == ORIGINAL_URL
    assert stored["visibility"] == "group-restricted"
    assert stored["allowed_groups"] == ["team-a"]
    assert stored["description"] == "owner changed only the description"


async def test_blank_url_save_keeps_credential(stored_server):
    """What a non-admin owner in with-gateway mode sends: the URL is hidden from them."""
    repo, collection, doc = stored_server
    ctx = _owner_context(doc["server_name"], doc["path"])
    async with _client(ctx, repo) as client:
        resp = await _post(client, doc["path"], _ui_form(doc["server_name"], proxy_pass_url=""))
    assert resp.status_code == 200, resp.text

    stored = await collection.find_one({"_id": doc["path"]})
    assert stored["auth_credential_encrypted"] == doc["auth_credential_encrypted"]
    assert stored["proxy_pass_url"] == ORIGINAL_URL


async def test_repoint_clears_credential_in_storage(stored_server):
    repo, collection, doc = stored_server
    ctx = _owner_context(doc["server_name"], doc["path"])
    async with _client(ctx, repo) as client:
        resp = await _post(
            client, doc["path"], _ui_form(doc["server_name"], proxy_pass_url=NEW_URL)
        )
    assert resp.status_code == 200, resp.text
    assert resp.json().get("credentials_cleared") is True

    stored = await collection.find_one({"_id": doc["path"]})
    assert stored["proxy_pass_url"] == NEW_URL
    assert stored.get("auth_credential_encrypted") is None


async def test_non_owner_repoint_is_refused_and_storage_unchanged(stored_server):
    repo, collection, doc = stored_server
    ctx = {**_owner_context(doc["server_name"], doc["path"]), "username": "delegated-editor"}
    async with _client(ctx, repo) as client:
        resp = await _post(
            client,
            doc["path"],
            _ui_form(doc["server_name"], proxy_pass_url=NEW_URL, visibility="public"),
        )
    assert resp.status_code == 403, resp.text

    stored = await collection.find_one({"_id": doc["path"]})
    assert stored["proxy_pass_url"] == ORIGINAL_URL
    assert stored["visibility"] == "group-restricted"
    assert stored["auth_credential_encrypted"] == doc["auth_credential_encrypted"]


async def test_obo_repoint_resets_egress_in_storage(stored_server):
    repo, collection, doc = stored_server
    await collection.update_one(
        {"_id": doc["path"]},
        {
            "$set": {
                "auth_scheme": "none",
                "auth_credential_encrypted": None,
                "egress_auth_mode": "obo_exchange",
                "egress_oauth": {"target_audience": "api://internal-app", "scopes": []},
            }
        },
    )
    from registry.services.server_service import ServerService

    with (
        patch("registry.services.server_service.get_server_repository", return_value=repo),
        patch("registry.repositories.factory.get_search_repository", return_value=AsyncMock()),
    ):
        service = ServerService()
        assert await service.update_server(doc["path"], {"proxy_pass_url": NEW_URL})

    stored = await collection.find_one({"_id": doc["path"]})
    assert stored["egress_auth_mode"] == "none"
    assert stored.get("egress_oauth") is None
