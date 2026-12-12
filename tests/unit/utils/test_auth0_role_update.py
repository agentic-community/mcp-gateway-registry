"""Unit tests for replacing an Auth0 user's roles (groups).

The role removal sends a DELETE with a JSON body. httpx's ``delete()`` takes no
body, so the call must go through ``client.request("DELETE", ...)``. These tests
drive a real pooled client over a mock transport, so a ``delete(json=...)``
call would fail here with the same TypeError it raised in production.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from registry.utils import auth0_manager, url_guard

pytestmark = pytest.mark.unit

BASE_URL = "https://tenant.example/api/v2"


def _admin_api(
    current_role_ids: list[str],
    seen: list[httpx.Request],
    status: dict[str, int] | None = None,
):
    """Mock the Auth0 role endpoints. ``status`` overrides the DELETE/POST status."""
    status = status or {}

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/api/v2/users/u1/roles":
            return httpx.Response(200, json=[{"id": role_id} for role_id in current_role_ids])
        if request.method == "GET" and path == "/api/v2/roles":
            return httpx.Response(
                200,
                json=[
                    {"name": "devs", "id": "r-devs"},
                    {"name": "ops", "id": "r-ops"},
                    {"name": "admins", "id": "r-admin"},
                ],
            )
        if path == "/api/v2/users/u1/roles" and request.method in ("DELETE", "POST"):
            return httpx.Response(status.get(request.method, 204))
        return httpx.Response(404)

    return url_guard._PooledAsyncClient(transport=httpx.MockTransport(_handler))


async def _update(
    client: httpx.AsyncClient,
    groups: list[str],
) -> dict:
    with (
        patch.object(auth0_manager, "shared_plain_async_client", return_value=client),
        patch.object(auth0_manager, "_get_base_url", return_value=BASE_URL),
        patch.object(
            auth0_manager,
            "_get_api_headers",
            new=AsyncMock(return_value={"Authorization": "Bearer mgmt"}),
        ),
    ):
        return await auth0_manager.update_auth0_user_groups("u1", groups)


def _calls(
    seen: list[httpx.Request],
    method: str,
) -> list[httpx.Request]:
    return [request for request in seen if request.method == method]


async def test_existing_roles_are_removed_with_a_json_body():
    seen: list[httpx.Request] = []
    client = _admin_api(["r-old"], seen)

    result = await _update(client, ["devs"])
    await client.aclose()

    [delete] = _calls(seen, "DELETE")
    assert json.loads(delete.content) == {"roles": ["r-old"]}
    assert delete.headers["authorization"] == "Bearer mgmt"
    [post] = _calls(seen, "POST")
    assert json.loads(post.content) == {"roles": ["r-devs"]}
    assert result == {"username": "u1", "groups": ["devs"]}


async def test_no_delete_is_sent_when_the_user_has_no_roles():
    seen: list[httpx.Request] = []
    client = _admin_api([], seen)

    await _update(client, ["ops"])
    await client.aclose()

    assert _calls(seen, "DELETE") == []
    [post] = _calls(seen, "POST")
    assert json.loads(post.content) == {"roles": ["r-ops"]}


async def test_a_kept_role_is_neither_removed_nor_re_added():
    seen: list[httpx.Request] = []
    client = _admin_api(["r-devs", "r-admin"], seen)

    await _update(client, ["devs", "ops"])
    await client.aclose()

    [delete] = _calls(seen, "DELETE")
    assert json.loads(delete.content) == {"roles": ["r-admin"]}
    [post] = _calls(seen, "POST")
    assert json.loads(post.content) == {"roles": ["r-ops"]}


async def test_nothing_is_sent_when_the_roles_already_match():
    seen: list[httpx.Request] = []
    client = _admin_api(["r-devs"], seen)

    await _update(client, ["devs"])
    await client.aclose()

    assert _calls(seen, "DELETE") == []
    assert _calls(seen, "POST") == []


@pytest.mark.parametrize("status", [403, 429, 500])
async def test_a_refused_removal_fails_and_adds_nothing(status):
    """A user must never keep an old role (say, admin) while the call reports success."""
    seen: list[httpx.Request] = []
    client = _admin_api(["r-admin"], seen, status={"DELETE": status})

    with pytest.raises(httpx.HTTPStatusError):
        await _update(client, ["devs"])
    await client.aclose()

    assert len(_calls(seen, "DELETE")) == 1
    assert _calls(seen, "POST") == []


async def test_a_refused_addition_fails():
    seen: list[httpx.Request] = []
    client = _admin_api([], seen, status={"POST": 403})

    with pytest.raises(httpx.HTTPStatusError):
        await _update(client, ["devs"])
    await client.aclose()
