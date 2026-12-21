"""Unit tests for two safety properties of the Okta admin API calls.

1. A group update stops at the first refused change, so a user never keeps an
   old group while the call reports success (the caller audits that result).
2. Link-header pagination follows only links on the configured Okta API, because
   every page request carries the SSWS admin token.

The tests drive a real pooled client over a mock transport.
"""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

from registry.utils import okta_manager, url_guard

pytestmark = pytest.mark.unit

ORG = "dev-123.okta.com"
API = f"https://{ORG}/api/v1"


def _client(handler) -> httpx.AsyncClient:
    return url_guard._PooledAsyncClient(transport=httpx.MockTransport(handler))


def _patched(client: httpx.AsyncClient):
    return (
        patch.object(okta_manager, "OKTA_DOMAIN", ORG),
        patch.object(okta_manager, "OKTA_API_TOKEN", "ssws-token"),
        patch.object(okta_manager, "shared_plain_async_client", return_value=client),
    )


def _groups_api(
    seen: list[httpx.Request],
    status: dict[str, int],
):
    """Mock a user in group 'admins' and a directory with 'admins' and 'devs'."""

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if request.method == "GET" and path == "/api/v1/users/u1/groups":
            return httpx.Response(
                200, json=[{"id": "g-admin", "type": "OKTA_GROUP", "profile": {"name": "admins"}}]
            )
        if request.method == "GET" and path == "/api/v1/groups":
            return httpx.Response(
                200,
                json=[
                    {"id": "g-admin", "type": "OKTA_GROUP", "profile": {"name": "admins"}},
                    {"id": "g-devs", "type": "OKTA_GROUP", "profile": {"name": "devs"}},
                ],
            )
        if request.method in ("DELETE", "PUT"):
            return httpx.Response(status.get(request.method, 204))
        return httpx.Response(404)

    return _handler


async def _update_groups(
    client: httpx.AsyncClient,
    groups: list[str],
) -> dict:
    domain, token, accessor = _patched(client)
    with domain, token, accessor:
        return await okta_manager.update_okta_user_groups("u1", groups)


async def test_group_update_moves_the_user():
    seen: list[httpx.Request] = []
    client = _client(_groups_api(seen, {}))

    result = await _update_groups(client, ["devs"])
    await client.aclose()

    assert [r.url.path for r in seen if r.method == "DELETE"] == ["/api/v1/groups/g-admin/users/u1"]
    assert [r.url.path for r in seen if r.method == "PUT"] == ["/api/v1/groups/g-devs/users/u1"]
    assert result == {"username": "u1", "groups": ["devs"]}


@pytest.mark.parametrize("status", [403, 429, 500])
async def test_a_refused_removal_fails_and_adds_nothing(status):
    seen: list[httpx.Request] = []
    client = _client(_groups_api(seen, {"DELETE": status}))

    with pytest.raises(httpx.HTTPStatusError):
        await _update_groups(client, ["devs"])
    await client.aclose()

    assert [r for r in seen if r.method == "PUT"] == []


async def test_a_refused_addition_fails():
    seen: list[httpx.Request] = []
    client = _client(_groups_api(seen, {"PUT": 403}))

    with pytest.raises(httpx.HTTPStatusError):
        await _update_groups(client, ["devs"])
    await client.aclose()


def _paged_users_api(
    seen: list[httpx.Request],
    next_link: str,
):
    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == ORG and request.url.path == "/api/v1/users" and not seen[:-1]:
            return httpx.Response(
                200,
                json=[{"id": "u1", "profile": {"login": "a@example.com"}}],
                headers={"link": f'<{next_link}>; rel="next"'},
            )
        return httpx.Response(200, json=[{"id": "u2", "profile": {"login": "b@example.com"}}])

    return _handler


async def _list_users(client: httpx.AsyncClient) -> list[dict]:
    domain, token, accessor = _patched(client)
    with domain, token, accessor:
        return await okta_manager.list_okta_users(include_groups=False)


async def test_a_same_origin_next_page_is_followed():
    seen: list[httpx.Request] = []
    client = _client(_paged_users_api(seen, f"{API}/users?after=u1&limit=200"))

    users = await _list_users(client)
    await client.aclose()

    assert [u["id"] for u in users] == ["u1", "u2"]
    assert all(r.url.host == ORG for r in seen)


async def test_the_next_page_request_keeps_the_cursor_in_its_query():
    seen: list[httpx.Request] = []
    client = _client(_paged_users_api(seen, f"{API}/users?after=u1&limit=200"))

    await _list_users(client)
    await client.aclose()

    assert seen[1].url.params["after"] == "u1"


async def test_the_group_listing_follows_the_cursor_to_the_next_page():
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.params.get("after") == "g1":
            return httpx.Response(200, json=[{"id": "g2", "profile": {"name": "two"}}])
        return httpx.Response(
            200,
            json=[{"id": "g1", "profile": {"name": "one"}}],
            headers={"link": f'<{API}/groups?after=g1&limit=200>; rel="next"'},
        )

    client = _client(_handler)
    domain, token, accessor = _patched(client)
    with domain, token, accessor:
        groups = await okta_manager.list_okta_groups()
    await client.aclose()

    assert [g["id"] for g in groups] == ["g1", "g2"]


@pytest.mark.parametrize(
    "next_link",
    [
        "https://attacker.example/api/v1/users?after=u1",
        f"http://{ORG}/api/v1/users?after=u1",
        f"https://{ORG}:8443/api/v1/users?after=u1",
        f"https://user:pw@{ORG}/api/v1/users?after=u1",
        f"https://{ORG}/other/users?after=u1",
        f"https://{ORG}/api/v1/../../other",
        f"https://{ORG}.attacker.example/api/v1/users",
    ],
)
async def test_a_next_page_outside_the_okta_api_is_refused(next_link):
    seen: list[httpx.Request] = []
    client = _client(_paged_users_api(seen, next_link))

    with pytest.raises(ValueError, match="pagination link outside"):
        await _list_users(client)
    await client.aclose()

    # The admin token went only to the configured org, on the first page.
    assert len(seen) == 1
    assert seen[0].url.host == ORG
