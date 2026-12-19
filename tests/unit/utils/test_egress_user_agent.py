"""Unit tests for the User-Agent every egress client sends.

A request the gateway makes on its own behalf identifies itself as
``mcp-gateway-registry/<version> (<component>)``. A User-Agent the caller sets,
per client or per request, wins, so the MCP proxy hop can keep relaying the end
client's own User-Agent.
"""

from __future__ import annotations

import sys

import httpx
import pytest

from registry.utils import url_guard
from registry.utils.url_guard import PROXY_PROFILE


class _StubSettings:
    egress_http_pool_max_connections = 10
    egress_http_pool_max_keepalive = 5
    egress_http_pool_keepalive_expiry_seconds = 5.0
    egress_http_pool_connect_retries = 1
    ssrf_allowed_hosts = ""
    ssrf_allowed_cidrs = ""


@pytest.fixture(autouse=True)
async def _clean_state(monkeypatch):
    monkeypatch.setattr(url_guard, "settings", _StubSettings())
    monkeypatch.setattr(url_guard, "_user_agent_component", None)
    url_guard.reset_shared_clients_for_tests()
    yield
    await url_guard.aclose_shared_clients()
    url_guard.reset_shared_clients_for_tests()


def _version() -> str:
    from registry.version import __version__

    return __version__


async def test_user_agent_names_the_product_and_version():
    assert url_guard.egress_user_agent() == f"mcp-gateway-registry/{url_guard._egress_version()}"


async def test_the_process_component_is_appended():
    url_guard.set_egress_user_agent_component("auth-server")
    assert url_guard.egress_user_agent() == (
        f"mcp-gateway-registry/{url_guard._egress_version()} (auth-server)"
    )


async def test_this_checkout_sends_no_commit_hash():
    import re

    version = url_guard.egress_user_agent().split("/", 1)[1]
    assert re.fullmatch(r"\d+(\.\d+){1,3}|unknown", version), version


@pytest.mark.parametrize(
    "name",
    [
        "",
        "Auth-Server",
        "auth server",
        "auth\r\nX-Injected: 1",
        "auth-server\n",
        "-leading",
        "a" * 33,
    ],
)
async def test_an_unsafe_component_is_refused(name):
    with pytest.raises(ValueError, match="User-Agent component"):
        url_guard.set_egress_user_agent_component(name)
    assert url_guard._user_agent_component is None


async def test_version_falls_back_to_build_version_without_registry_version(monkeypatch):
    # The openapi-mcp image copies url_guard without registry/version.py.
    monkeypatch.setitem(sys.modules, "registry.version", None)
    monkeypatch.setenv("BUILD_VERSION", "9.9.9-4-gabcdef1")
    assert url_guard._egress_version() == "9.9.9"


@pytest.mark.parametrize(
    "raw",
    ["1.2.3\r\nX-Injected: 1", "1.2.3\nX", "1.2.3 beta", "1.2.3-é", "v" * 65],
)
async def test_an_unsafe_build_version_is_sent_as_unknown(monkeypatch, raw):
    monkeypatch.setitem(sys.modules, "registry.version", None)
    monkeypatch.setenv("BUILD_VERSION", raw)
    assert url_guard._egress_version() == "unknown"


async def test_an_unsafe_registry_version_is_sent_as_unknown(monkeypatch):
    import registry.version

    monkeypatch.setattr(registry.version, "__version__", "1.2.3\r\nX: y")
    assert url_guard._egress_version() == "unknown"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1.39.0", "1.39.0"),
        ("v1.39.0", "1.39.0"),
        # A git describe suffix names the exact commit; only the release is sent.
        ("1.39.0-33-g0b37248e", "1.39.0"),
        ("1.39.0-33-g0b37248e-dirty", "1.39.0"),
        ("1.40.0rc1", "1.40.0"),
        # git describe --always with no tags gives a bare hash: no release to send.
        ("0b37248e", "unknown"),
        ("1234567", "unknown"),
    ],
)
async def test_only_the_release_version_is_sent(monkeypatch, raw, expected):
    import registry.version

    monkeypatch.setattr(registry.version, "__version__", raw)
    assert url_guard._egress_version() == expected


async def test_version_is_unknown_when_nothing_names_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "registry.version", None)
    monkeypatch.delenv("BUILD_VERSION", raising=False)
    assert url_guard._egress_version() == "unknown"


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: url_guard.shared_plain_async_client(), id="shared_plain_async"),
        pytest.param(
            lambda: url_guard.shared_guarded_async_client(profile=PROXY_PROFILE),
            id="shared_guarded_async",
        ),
        pytest.param(lambda: url_guard.shared_plain_client(), id="shared_plain_sync"),
    ],
)
async def test_every_pooled_factory_sends_the_user_agent(factory):
    url_guard.set_egress_user_agent_component("registry")
    client = factory()
    assert client.headers.get_list("user-agent") == [url_guard.egress_user_agent()]


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: url_guard.guarded_client(), id="guarded_sync"),
        pytest.param(lambda: url_guard.guarded_async_client(), id="guarded_async"),
        pytest.param(lambda: url_guard.instance_metadata_client(), id="metadata_sync"),
        pytest.param(lambda: url_guard.instance_metadata_async_client(), id="metadata_async"),
    ],
)
async def test_every_per_call_factory_sends_the_user_agent(factory):
    url_guard.set_egress_user_agent_component("registry")
    client = factory()
    try:
        assert client.headers.get_list("user-agent") == [url_guard.egress_user_agent()]
    finally:
        if isinstance(client, httpx.AsyncClient):
            await client.aclose()
        else:
            client.close()


async def test_a_caller_user_agent_wins_on_a_guarded_client():
    client = url_guard.guarded_async_client(headers={"user-agent": "custom-tool/1.0"})
    try:
        assert client.headers.get_list("user-agent") == ["custom-tool/1.0"]
    finally:
        await client.aclose()


async def test_other_caller_headers_are_kept_beside_it():
    client = url_guard.guarded_async_client(headers={"Accept": "application/json"})
    try:
        assert client.headers["accept"] == "application/json"
        assert client.headers["user-agent"] == url_guard.egress_user_agent()
    finally:
        await client.aclose()


async def test_a_per_request_user_agent_wins_on_a_pooled_client():
    # The MCP proxy hop relays the end client's User-Agent per request.
    request = url_guard.shared_guarded_async_client(profile=PROXY_PROFILE).build_request(
        "POST", "https://mcp.example/mcp", headers={"User-Agent": "claude-code/2.0"}
    )
    assert request.headers.get_list("user-agent") == ["claude-code/2.0"]


async def test_the_user_agent_reaches_the_wire():
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    url_guard.set_egress_user_agent_component("registry")
    client = url_guard._PooledAsyncClient(
        transport=httpx.MockTransport(_handler),
        headers=url_guard._with_egress_user_agent(),
    )
    await client.get("https://idp.example/")
    await client.aclose()
    assert seen[0].headers["user-agent"] == url_guard.egress_user_agent()


async def test_the_mcp_sdk_client_sends_the_user_agent_and_keeps_sdk_headers():
    from registry.core import mcp_client

    url_guard.set_egress_user_agent_component("registry")
    async with mcp_client._guarded_http_client(
        PROXY_PROFILE, headers={"mcp-protocol-version": "2025-06-18"}
    ) as client:
        assert client.headers["user-agent"] == url_guard.egress_user_agent()
        assert client.headers["mcp-protocol-version"] == "2025-06-18"


async def test_an_sdk_user_agent_wins_on_the_mcp_sdk_client():
    from registry.core import mcp_client

    async with mcp_client._guarded_http_client(
        PROXY_PROFILE, headers={"user-agent": "mcp-sdk/1"}
    ) as client:
        assert client.headers.get_list("user-agent") == ["mcp-sdk/1"]
