"""Unit tests for the pooled egress HTTP client accessors in url_guard.

Covers the connection-pooling contract: process-lifetime sharing keyed by
(profile, verify), cookie non-persistence (no cross-request/user bleed), the
keep-alive reconnect helper, and lifespan teardown/rebuild.
"""

from __future__ import annotations

import httpx
import pytest

from registry.utils import url_guard
from registry.utils.url_guard import (
    CREDENTIALED_OAUTH_PROFILE,
    PROXY_PROFILE,
    GuardedAsyncTransport,
    post_with_reconnect,
    shared_guarded_async_client,
    shared_plain_async_client,
    shared_plain_client,
)


class _StubSettings:
    """Minimal settings stub: pool knobs + the SSRF allowlist knobs the profiles read."""

    egress_http_pool_max_connections = 42
    egress_http_pool_max_keepalive = 7
    egress_http_pool_keepalive_expiry_seconds = 11.0
    egress_http_pool_connect_retries = 3
    ssrf_allowed_hosts = ""
    ssrf_allowed_cidrs = ""


@pytest.fixture(autouse=True)
async def _pool_env(monkeypatch):
    monkeypatch.setattr(url_guard, "settings", _StubSettings())
    url_guard.reset_shared_clients_for_tests()
    yield
    await url_guard.aclose_shared_clients()
    url_guard.reset_shared_clients_for_tests()


async def test_guarded_client_shared_per_profile_and_verify():
    a = shared_guarded_async_client(profile=PROXY_PROFILE)
    assert shared_guarded_async_client(profile=PROXY_PROFILE) is a
    # different profile -> different pooled client
    assert shared_guarded_async_client(profile=CREDENTIALED_OAUTH_PROFILE) is not a
    # verify is part of the key: a verify=False client is never reused where
    # verification is expected
    assert shared_guarded_async_client(profile=PROXY_PROFILE, verify=False) is not a


async def test_guarded_client_wraps_guarded_transport_with_profile():
    client = shared_guarded_async_client(profile=CREDENTIALED_OAUTH_PROFILE)
    assert isinstance(client._transport, GuardedAsyncTransport)
    # The SSRF guard is preserved: the shared client carries the profile's
    # per-request validate+pin transport.
    assert client._transport._guard_profile is CREDENTIALED_OAUTH_PROFILE


async def test_plain_client_shared():
    a = shared_plain_async_client()
    assert shared_plain_async_client() is a


async def test_pool_limits_reflect_settings():
    limits = url_guard._pool_limits()
    assert limits.max_connections == 42
    assert limits.max_keepalive_connections == 7
    assert limits.keepalive_expiry == 11.0


@pytest.mark.parametrize(
    "factory",
    [
        lambda: shared_guarded_async_client(profile=PROXY_PROFILE),
        lambda: shared_plain_async_client(),
    ],
)
async def test_configured_limits_reach_the_connection_pool(factory):
    # Regression guard: httpx.AsyncClient DROPS its own ``limits=`` whenever an
    # explicit ``transport=`` is supplied (AsyncClient._init_transport returns the
    # given transport untouched), so the limits must be constructed ON the transport.
    # Asserting _pool_limits() alone passed while every EGRESS_HTTP_POOL_* value was
    # inert and the pools ran on httpx's defaults (100/20/5s).
    pool = factory()._transport._pool
    assert pool._max_connections == 42
    assert pool._max_keepalive_connections == 7
    assert pool._keepalive_expiry == 11.0
    assert pool._retries == 3


async def test_no_default_auth_header():
    # No shared default identity header: credentials ride per-request only.
    for client in (
        shared_guarded_async_client(profile=PROXY_PROFILE),
        shared_plain_async_client(),
    ):
        assert "authorization" not in {k.lower() for k in client.headers}


async def test_no_cookie_persistence_uses_no_store_jar():
    # Cookies are never stored (a no-store jar), so a Set-Cookie can never be
    # replayed onto a later OR concurrent request sharing the pooled client.
    from registry.utils.url_guard import NoStoreCookieJar

    for client in (
        shared_plain_async_client(),
        shared_guarded_async_client(profile=PROXY_PROFILE),
    ):
        assert isinstance(client.cookies.jar, NoStoreCookieJar)
        # Even an explicit set is dropped -> nothing to replay, no shared state to race.
        client.cookies.set("sid", "secret", domain="example.com")
        assert len(client.cookies) == 0
        # A real Set-Cookie extracted from a response is likewise not stored.
        resp = httpx.Response(
            200,
            headers=[("set-cookie", "sid=leaked; Domain=example.com; Path=/")],
            request=httpx.Request("GET", "https://example.com/"),
        )
        client.cookies.extract_cookies(resp)
        assert len(client.cookies) == 0


async def test_rebuilds_after_close():
    a = shared_plain_async_client()
    await a.aclose()
    b = shared_plain_async_client()
    assert b is not a
    assert not b.is_closed


# ---------------------------------------------------------------------------
# Pooled clients carry no shared request state.
# ---------------------------------------------------------------------------


def _pooled_clients() -> list[httpx.AsyncClient]:
    return [
        shared_plain_async_client(),
        shared_guarded_async_client(profile=PROXY_PROFILE),
    ]


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("headers", {"Authorization": "Bearer leaked"}),
        ("auth", ("user", "password")),
        ("cookies", {"sid": "leaked"}),
        ("params", {"api_key": "leaked"}),
        ("base_url", "https://other.example"),
        ("event_hooks", {"request": [], "response": []}),
        ("timeout", 99.0),
        ("follow_redirects", True),
        ("max_redirects", 50),
    ],
)
async def test_pooled_client_refuses_shared_attribute_reassignment(attribute, value):
    for client in _pooled_clients():
        with pytest.raises(AttributeError, match="pooled egress client"):
            setattr(client, attribute, value)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda h: h.__setitem__("Authorization", "Bearer leaked"), id="setitem"),
        pytest.param(lambda h: h.update({"Authorization": "Bearer leaked"}), id="update"),
        pytest.param(lambda h: h.setdefault("X-Api-Key", "leaked"), id="setdefault"),
        pytest.param(lambda h: h.__delitem__("accept"), id="delitem"),
        pytest.param(lambda h: h.pop("accept"), id="pop"),
    ],
)
async def test_pooled_client_default_headers_refuse_in_place_edits(mutate):
    for client in _pooled_clients():
        with pytest.raises(AttributeError, match="pooled egress client"):
            mutate(client.headers)
        assert "authorization" not in client.headers


async def test_pooled_client_cookie_jar_cannot_be_swapped_for_a_storing_one():
    import http.cookiejar

    for client in _pooled_clients():
        with pytest.raises(AttributeError, match="pooled egress client"):
            client.cookies.jar = http.cookiejar.CookieJar()
        assert isinstance(client.cookies.jar, url_guard.NoStoreCookieJar)


async def test_pooled_client_event_hooks_cannot_be_appended():
    for client in _pooled_clients():
        with pytest.raises(AttributeError):
            client.event_hooks["request"].append(lambda request: None)


async def test_pooled_client_refuses_async_with():
    # Leaving an ``async with`` block would close the pool for every other caller.
    client = shared_plain_async_client()
    with pytest.raises(TypeError, match="async with"):
        async with client:
            pass
    assert not client.is_closed


async def test_pooled_client_headers_copy_is_editable():
    copied = shared_plain_async_client().headers.copy()
    copied["X-Request-Id"] = "abc"
    assert copied["X-Request-Id"] == "abc"


async def test_per_request_credentials_do_not_persist_on_a_pooled_client():
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"set-cookie": "sid=from-upstream; Path=/"})

    client = url_guard._PooledAsyncClient(transport=httpx.MockTransport(_handler))
    await client.get("https://idp.example/a", headers={"Authorization": "Bearer user-a"})
    await client.get("https://idp.example/b")
    await client.aclose()

    first, second = seen
    assert first.headers["authorization"] == "Bearer user-a"
    assert "authorization" not in second.headers
    assert "cookie" not in second.headers


async def test_pooled_client_construction_arguments_still_apply():
    calls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200)

    async def _hook(request: httpx.Request) -> None:
        calls.append(str(request.url))

    client = url_guard._PooledAsyncClient(
        transport=httpx.MockTransport(_handler),
        headers={"X-Component": "registry"},
        event_hooks={"request": [_hook]},
    )
    response = await client.get("https://idp.example/a")
    await client.aclose()

    assert response.request.headers["x-component"] == "registry"
    assert calls == ["https://idp.example/a"]


async def test_aclose_closes_all_and_accessor_rebuilds():
    guarded = shared_guarded_async_client(profile=PROXY_PROFILE)
    plain = shared_plain_async_client()
    await url_guard.aclose_shared_clients()
    assert guarded.is_closed
    assert plain.is_closed
    # accessor lazily rebuilds a fresh open client
    assert shared_guarded_async_client(profile=PROXY_PROFILE) is not guarded


class _FakeClient:
    """Stands in for a pooled client to exercise post_with_reconnect."""

    def __init__(self, *, fail_times: int, exc: Exception):
        self._fail_times = fail_times
        self._exc = exc
        self.calls = 0

    async def post(self, url, **kwargs):
        self.calls += 1
        if self.calls <= self._fail_times:
            raise self._exc
        return httpx.Response(200, request=httpx.Request("POST", url))


async def test_post_with_reconnect_retries_once_and_signals():
    resets = []
    client = _FakeClient(fail_times=1, exc=httpx.RemoteProtocolError("server disconnected"))
    resp = await post_with_reconnect(
        client, "https://idp/token", data={"a": "b"}, on_reset=lambda: resets.append(1)
    )
    assert resp.status_code == 200
    assert client.calls == 2  # one failure, one successful retry
    assert resets == [1]  # on_reset fired exactly once


async def test_post_with_reconnect_no_retry_on_success():
    client = _FakeClient(fail_times=0, exc=httpx.ConnectError("unused"))
    resp = await post_with_reconnect(client, "https://idp/token")
    assert resp.status_code == 200
    assert client.calls == 1


async def test_post_with_reconnect_reraises_when_retry_also_fails():
    client = _FakeClient(fail_times=2, exc=httpx.RemoteProtocolError("down"))
    with pytest.raises(httpx.RemoteProtocolError):
        await post_with_reconnect(client, "https://idp/token")
    assert client.calls == 2  # original + one retry, then gives up


async def test_post_with_reconnect_does_not_retry_connect_error():
    # A connect failure is retried by the transport's ``retries=``, not here, so
    # post_with_reconnect must NOT double-retry it -- it propagates on the first call.
    client = _FakeClient(fail_times=1, exc=httpx.ConnectError("connect"))
    with pytest.raises(httpx.ConnectError):
        await post_with_reconnect(client, "https://idp/token")
    assert client.calls == 1  # no reconnect retry for a connect failure


async def test_pinning_coalesces_hostnames_sharing_an_ip(monkeypatch):
    # The guard rewrites the connect host to the resolved IP, so httpcore pools by
    # IP: two different hostnames that resolve to the SAME public IP pin to the same
    # origin -- the mechanism behind cross-hostname connection coalescing on a shared
    # client. The Host header and TLS SNI stay the ORIGINAL hostname per request, so
    # routing stays correct and each request is independently validated+pinned (no
    # SSRF bypass).
    #
    # What coalescing DOES change: sni_hostname only takes effect on the handshake
    # that OPENS a connection. A second hostname reusing that connection performs no
    # handshake, so nothing re-checks that the cert covers it -- a request to C can
    # succeed over B's connection where C's own cert would have failed. That is
    # acceptable here (both hostnames resolving to one IP means one TLS terminator
    # legitimately serves both, so no credential reaches a new party), but it is NOT
    # "cert identity is unaffected". See the coalescing NOTE in url_guard.
    from registry.utils import url_guard as ug

    async def _fake_resolve(hostname, port, allowlist, *, allow_private=False):
        return ["203.0.113.7"]  # one shared public IP for every hostname

    monkeypatch.setattr(ug, "_resolve_public_ips_async", _fake_resolve)

    transport = shared_guarded_async_client(profile=PROXY_PROFILE)._transport
    pinned_hosts = []
    for host in ("a.example.com", "b.example.com"):
        pinned = await transport._pin_request_async(httpx.Request("POST", f"https://{host}/mcp"))
        pinned_hosts.append(pinned.url.host)
        assert pinned.headers["host"] == host  # Host preserved (routing)
        # SNI is set per request, but only matters on the handshake that opens the
        # connection (see the note above).
        assert pinned.extensions["sni_hostname"] == host

    # Both hostnames pinned to the same IP -> same httpcore pool origin -> coalesce.
    assert pinned_hosts == ["203.0.113.7", "203.0.113.7"]


# ---------------------------------------------------------------------------
# verify keying, and the sync plain client (shared_plain_client).
# ---------------------------------------------------------------------------


async def test_plain_client_shared_per_verify():
    a = shared_plain_async_client()
    assert shared_plain_async_client(verify=True) is a
    # A verify=False client is never reused where verification is expected.
    assert shared_plain_async_client(verify=False) is not a


async def test_plain_client_passes_verify_to_its_transport():
    import ssl

    context = ssl.create_default_context()
    client = shared_plain_async_client(verify=context)
    assert client._transport._delegate_kwargs["verify"] is context
    # An SSLContext keys by identity, so the same context reuses the same pool.
    assert shared_plain_async_client(verify=context) is client


async def test_sync_plain_client_shared_per_verify():
    a = shared_plain_client()
    assert shared_plain_client() is a
    assert shared_plain_client(verify=False) is not a


async def test_sync_plain_client_uses_the_proxy_routed_transport_and_pool_limits():
    client = shared_plain_client()
    assert isinstance(client._transport, url_guard.PlainProxyRoutedTransport)
    pool = client._transport._pool
    assert pool._max_connections == 42
    assert pool._max_keepalive_connections == 7
    assert pool._keepalive_expiry == 11.0
    assert pool._retries == 3


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("headers", {"Authorization": "Bearer leaked"}),
        ("auth", ("user", "password")),
        ("cookies", {"sid": "leaked"}),
        ("event_hooks", {"request": [], "response": []}),
    ],
)
async def test_sync_plain_client_refuses_shared_attribute_reassignment(attribute, value):
    with pytest.raises(AttributeError, match="pooled egress client"):
        setattr(shared_plain_client(), attribute, value)


async def test_sync_plain_client_default_headers_refuse_in_place_edits():
    with pytest.raises(AttributeError, match="pooled egress client"):
        shared_plain_client().headers["Authorization"] = "Bearer leaked"


async def test_sync_plain_client_refuses_with():
    client = shared_plain_client()
    with pytest.raises(TypeError, match="'with'"):
        with client:
            pass
    assert not client.is_closed


async def test_sync_plain_client_stores_no_cookies():
    client = shared_plain_client()
    assert isinstance(client.cookies.jar, url_guard.NoStoreCookieJar)
    client.cookies.set("sid", "secret", domain="example.com")
    assert len(client.cookies) == 0


async def test_sync_plain_client_creation_is_thread_safe():
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=16) as pool:
        clients = list(pool.map(lambda _: shared_plain_client(), range(64)))
    assert len({id(client) for client in clients}) == 1


async def test_sync_per_request_credentials_do_not_persist():
    seen: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, headers={"set-cookie": "sid=from-upstream; Path=/"})

    client = url_guard._PooledClient(transport=httpx.MockTransport(_handler))
    client.get("https://idp.example/a", headers={"Authorization": "Bearer user-a"})
    client.get("https://idp.example/b")
    client.close()

    first, second = seen
    assert first.headers["authorization"] == "Bearer user-a"
    assert "authorization" not in second.headers
    assert "cookie" not in second.headers


async def test_aclose_closes_sync_plain_clients_and_accessor_rebuilds():
    client = shared_plain_client()
    await url_guard.aclose_shared_clients()
    assert client.is_closed
    rebuilt = shared_plain_client()
    assert rebuilt is not client
    assert not rebuilt.is_closed


# ---------------------------------------------------------------------------
# httpx names re-exported for callers, so they need no httpx import.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("HTTPError", httpx.HTTPError),
        ("HTTPStatusError", httpx.HTTPStatusError),
        ("RequestError", httpx.RequestError),
        ("TimeoutException", httpx.TimeoutException),
        ("ConnectError", httpx.ConnectError),
        ("TransportError", httpx.TransportError),
        ("InvalidURL", httpx.InvalidURL),
        ("HTTPResponse", httpx.Response),
    ],
)
async def test_reexported_names_are_the_httpx_classes(name, expected):
    assert getattr(url_guard, name) is expected


async def test_reexported_error_catches_what_the_pooled_client_raises():
    def _handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    client = url_guard._PooledAsyncClient(transport=httpx.MockTransport(_handler))
    with pytest.raises(url_guard.RequestError):
        await client.get("https://idp.example/")
    await client.aclose()


@pytest.mark.parametrize(
    "alias,target",
    [("AsyncHTTPClient", httpx.AsyncClient), ("HTTPClient", httpx.Client)],
)
async def test_client_aliases_are_annotation_only(alias, target):
    value = getattr(url_guard, alias)
    assert value.__value__ is target
    # Not callable, so the alias cannot be used to build a bare, unguarded client.
    with pytest.raises(TypeError):
        value()


async def test_is_http_status_error_tells_status_errors_apart():
    request = httpx.Request("GET", "https://idp.example/groups/g1")
    status_error = httpx.HTTPStatusError(
        "404", request=request, response=httpx.Response(404, request=request)
    )
    assert url_guard.is_http_status_error(status_error) is True
    assert url_guard.is_http_status_error(httpx.ConnectError("refused")) is False
    assert url_guard.is_http_status_error(ValueError("Group 'x' not found")) is False
