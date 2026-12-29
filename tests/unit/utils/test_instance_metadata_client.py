"""Unit tests for the instance-metadata egress clients in url_guard.

The cloud metadata services are link-local, so a forward proxy would answer from
its own host, and the AWS endpoints return credentials over plain HTTP. These
clients therefore always dial direct, never read the proxy environment, store no
cookies, and refuse every host that is not a metadata service.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from registry.exceptions import UrlValidationError
from registry.utils import url_guard
from registry.utils.url_guard import (
    NoStoreCookieJar,
    instance_metadata_async_client,
    instance_metadata_client,
)

PROXY_ENV: dict[str, str] = {
    "HTTP_PROXY": "http://corp-proxy.internal:3128",
    "HTTPS_PROXY": "http://corp-proxy.internal:3128",
    "EGRESS_FORWARD_PROXY_ENABLED": "true",
}

METADATA_URLS: list[str] = [
    "http://169.254.169.254/latest/api/token",
    "http://169.254.170.2/v4/task-id",
    "http://[fd00:ec2::254]/latest/meta-data/",
    "http://metadata.google.internal/computeMetadata/v1/instance/zone",
]

NON_METADATA_URLS: list[str] = [
    "https://example.com/",
    "http://10.0.0.5/latest/meta-data/",
    "http://169.254.169.253/",
    "http://metadata.google.internal.example.com/",
    "http://keycloak:8080/realms/mcp",
]


@pytest.mark.parametrize("url", METADATA_URLS)
async def test_async_client_reaches_metadata_hosts(url):
    with patch.object(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        new=AsyncMock(return_value=httpx.Response(200)),
    ) as direct:
        async with instance_metadata_async_client() as client:
            response = await client.get(url)
    assert response.status_code == 200
    direct.assert_awaited_once()


@pytest.mark.parametrize("url", NON_METADATA_URLS)
async def test_async_client_refuses_other_hosts_before_connecting(url):
    with patch.object(httpx.AsyncHTTPTransport, "handle_async_request") as direct:
        async with instance_metadata_async_client() as client:
            with pytest.raises(UrlValidationError, match="instance-metadata client"):
                await client.get(url)
    direct.assert_not_called()


@pytest.mark.parametrize("url", METADATA_URLS)
def test_sync_client_reaches_metadata_hosts(url):
    with patch.object(
        httpx.HTTPTransport,
        "handle_request",
        return_value=httpx.Response(200),
    ) as direct:
        with instance_metadata_client() as client:
            response = client.get(url)
    assert response.status_code == 200
    direct.assert_called_once()


@pytest.mark.parametrize("url", NON_METADATA_URLS)
def test_sync_client_refuses_other_hosts_before_connecting(url):
    with patch.object(httpx.HTTPTransport, "handle_request") as direct:
        with instance_metadata_client() as client:
            with pytest.raises(UrlValidationError, match="instance-metadata client"):
                client.get(url)
    direct.assert_not_called()


async def test_async_client_ignores_the_proxy_environment():
    with patch.dict("os.environ", PROXY_ENV):
        async with instance_metadata_async_client() as client:
            assert client._mounts == {}
            assert isinstance(client._transport, url_guard._InstanceMetadataAsyncTransport)


def test_sync_client_ignores_the_proxy_environment():
    with patch.dict("os.environ", PROXY_ENV):
        with instance_metadata_client() as client:
            assert client._mounts == {}
            assert isinstance(client._transport, url_guard._InstanceMetadataTransport)


async def test_async_client_stores_no_cookies():
    async with instance_metadata_async_client() as client:
        assert isinstance(client.cookies.jar, NoStoreCookieJar)
        client.cookies.set("sid", "value", domain="169.254.169.254")
        assert len(client.cookies) == 0


def test_sync_client_stores_no_cookies():
    with instance_metadata_client() as client:
        assert isinstance(client.cookies.jar, NoStoreCookieJar)
        client.cookies.set("sid", "value", domain="169.254.169.254")
        assert len(client.cookies) == 0


async def test_async_client_does_not_follow_redirects():
    async with instance_metadata_async_client() as client:
        assert client.follow_redirects is False


def test_timeout_defaults_and_overrides():
    with instance_metadata_client() as client:
        assert client.timeout.connect == url_guard._INSTANCE_METADATA_TIMEOUT_SECONDS
    with instance_metadata_client(timeout=0.3) as client:
        assert client.timeout.connect == 0.3


def test_refusal_message_names_the_alternatives():
    request = httpx.Request("GET", "https://example.com/")
    with pytest.raises(UrlValidationError) as exc:
        url_guard._require_instance_metadata_host(request)
    message = str(exc.value)
    assert "shared_plain_async_client" in message
    assert "guarded client" in message


def test_metadata_host_check_is_case_insensitive():
    request = httpx.Request("GET", "http://METADATA.google.internal/computeMetadata/v1/")
    url_guard._require_instance_metadata_host(request)


def test_metadata_client_is_built_through_httpx_client_name():
    # Callers' tests patch httpx.Client / httpx.AsyncClient to stub the probe, so
    # the factories must look the class up by name at call time.
    sentinel = MagicMock()
    with patch.object(httpx, "Client", return_value=sentinel):
        assert instance_metadata_client() is sentinel
