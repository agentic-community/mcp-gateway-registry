"""Unit tests for the IdP admin API calls in the Okta and Auth0 M2M sync services.

Both services call the IdP through the process-wide plain pooled client, await
the call instead of blocking the event loop, pass credentials and the timeout per
request, and turn any transport, status or body error into ValueError.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from registry.services import auth0_m2m_sync, okta_m2m_sync
from registry.services.auth0_m2m_sync import Auth0M2MSync
from registry.services.okta_m2m_sync import OktaM2MSync

pytestmark = pytest.mark.unit


def _okta_sync() -> OktaM2MSync:
    db = MagicMock()
    db.__getitem__.return_value = MagicMock()
    return OktaM2MSync(db=db, okta_domain="dev-123.okta.com", okta_api_token="okta-token")  # noqa: S106


def _auth0_sync() -> Auth0M2MSync:
    db = MagicMock()
    db.__getitem__.return_value = MagicMock()
    return Auth0M2MSync(
        db=db,
        auth0_domain="dev-abc.us.auth0.com",
        m2m_client_id="mgmt-client",
        m2m_client_secret="mgmt-secret",  # noqa: S106 - test fixture
    )


def _response(
    status_code: int,
    url: str,
    json_body: object = None,
    content: bytes | None = None,
) -> httpx.Response:
    request = httpx.Request("GET", url)
    if content is not None:
        return httpx.Response(status_code, content=content, request=request)
    return httpx.Response(status_code, json=json_body, request=request)


def _pooled(**methods: AsyncMock) -> MagicMock:
    client = MagicMock()
    for name, mock in methods.items():
        setattr(client, name, mock)
    return client


class TestOktaApplications:
    async def test_uses_the_pooled_client_with_per_request_credentials(self):
        get = AsyncMock(return_value=_response(200, "https://dev-123.okta.com/api/v1/apps", []))
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            assert await _okta_sync()._get_okta_applications() == []

        args, kwargs = get.call_args
        assert args[0] == "https://dev-123.okta.com/api/v1/apps"
        assert kwargs["headers"]["Authorization"] == "SSWS okta-token"
        assert kwargs["timeout"] == okta_m2m_sync._IDP_API_TIMEOUT_SECONDS

    async def test_http_error_status_becomes_value_error(self):
        get = AsyncMock(return_value=_response(403, "https://dev-123.okta.com/api/v1/apps", {}))
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            with pytest.raises(ValueError, match="Okta API request failed"):
                await _okta_sync()._get_okta_applications()

    async def test_transport_error_becomes_value_error(self):
        get = AsyncMock(side_effect=httpx.ConnectError("refused"))
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            with pytest.raises(ValueError, match="Okta API request failed"):
                await _okta_sync()._get_okta_applications()

    async def test_unparseable_body_becomes_value_error(self):
        get = AsyncMock(
            return_value=_response(200, "https://dev-123.okta.com/api/v1/apps", content=b"<html>")
        )
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            with pytest.raises(ValueError, match="Okta API request failed"):
                await _okta_sync()._get_okta_applications()

    async def test_non_utf8_body_becomes_value_error(self):
        get = AsyncMock(
            return_value=httpx.Response(
                200,
                content=b"\xff\xfe",
                headers={"content-type": "application/json; charset=utf-8"},
                request=httpx.Request("GET", "https://dev-123.okta.com/api/v1/apps"),
            )
        )
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            with pytest.raises(ValueError, match="Okta API request failed"):
                await _okta_sync()._get_okta_applications()

    async def test_malformed_url_becomes_value_error(self):
        get = AsyncMock(side_effect=httpx.InvalidURL("bad url"))
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            with pytest.raises(ValueError, match="Okta API request failed"):
                await _okta_sync()._get_okta_applications()


class TestAuth0ManagementApi:
    async def test_token_request_uses_the_pooled_client(self):
        post = AsyncMock(
            return_value=_response(
                200, "https://dev-abc.us.auth0.com/oauth/token", {"access_token": "mgmt-token"}
            )
        )
        with patch.object(
            auth0_m2m_sync, "shared_plain_async_client", return_value=_pooled(post=post)
        ):
            assert await _auth0_sync()._get_management_api_token() == "mgmt-token"

        args, kwargs = post.call_args
        assert args[0] == "https://dev-abc.us.auth0.com/oauth/token"
        assert kwargs["data"]["client_secret"] == "mgmt-secret"
        assert kwargs["timeout"] == auth0_m2m_sync._IDP_API_TIMEOUT_SECONDS

    async def test_token_request_failure_becomes_value_error(self):
        post = AsyncMock(side_effect=httpx.ReadTimeout("slow"))
        with patch.object(
            auth0_m2m_sync, "shared_plain_async_client", return_value=_pooled(post=post)
        ):
            with pytest.raises(ValueError, match="Management API token request failed"):
                await _auth0_sync()._get_management_api_token()

    async def test_client_list_sends_the_bearer_per_request(self):
        get = AsyncMock(
            return_value=_response(200, "https://dev-abc.us.auth0.com/api/v2/clients", [{}])
        )
        with patch.object(
            auth0_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            assert await _auth0_sync()._get_auth0_clients("mgmt-token") == [{}]

        _, kwargs = get.call_args
        assert kwargs["headers"]["Authorization"] == "Bearer mgmt-token"
        assert kwargs["timeout"] == auth0_m2m_sync._IDP_API_TIMEOUT_SECONDS

    async def test_client_list_unparseable_body_becomes_value_error(self):
        get = AsyncMock(
            return_value=_response(
                200, "https://dev-abc.us.auth0.com/api/v2/clients", content=b"not json"
            )
        )
        with patch.object(
            auth0_m2m_sync, "shared_plain_async_client", return_value=_pooled(get=get)
        ):
            with pytest.raises(ValueError, match="Auth0 API request failed"):
                await _auth0_sync()._get_auth0_clients("mgmt-token")
