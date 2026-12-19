"""Every caller of the plain pooled client handles its forward-proxy refusal.

With EGRESS_FORWARD_PROXY_ENABLED on, the plain client refuses to send a public
plain-http target through the proxy and raises UrlValidationError, which is not
an httpx error. These tests inject that error at each call site and check the
site handles it the way it handles a connection failure, instead of letting it
escape as an unexpected exception.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from registry.exceptions import UrlValidationError

pytestmark = pytest.mark.unit


def _refusal() -> UrlValidationError:
    return UrlValidationError("http://public.example/x", "refusing an http target")


def _async_client(**methods) -> MagicMock:
    client = MagicMock()
    for name in methods:
        setattr(client, name, AsyncMock(side_effect=_refusal()))
    return client


class TestAnsClient:
    async def test_refusal_is_retried_and_counted_by_the_circuit_breaker(self):
        from registry.services import ans_client

        client = _async_client(get=True)
        with (
            patch.object(ans_client, "shared_plain_async_client", return_value=client),
            patch.object(ans_client, "_check_circuit_breaker", return_value=True),
            patch.object(ans_client, "_build_auth_header", return_value={}),
            patch.object(ans_client, "_record_failure") as record_failure,
            patch.object(ans_client.asyncio, "sleep", new=AsyncMock()),
        ):
            with pytest.raises(UrlValidationError):
                await ans_client.verify_ans_agent("a-1")

        assert client.get.await_count == ans_client.MAX_RETRIES
        record_failure.assert_called_once()


class TestGitHubAuth:
    async def test_refusal_returns_no_token_and_backs_off(self):
        from registry.services import github_auth

        provider = github_auth.GitHubAuthProvider()
        client = _async_client(post=True)
        with (
            patch.object(github_auth, "shared_plain_async_client", return_value=client),
            patch.object(github_auth.settings, "github_app_installation_id", "67890"),
            patch.object(github_auth.settings, "github_api_base_url", "http://public.example"),
            patch.object(provider, "_create_jwt", return_value="app-jwt"),
        ):
            assert await provider._get_github_app_token() is None

        assert provider._failure_retry_after > 0


class TestEmbeddings:
    def test_adapter_turns_a_refusal_into_runtime_error(self):
        from registry.embeddings import adapters

        with (
            patch.object(adapters, "_post", side_effect=_refusal()),
            patch.object(adapters.time, "sleep"),
        ):
            with pytest.raises(RuntimeError, match="Embeddings request failed"):
                adapters._post_with_retries(
                    "http://public.example/embed", {}, {"input": ["a"]}, 5, max_retries=1
                )

    def test_token_provider_turns_a_refusal_into_runtime_error(self):
        from registry.embeddings import token_provider

        client = MagicMock()
        client.post.side_effect = _refusal()
        provider = token_provider.EmbeddingsTokenProvider(
            token_endpoint="https://idp.example/token",
            client_id="c",
            client_secret="s",  # noqa: S106 - test fixture
        )
        with patch.object(token_provider, "shared_plain_client", return_value=client):
            with pytest.raises(RuntimeError, match="Network error contacting IdP"):
                provider.get_token()


class TestM2MSync:
    async def test_okta_sync_turns_a_refusal_into_value_error(self):
        from registry.services import okta_m2m_sync

        db = MagicMock()
        db.__getitem__.return_value = MagicMock()
        sync = okta_m2m_sync.OktaM2MSync(
            db=db,
            okta_domain="dev-123.okta.com",
            okta_api_token="t",  # noqa: S106
        )
        with patch.object(
            okta_m2m_sync, "shared_plain_async_client", return_value=_async_client(get=True)
        ):
            with pytest.raises(ValueError, match="Okta API request failed"):
                await sync._get_okta_applications()

    async def test_auth0_sync_turns_a_refusal_into_value_error(self):
        from registry.services import auth0_m2m_sync

        db = MagicMock()
        db.__getitem__.return_value = MagicMock()
        sync = auth0_m2m_sync.Auth0M2MSync(
            db=db,
            auth0_domain="dev.auth0.com",
            m2m_client_id="c",
            m2m_client_secret="s",  # noqa: S106 - test fixture
        )
        with patch.object(
            auth0_m2m_sync, "shared_plain_async_client", return_value=_async_client(post=True)
        ):
            with pytest.raises(ValueError, match="Management API token request failed"):
                await sync._get_management_api_token()


class TestOpenApiMcpClient:
    async def test_health_returns_none_on_a_refusal(self):
        from registry.services import openapi_mcp_client

        with patch.object(
            openapi_mcp_client, "shared_plain_async_client", return_value=_async_client(get=True)
        ):
            assert await openapi_mcp_client.health() is None
