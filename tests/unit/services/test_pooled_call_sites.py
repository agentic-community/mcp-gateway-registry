"""Unit tests for pooled-client call sites that had no direct coverage.

Each test pins that the call goes through the module's shared plain client, with
the per-request timeout and credentials the bare client used to carry:

- the ANS agent lookup (registry/services/ans_client.py)
- the ANS health probe (registry/api/ans_routes.py)
- the registry's user-token mint call to the auth server's /internal/tokens
  (registry/api/server_routes.py)
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

pytestmark = pytest.mark.unit

ANS_ENDPOINT = "https://ans.example"


def _response(
    status_code: int,
    body: object = None,
) -> MagicMock:
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = body if body is not None else {}
    response.raise_for_status = MagicMock()
    return response


def _client(**methods: AsyncMock) -> MagicMock:
    client = MagicMock()
    for name, mock in methods.items():
        setattr(client, name, mock)
    return client


class TestAnsClient:
    @pytest.fixture(autouse=True)
    def _ans_settings(self):
        from registry.services import ans_client

        with (
            patch.object(ans_client.settings, "ans_api_endpoint", ANS_ENDPOINT),
            patch.object(ans_client.settings, "ans_api_timeout_seconds", 7),
            patch.object(ans_client, "_build_auth_header", return_value={"Authorization": "k"}),
            patch.object(ans_client, "_check_circuit_breaker", return_value=True),
            patch.object(ans_client, "_record_success"),
        ):
            yield

    async def test_agent_lookup_uses_the_pooled_client_and_timeout(self):
        from registry.services import ans_client

        get = AsyncMock(return_value=_response(200, {"agentId": "a-1"}))
        sentinel = object()
        with (
            patch.object(ans_client, "shared_plain_async_client", return_value=_client(get=get)),
            patch.object(ans_client, "_extract_metadata", return_value=sentinel) as extract,
        ):
            result = await ans_client.verify_ans_agent("a-1")

        assert result is sentinel
        args, kwargs = get.call_args
        assert args[0] == f"{ANS_ENDPOINT}/v1/agents/a-1"
        assert kwargs["timeout"] == 7
        assert kwargs["headers"] == {"Authorization": "k"}
        extract.assert_called_once()

    async def test_an_unknown_agent_returns_none(self):
        from registry.services import ans_client

        get = AsyncMock(return_value=_response(404))
        with patch.object(ans_client, "shared_plain_async_client", return_value=_client(get=get)):
            assert await ans_client.verify_ans_agent("missing") is None

    async def test_an_ans_name_is_resolved_with_the_pooled_client(self):
        from registry.services import ans_client

        get = AsyncMock(
            return_value=_response(
                200,
                {"agents": [{"ansName": "ans://v1.0.0.guide.example.com", "agentId": "a-9"}]},
            )
        )
        with patch.object(ans_client, "shared_plain_async_client", return_value=_client(get=get)):
            resolved = await ans_client._resolve_ans_id("ans://v1.0.0.guide.example.com")

        assert resolved == "a-9"
        args, kwargs = get.call_args
        assert args[0] == f"{ANS_ENDPOINT}/v1/agents"
        assert kwargs["params"]["agentHost"] == "guide.example.com"
        assert kwargs["timeout"] == 7


class TestAnsHealth:
    async def test_health_probe_uses_the_pooled_client(self):
        from registry.api import ans_routes

        get = AsyncMock(return_value=_response(200))
        with (
            patch.object(ans_routes.settings, "ans_integration_enabled", True),
            patch.object(ans_routes.settings, "ans_api_endpoint", ANS_ENDPOINT),
            patch.object(ans_routes.settings, "ans_api_key", "key"),
            patch.object(ans_routes.settings, "ans_api_secret", "secret"),
            patch(
                "registry.services.ans_client._check_circuit_breaker",
                return_value=True,
            ),
            patch.object(ans_routes, "shared_plain_async_client", return_value=_client(get=get)),
        ):
            result = await ans_routes.get_ans_health(
                request=MagicMock(), user_context={"is_admin": True}
            )

        assert result["status"] == "healthy"
        args, kwargs = get.call_args
        assert args[0] == f"{ANS_ENDPOINT}/v1/agents?limit=1"
        assert kwargs["timeout"] == 10
        assert kwargs["headers"]["Authorization"] == "sso-key key:secret"


class TestUserTokenMint:
    async def test_the_mint_calls_internal_tokens_through_the_pooled_client(self):
        from registry.api import server_routes

        request = MagicMock()
        request.json = AsyncMock(return_value={})
        request.headers = {}
        request.state = SimpleNamespace()
        user_context = {"username": "alice", "scopes": ["read"], "groups": ["devs"]}
        post = AsyncMock(
            return_value=_response(
                200, {"access_token": "minted", "expires_in": 3600, "token_type": "Bearer"}
            )
        )
        with (
            patch.object(
                server_routes, "shared_plain_async_client", return_value=_client(post=post)
            ),
            patch.object(server_routes.settings, "auth_server_url", "http://auth-server:8888"),
            patch("registry.auth.internal.generate_internal_token", return_value="internal-jwt"),
            patch(
                "registry.auth.dependencies.get_user_session_data",
                new=AsyncMock(return_value={}),
            ),
            patch.object(server_routes, "set_audit_action"),
        ):
            result = await server_routes.generate_user_token(request, user_context)

        assert result["tokens"]["access_token"] == "minted"
        args, kwargs = post.call_args
        assert args[0] == "http://auth-server:8888/internal/tokens"
        assert kwargs["timeout"] == 10.0
        assert kwargs["headers"]["Authorization"] == "Bearer internal-jwt"
        assert kwargs["json"]["user_context"]["username"] == "alice"
