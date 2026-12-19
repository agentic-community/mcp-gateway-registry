"""Unit tests for linking an ANS Agent ID to a registry agent or server.

Every way the ANS call can fail returns a clean ``{"success": False, ...}`` and
writes no link. That includes the plain client's refusal of a public plain-http
ANS endpoint through the forward proxy (UrlValidationError), which used to
escape as a 500 after the retry backoff.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from registry.exceptions import UrlValidationError
from registry.services import ans_client, ans_service

pytestmark = pytest.mark.unit

LINKERS = [
    pytest.param(ans_service.link_ans_to_agent, "get_agent_repository", id="agent"),
    pytest.param(ans_service.link_ans_to_server, "get_server_repository", id="server"),
]


def _repo(repo_factory: str) -> MagicMock:
    """The agent repository returns an object, the server repository a dict."""
    record = (
        {"registered_by": "alice"}
        if repo_factory == "get_server_repository"
        else SimpleNamespace(registered_by="alice")
    )
    repo = MagicMock()
    repo.get = AsyncMock(return_value=record)
    repo.update_field = AsyncMock()
    return repo


def _status_error(code: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://ans.example/v1/agents/a-1")
    return httpx.HTTPStatusError(
        str(code), request=request, response=httpx.Response(code, request=request)
    )


@pytest.mark.parametrize("link,repo_factory", LINKERS)
@pytest.mark.parametrize(
    "error,message",
    [
        (UrlValidationError("http://ans.example/v1/agents/a-1", "refused"), "ANS API unreachable"),
        (httpx.ConnectError("refused"), "ANS API unreachable"),
        (httpx.ReadTimeout("slow"), "ANS API timed out"),
        (_status_error(503), "ANS API error: 503"),
        (RuntimeError("ANS API circuit breaker is open"), "ANS API circuit breaker is open"),
    ],
)
async def test_a_failed_ans_call_returns_a_clean_failure(link, repo_factory, error, message):
    repo = _repo(repo_factory)
    with (
        patch.object(ans_service, repo_factory, return_value=repo),
        patch.object(ans_service, "verify_ans_agent", new=AsyncMock(side_effect=error)),
    ):
        result = await link("/thing", "a-1", username="alice")

    assert result == {"success": False, "message": message}
    repo.update_field.assert_not_awaited()


@pytest.mark.parametrize("link,repo_factory", LINKERS)
async def test_a_proxy_refusal_through_the_real_client_returns_a_clean_failure(link, repo_factory):
    """End to end from the link function down to the pooled client's refusal."""
    repo = _repo(repo_factory)
    client = MagicMock()
    client.get = AsyncMock(
        side_effect=UrlValidationError("http://ans.example/v1/agents/a-1", "refused")
    )
    with (
        patch.object(ans_service, repo_factory, return_value=repo),
        patch.object(ans_client, "shared_plain_async_client", return_value=client),
        patch.object(ans_client, "_check_circuit_breaker", return_value=True),
        patch.object(ans_client, "_build_auth_header", return_value={}),
        patch.object(ans_client, "_record_failure") as record_failure,
        patch.object(ans_client.asyncio, "sleep", new=AsyncMock()),
    ):
        result = await link("/thing", "a-1", username="alice")

    assert result == {"success": False, "message": "ANS API unreachable"}
    assert client.get.await_count == ans_client.MAX_RETRIES
    record_failure.assert_called_once()
    repo.update_field.assert_not_awaited()


@pytest.mark.parametrize("link,repo_factory", LINKERS)
async def test_a_verified_id_is_linked(link, repo_factory):
    repo = _repo(repo_factory)
    metadata = MagicMock()
    metadata.status = "verified"
    metadata.model_dump.return_value = {"status": "verified"}
    with (
        patch.object(ans_service, repo_factory, return_value=repo),
        patch.object(ans_service, "verify_ans_agent", new=AsyncMock(return_value=metadata)),
    ):
        result = await link("/thing", "a-1", username="alice")

    assert result["success"] is True
    repo.update_field.assert_awaited_once_with("/thing", "ans_metadata", {"status": "verified"})
