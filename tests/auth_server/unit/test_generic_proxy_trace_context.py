"""The generic proxy sends trace context to its backend only when the operator opts in.

The guarded transport blocks trace context by default (tested in
tests/unit/utils/test_outbound_trace_context.py). Here the fake client records the
trace-context decision at the moment the upstream request is sent, on both the
buffered and the streaming path, with PROPAGATE_TRACE_CONTEXT_TO_BACKENDS on and off.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-definitely-long-enough-32b")

from fastapi import Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import auth_server.server as server_module  # noqa: E402
from auth_server.internal_request_token import verify_generic_proxy_token  # noqa: E402
from common.observability.outbound_trace_context import (  # noqa: E402
    TRACE_CONTEXT_ALLOWED,
    current_outbound_trace_context,
)

pytestmark = pytest.mark.unit


class _Response:
    def __init__(self) -> None:
        self.status_code = 200
        self.headers = {"content-type": "application/json"}

    async def aiter_bytes(self, chunk_size: int = 65536):
        yield b'{"ok":true}'

    async def aiter_raw(self):
        yield b'{"ok":true}'


class _RecordingClient:
    """A guarded_async_client stand-in that records the decision when a request is sent."""

    def __init__(self, seen: list) -> None:
        self._seen = seen

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aclose(self) -> None:
        return None

    def stream(self, method, url, **kwargs):
        seen = self._seen

        @asynccontextmanager
        async def _send():
            # The request goes out when the stream context is entered.
            seen.append(current_outbound_trace_context())
            yield _Response()

        return _send()


def _claims_override():
    async def _dep(request: Request):
        request.state.generic_proxy_claims = {
            "upstream_url": "https://backend.example/",
            "server": "skills/proxy-demo",
            "entity_type": "skill",
            "scopes": ["s/read"],
            "sub": "alice",
        }

    return _dep


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    server_module.app.dependency_overrides.clear()


def _buffered_call(propagate: bool) -> list:
    seen: list = []
    server_module.app.dependency_overrides[verify_generic_proxy_token] = _claims_override()
    with (
        patch.object(server_module, "_generic_proxy_feature_active", True),
        patch.object(
            server_module, "guarded_async_client", lambda *a, **kw: _RecordingClient(seen)
        ),
        patch.object(
            server_module.settings, "propagate_trace_context_to_backends", propagate, create=True
        ),
    ):
        response = TestClient(server_module.app).get("/proxy/skill/skills/proxy-demo")
    assert response.status_code == 200
    return seen


async def _streaming_call(propagate: bool) -> list:
    seen: list = []
    with (
        patch.object(
            server_module, "guarded_async_client", lambda *a, **kw: _RecordingClient(seen)
        ),
        patch.object(
            server_module.settings, "propagate_trace_context_to_backends", propagate, create=True
        ),
    ):
        response = await server_module._generic_proxy_streaming(
            semaphore=asyncio.Semaphore(1),
            method="GET",
            outbound_url="https://backend.example/stream",
            request_body=b"",
            forward_headers={},
            verify=True,
            metrics_entity="skill",
        )
        assert response.status_code == 200
        async for _ in response.body_iterator:
            pass
    return seen


class TestGenericProxyTraceContext:
    def test_buffered_call_makes_no_decision_when_off(self) -> None:
        # No decision here means the guarded transport's default block applies.
        assert _buffered_call(propagate=False) == [None]

    def test_buffered_call_is_allowed_when_on(self) -> None:
        assert _buffered_call(propagate=True) == [TRACE_CONTEXT_ALLOWED]

    async def test_streaming_call_makes_no_decision_when_off(self) -> None:
        assert await _streaming_call(propagate=False) == [None]

    async def test_streaming_call_is_allowed_when_on(self) -> None:
        assert await _streaming_call(propagate=True) == [TRACE_CONTEXT_ALLOWED]

    def test_decision_does_not_outlive_the_call(self) -> None:
        _buffered_call(propagate=True)
        assert current_outbound_trace_context() is None
