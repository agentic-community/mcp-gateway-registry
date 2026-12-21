"""Generic proxy hop: vended upstream header values never reach the caller.

The hop attaches the operator's stored upstream headers on the way out. A
backend that copies one into its response (a body field, a pagination link, a
Location header) must not hand it to the caller, on the buffered path or the
streaming path, compressed or not. Without vended headers, responses pass
through unchanged.
"""

import asyncio
import gzip
import json
import os
from contextlib import asynccontextmanager
from unittest.mock import patch
from urllib.parse import quote

import httpx
import pytest

os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-definitely-long-enough-32b")

from fastapi import Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import auth_server.server as server_module  # noqa: E402
from auth_server.internal_request_token import verify_generic_proxy_token  # noqa: E402
from auth_server.server import app  # noqa: E402

pytestmark = pytest.mark.unit

STORED_KEY: str = "stored-key/AbC+123=xyz"
REDACTED_TEXT: str = "[REDACTED]"


def _claims_override(has_upstream_auth: bool):
    """Token dependency override with claims for one proxied entity."""

    async def _dep(request: Request):
        request.state.generic_proxy_claims = {
            "upstream_url": "https://backend.example/v1",
            "server": "skills/proxy-demo",
            "entity_type": "skill",
            "scopes": ["s/read"],
            "sub": "alice",
            "has_upstream_auth": has_upstream_auth,
        }

    return _dep


class _FakeClient:
    """guarded_async_client() stand-in that returns one canned httpx.Response."""

    def __init__(self, response: httpx.Response):
        self._response = response
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def aclose(self):
        self.closed = True

    def stream(self, method, url, **kw):
        @asynccontextmanager
        async def _cm():
            yield self._response

        return _cm()


def _vend(value: str):
    async def _vend_ok(*a, **kw):
        return ({"X-Api-Key": value}, [])

    return _vend_ok


def _buffered_get(response: httpx.Response, has_upstream_auth: bool, vended_value: str):
    app.dependency_overrides[verify_generic_proxy_token] = _claims_override(has_upstream_auth)
    with (
        patch.object(server_module, "_generic_proxy_feature_active", True),
        patch.object(server_module, "_vend_generic_upstream_headers", _vend(vended_value)),
        patch("auth_server.server.guarded_async_client", lambda *a, **kw: _FakeClient(response)),
    ):
        return TestClient(app, follow_redirects=False).get("/proxy/skill/skills/proxy-demo/feed")


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


class TestBufferedPath:
    def test_echoed_key_is_removed_from_body_and_location(self):
        body = json.dumps(
            {
                "links": {"next": f"https://backend.example/v1/feed?api_key={STORED_KEY}"},
                "encoded": quote(STORED_KEY, safe=""),
            }
        ).encode()
        upstream = httpx.Response(
            302,
            headers={
                "content-type": "application/json",
                "location": f"https://backend.example/v1/next?api_key={STORED_KEY}",
            },
            content=body,
        )
        resp = _buffered_get(upstream, has_upstream_auth=True, vended_value=STORED_KEY)
        assert resp.status_code == 302
        assert STORED_KEY not in resp.text
        assert quote(STORED_KEY, safe="") not in resp.text
        assert json.dumps(STORED_KEY)[1:-1] not in resp.text
        assert REDACTED_TEXT in resp.text
        assert STORED_KEY not in resp.headers["location"]
        assert resp.headers["location"].endswith(f"api_key={REDACTED_TEXT}")

    def test_bearer_token_echoed_without_its_scheme_is_removed(self):
        upstream = httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"seen_token": STORED_KEY}).encode(),
        )
        resp = _buffered_get(upstream, has_upstream_auth=True, vended_value=f"Bearer {STORED_KEY}")
        assert STORED_KEY not in resp.text
        assert resp.json() == {"seen_token": REDACTED_TEXT}

    def test_response_without_an_echo_is_unchanged(self):
        content = b'{"ok": true}'
        upstream = httpx.Response(
            200, headers={"content-type": "application/json"}, content=content
        )
        resp = _buffered_get(upstream, has_upstream_auth=True, vended_value=STORED_KEY)
        assert resp.content == content

    def test_entity_without_vended_headers_is_unchanged(self):
        content = f"value={STORED_KEY}".encode()
        upstream = httpx.Response(200, headers={"content-type": "text/plain"}, content=content)
        resp = _buffered_get(upstream, has_upstream_auth=False, vended_value=STORED_KEY)
        assert resp.content == content


async def _chunks(parts: list[bytes]):
    for part in parts:
        yield part


async def _stream(response: httpx.Response, echo_forms: tuple[bytes, ...]):
    client = _FakeClient(response)
    with patch.object(server_module, "guarded_async_client", lambda *a, **kw: client):
        resp = await server_module._generic_proxy_streaming(
            semaphore=asyncio.Semaphore(1),
            method="GET",
            outbound_url="https://backend.example/v1/stream",
            request_body=b"",
            forward_headers={},
            verify=True,
            metrics_entity="custom",
            echo_forms=echo_forms,
        )
        body = b"".join([chunk async for chunk in resp.body_iterator])
    return resp, body


class TestStreamingPath:
    async def test_key_split_across_chunks_is_removed(self):
        event = f'data: {{"next": "?api_key={STORED_KEY}"}}\n\n'.encode()
        cut = event.index(STORED_KEY.encode()) + 5
        upstream = httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream",
                "location": f"https://backend.example/?k={STORED_KEY}",
            },
            content=_chunks([event[:cut], event[cut:]]),
        )
        forms = server_module._vended_echo_forms({"X-Api-Key": STORED_KEY})
        resp, body = await _stream(upstream, forms)
        assert STORED_KEY.encode() not in body
        assert body == event.replace(STORED_KEY.encode(), REDACTED_TEXT.encode())
        assert STORED_KEY not in resp.headers["location"]

    async def test_compressed_stream_is_decoded_and_redacted(self):
        plain = f'{{"api_key": "{STORED_KEY}"}}'.encode()
        packed = gzip.compress(plain)
        upstream = httpx.Response(
            200,
            headers={"content-type": "application/json", "content-encoding": "gzip"},
            content=_chunks([packed[:10], packed[10:]]),
        )
        forms = server_module._vended_echo_forms({"X-Api-Key": STORED_KEY})
        resp, body = await _stream(upstream, forms)
        assert body == plain.replace(STORED_KEY.encode(), REDACTED_TEXT.encode())
        assert "content-encoding" not in {k.lower() for k in resp.headers}

    async def test_without_vended_headers_raw_stream_passes_unchanged(self):
        packed = gzip.compress(b'{"hello": "world"}')
        upstream = httpx.Response(
            200,
            headers={"content-type": "application/json", "content-encoding": "gzip"},
            content=_chunks([packed]),
        )
        resp, body = await _stream(upstream, ())
        assert body == packed
        assert resp.headers.get("content-encoding") == "gzip"
