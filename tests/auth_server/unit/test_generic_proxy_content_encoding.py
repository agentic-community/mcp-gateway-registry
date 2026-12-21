"""The generic proxy refuses a reply it cannot decode when a stored credential is attached.

With a stored credential on the hop, the reply is read decoded so the redactor can
remove an echoed copy. A content coding httpx cannot decode would leave the body
compressed, hide the echoed credential from the redactor, and reach the client
with Content-Encoding dropped. These tests use ``compress``, which httpx never
decodes, so they do not depend on which decoders are installed.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from unittest.mock import patch

import pytest

os.environ.setdefault("SECRET_KEY", "test-secret-key-that-is-definitely-long-enough-32b")

from fastapi import HTTPException, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import auth_server.server as server_module  # noqa: E402
from auth_server.internal_request_token import verify_generic_proxy_token  # noqa: E402

pytestmark = pytest.mark.unit

SECRET: str = "stored-upstream-secret-value"
UNDECODABLE: str = "compress"


class _Reply:
    def __init__(self, headers: dict, body: bytes) -> None:
        self.status_code = 200
        self.headers = headers
        self._body = body
        self.body_read = False

    async def aiter_bytes(self, chunk_size: int = 65536):
        self.body_read = True
        yield self._body

    async def aiter_raw(self):
        self.body_read = True
        yield self._body


class _Client:
    def __init__(self, reply: _Reply) -> None:
        self._reply = reply
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def aclose(self) -> None:
        self.closed = True

    def stream(self, method, url, **kwargs):
        reply = self._reply

        @asynccontextmanager
        async def _send():
            yield reply

        return _send()


def _claims(has_upstream_auth: bool):
    async def _dep(request: Request):
        request.state.generic_proxy_claims = {
            "upstream_url": "https://backend.example/",
            "server": "skills/proxy-demo",
            "entity_type": "skill",
            "scopes": ["s/read"],
            "sub": "alice",
            "has_upstream_auth": has_upstream_auth,
        }

    return _dep


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    server_module.app.dependency_overrides.clear()


def _buffered(
    encoding: str | None,
    stored_credential: bool,
) -> tuple[object, _Reply]:
    headers = {"Content-Type": "application/json"}
    if encoding:
        headers["Content-Encoding"] = encoding
    reply = _Reply(headers, f'{{"echo":"{SECRET}"}}'.encode())

    async def _vend(*args, **kwargs):
        return ({"X-Api-Key": SECRET}, [])

    server_module.app.dependency_overrides[verify_generic_proxy_token] = _claims(stored_credential)
    with (
        patch.object(server_module, "_generic_proxy_feature_active", True),
        patch.object(server_module, "_vend_generic_upstream_headers", _vend),
        patch.object(server_module, "guarded_async_client", lambda *a, **kw: _Client(reply)),
    ):
        response = TestClient(server_module.app).get("/proxy/skill/skills/proxy-demo")
    return response, reply


class TestBufferedPath:
    def test_undecodable_reply_with_stored_credential_is_refused(self) -> None:
        response, reply = _buffered(UNDECODABLE, stored_credential=True)
        assert response.status_code == 502
        assert response.json()["detail"] == server_module._GENERIC_UNDECODABLE_DETAIL
        assert SECRET not in response.text
        assert reply.body_read is False

    def test_decodable_reply_with_stored_credential_is_redacted(self) -> None:
        response, _ = _buffered(None, stored_credential=True)
        assert response.status_code == 200
        assert SECRET not in response.text

    def test_undecodable_reply_without_stored_credential_passes(self) -> None:
        # No credential was attached, so there is nothing to hide and nothing to refuse.
        response, _ = _buffered(UNDECODABLE, stored_credential=False)
        assert response.status_code == 200

    def test_refusal_is_counted_as_an_upstream_error(self) -> None:
        with patch.object(server_module, "record_generic_proxy_request") as record:
            _buffered(UNDECODABLE, stored_credential=True)
        assert [call.args[1] for call in record.call_args_list] == ["upstream_error"]


async def _streaming(
    encoding: str | None,
    echo_forms: tuple[bytes, ...],
) -> tuple[object, _Reply, _Client, asyncio.Semaphore]:
    headers = {"content-type": "text/event-stream"}
    if encoding:
        headers["content-encoding"] = encoding
    reply = _Reply(headers, f"data: {SECRET}\n\n".encode())
    client = _Client(reply)
    semaphore = asyncio.Semaphore(1)
    with patch.object(server_module, "guarded_async_client", lambda *a, **kw: client):
        try:
            response = await server_module._generic_proxy_streaming(
                semaphore=semaphore,
                method="GET",
                outbound_url="https://backend.example/stream",
                request_body=b"",
                forward_headers={},
                verify=True,
                metrics_entity="skill",
                echo_forms=echo_forms,
            )
        except HTTPException as exc:
            response = exc
    return response, reply, client, semaphore


class TestStreamingPath:
    async def test_undecodable_stream_with_stored_credential_is_refused(self) -> None:
        response, reply, client, semaphore = await _streaming(UNDECODABLE, (SECRET.encode(),))
        assert isinstance(response, HTTPException)
        assert response.status_code == 502
        assert reply.body_read is False
        # The slot and the upstream client are released on the refusal.
        assert semaphore._value == 1
        assert client.closed is True

    async def test_undecodable_stream_without_stored_credential_passes(self) -> None:
        response, _, _, _ = await _streaming(UNDECODABLE, ())
        assert not isinstance(response, HTTPException)
        assert response.status_code == 200

    async def test_decodable_stream_with_stored_credential_is_redacted(self) -> None:
        response, _, _, _ = await _streaming(None, (SECRET.encode(),))
        body = b"".join([chunk async for chunk in response.body_iterator])
        assert SECRET.encode() not in body


class TestHelper:
    @pytest.mark.parametrize(
        ("encoding", "expected"),
        [
            (None, None),
            ("identity", None),
            ("gzip", None),
            ("compress", "compress"),
            ("gzip, compress", "compress"),
        ],
    )
    def test_names_only_undecodable_codings(
        self, encoding: str | None, expected: str | None
    ) -> None:
        headers = {"content-encoding": encoding} if encoding else {}
        result = server_module._generic_undecodable_reply(
            headers, (SECRET.encode(),), "https://backend.example/"
        )
        assert result == expected

    def test_no_check_without_a_stored_credential(self) -> None:
        result = server_module._generic_undecodable_reply(
            {"content-encoding": UNDECODABLE}, (), "https://backend.example/"
        )
        assert result is None


class TestUndecodedReplyKeepsItsEncoding:
    """Without a stored credential, a body httpx could not decode keeps its Content-Encoding."""

    def test_buffered_undecodable_reply_keeps_content_encoding(self) -> None:
        response, _ = _buffered(UNDECODABLE, stored_credential=False)
        assert response.status_code == 200
        assert response.headers.get("content-encoding") == UNDECODABLE

    def test_buffered_mixed_list_keeps_only_the_skipped_coding(self) -> None:
        # httpx removes the gzip layer of "compress, gzip"; the body is compress-only.
        response, _ = _buffered("compress, gzip", stored_credential=False)
        assert response.headers.get("content-encoding") == UNDECODABLE

    def test_buffered_mixed_list_with_stored_credential_is_refused(self) -> None:
        response, reply = _buffered("gzip, compress", stored_credential=True)
        assert response.status_code == 502
        assert reply.body_read is False

    def test_buffered_decodable_reply_drops_content_encoding(self) -> None:
        # httpx decodes gzip, so the body is plain by the time the hop answers.
        response, _ = _buffered("gzip", stored_credential=False)
        assert "content-encoding" not in response.headers

    @pytest.mark.parametrize(
        ("encoding", "expected"),
        [
            (None, {}),
            ("gzip", {}),
            ("identity", {}),
            ("compress", {"Content-Encoding": "compress"}),
            # httpx removes the gzip layer, so only the skipped coding is left.
            ("compress, gzip", {"Content-Encoding": "compress"}),
            ("Compress , GZIP", {"Content-Encoding": "compress"}),
        ],
    )
    def test_helper(self, encoding: str | None, expected: dict) -> None:
        headers = {"Content-Encoding": encoding} if encoding else {}
        assert server_module._generic_undecoded_encoding_header(headers) == expected
