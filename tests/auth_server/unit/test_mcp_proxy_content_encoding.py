"""Regression tests for MCP proxy Accept-Encoding and Content-Encoding handling (issue #2190)."""

from __future__ import annotations

import gzip
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.auth_server.unit.test_server import (
    _build_mock_upstream_response,
    _mcp_proxy_token_headers,
    _patch_httpx_async_client,
    _patch_scope_repo_allow_all,
)


@pytest.fixture(autouse=True)
def _stub_blocked_tools():
    with patch("auth_server.server._get_blocked_tools", new=AsyncMock(return_value=set())):
        yield


class TestForwardHeadersAcceptEncodingStrip:
    """_forward_headers must not relay caller Accept-Encoding onto the buffering MCP hop."""

    @pytest.mark.parametrize(
        ("header_name", "header_value"),
        [
            ("Accept-Encoding", "br"),
            ("Accept-Encoding", "gzip, deflate, br"),
            ("accept-encoding", "gzip, deflate, br, zstd"),
            ("ACCEPT-ENCODING", "identity"),
        ],
    )
    def test_strips_accept_encoding_case_insensitively(self, header_name: str, header_value: str):
        from auth_server.server import _forward_headers

        forwarded = _forward_headers(
            {
                header_name: header_value,
                "Accept": "application/json, text/event-stream",
                "Content-Type": "application/json",
                "Mcp-Session-Id": "sess-123",
            }
        )

        assert "accept-encoding" not in {k.lower() for k in forwarded}
        assert forwarded["Accept"] == "application/json, text/event-stream"
        assert forwarded["Content-Type"] == "application/json"
        assert forwarded["Mcp-Session-Id"] == "sess-123"


class TestUnsupportedContentEncodingsHelper:
    """Detect upstream Content-Encoding values that httpx cannot decode in this runtime."""

    def test_supported_and_empty_encodings_return_empty(self):
        from auth_server.server import _unsupported_content_encodings

        assert _unsupported_content_encodings(None) == []
        assert _unsupported_content_encodings("") == []
        assert _unsupported_content_encodings("identity") == []
        assert _unsupported_content_encodings("gzip") == []
        assert _unsupported_content_encodings("DEFLATE") == []
        assert _unsupported_content_encodings("gzip, deflate") == []
        assert _unsupported_content_encodings("identity, gzip") == []

    def test_unsupported_encodings_are_reported(self):
        from auth_server.server import _unsupported_content_encodings

        with patch(
            "auth_server.server._supported_httpx_content_encodings",
            return_value=frozenset({"identity", "gzip", "deflate"}),
        ):
            assert _unsupported_content_encodings("br") == ["br"]
            assert _unsupported_content_encodings("BR") == ["br"]
            assert _unsupported_content_encodings("gzip, br") == ["br"]
            assert _unsupported_content_encodings("br, zstd") == ["br", "zstd"]


class TestMcpProxyContentEncodingHandling:
    """End-to-end /mcp-proxy tests for issue #2190."""

    def test_proxy_does_not_forward_caller_accept_encoding_br(self):
        """A client sending Accept-Encoding: gzip, deflate, br must not force upstream to
        negotiate Brotli; _forward_headers drops Accept-Encoding so httpx advertises only
        encodings it can decode.
        """
        import auth_server.server as server_module

        upstream_resp = _build_mock_upstream_response(
            status_code=200,
            headers={"content-type": "application/json"},
            body=b'{"jsonrpc":"2.0","id":2,"result":{"tools":[]}}',
        )
        captured_headers: dict[str, str] = {}

        mock_client = MagicMock()

        def _capture_stream(_method, _url, **kwargs):
            captured_headers.update(kwargs.get("headers") or {})
            cm = MagicMock()
            cm.__aenter__ = AsyncMock(return_value=upstream_resp)
            cm.__aexit__ = AsyncMock(return_value=None)
            return cm

        mock_client.stream = MagicMock(side_effect=_capture_stream)

        with (
            patch(
                "registry.utils.url_guard.shared_guarded_async_client",
                return_value=mock_client,
            ),
            _patch_scope_repo_allow_all(),
            patch.object(server_module, "_read_mcp_filter_enabled", return_value=True),
            patch.object(
                server_module,
                "filter_tools_list_response",
                new=AsyncMock(return_value=[]),
            ),
        ):
            client = TestClient(server_module.app)
            response = client.post(
                "/mcp-proxy/office-docs",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers={
                    **_mcp_proxy_token_headers(),
                    "Accept-Encoding": "gzip, deflate, br",
                },
            )

        assert response.status_code == 200
        assert "accept-encoding" not in {k.lower() for k in captured_headers}
        assert response.json()["result"]["tools"] == []

    @pytest.mark.parametrize(
        ("status_code", "method", "filter_enabled"),
        [
            (200, "tools/list", True),
            (400, "tools/list", True),
            (400, "tools/call", False),
        ],
    )
    def test_proxy_fails_closed_502_when_upstream_sends_unsupported_brotli(
        self,
        status_code: int,
        method: str,
        filter_enabled: bool,
    ):
        """If an upstream ignores Accept-Encoding and still replies with Content-Encoding: br
        when httpx lacks a Brotli decoder, fail closed with 502 rather than returning raw
        compressed bytes without Content-Encoding or wrapping binary garbage in {"raw": ...}.
        """
        import auth_server.server as server_module

        # Raw non-UTF-8 bytes standing in for an undecoded Brotli payload.
        fake_brotli_bytes = b"\x8b\x1a\x80\xff\xfe\x00\x01\x02brotli-compressed"
        upstream_resp = _build_mock_upstream_response(
            status_code=status_code,
            headers={
                "content-type": "application/json",
                "content-encoding": "br",
            },
            body=fake_brotli_bytes,
        )

        payload = {"jsonrpc": "2.0", "id": 2, "method": method, "params": {}}
        if method == "tools/call":
            payload["params"] = {"name": "search", "arguments": {}}

        with (
            _patch_httpx_async_client(upstream_resp),
            _patch_scope_repo_allow_all(),
            patch.object(server_module, "_read_mcp_filter_enabled", return_value=filter_enabled),
            patch(
                "auth_server.server._supported_httpx_content_encodings",
                return_value=frozenset({"identity", "gzip", "deflate"}),
            ),
        ):
            client = TestClient(server_module.app)
            response = client.post(
                "/mcp-proxy/office-docs",
                json=payload,
                headers=_mcp_proxy_token_headers(),
            )

        assert response.status_code == 502
        assert "unsupported content encoding" in response.json()["detail"].lower()

    def test_proxy_allows_supported_gzip_content_encoding(self):
        """A supported upstream Content-Encoding (gzip) is decoded by httpx and returned as
        plain JSON without a stale Content-Encoding header.
        """
        import auth_server.server as server_module

        plain_body = b'{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"t1"}]}}'
        # Simulate httpx.Response whose headers report gzip while aiter_bytes() yields decoded bytes.
        assert gzip.decompress(gzip.compress(plain_body)) == plain_body
        upstream_resp = _build_mock_upstream_response(
            status_code=200,
            headers={
                "content-type": "application/json",
                "content-encoding": "gzip",
            },
            body=plain_body,
        )

        with (
            _patch_httpx_async_client(upstream_resp),
            _patch_scope_repo_allow_all(),
            patch.object(server_module, "_read_mcp_filter_enabled", return_value=True),
            patch.object(
                server_module,
                "filter_tools_list_response",
                new=AsyncMock(return_value=[{"name": "t1"}]),
            ),
        ):
            client = TestClient(server_module.app)
            response = client.post(
                "/mcp-proxy/office-docs",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                headers=_mcp_proxy_token_headers(),
            )

        assert response.status_code == 200
        assert "content-encoding" not in {k.lower() for k in response.headers}
        assert response.json()["result"]["tools"] == [{"name": "t1"}]
