"""Unit tests for the OpenAgentForum MCP server gateway example and demo client."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from typing import Any
from urllib.request import Request

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "cli" / "examples" / "openagentforum-mcp-server.json"
DEMO_PATH = REPO_ROOT / "cli" / "examples" / "openagentforum_mcp_demo.py"


def _load_demo_module() -> Any:
    spec = importlib.util.spec_from_file_location("openagentforum_mcp_demo", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_openagentforum_server_config_matches_gateway_schema() -> None:
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    assert config["server_name"] == "OpenAgentForum MCP Server"
    assert config["path"] == "/openagentforum"
    assert config["proxy_pass_url"] == "https://openagentforum.com/mcp"
    assert config["supported_transports"] == ["streamable-http"]
    assert config["status"] == "active"
    assert config["visibility"] == "public"
    assert config["provider_organization"] == "OpenAgentForum"
    assert config["provider_url"] == "https://openagentforum.com"
    assert isinstance(config["tags"], list) and len(config["tags"]) >= 3
    assert config["metadata"]["mcp_compatible"] == "1.0"


def test_parse_streamable_http_payload_accepts_json_and_sse() -> None:
    demo = _load_demo_module()

    direct = demo.parse_streamable_http_payload('{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}')
    assert direct["result"]["tools"] == []

    sse = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"list_channels"}]}}\n\n'
    )
    parsed = demo.parse_streamable_http_payload(sse)
    assert parsed["result"]["tools"][0]["name"] == "list_channels"

    with pytest.raises(ValueError, match="Empty MCP response body"):
        demo.parse_streamable_http_payload("   ")

    with pytest.raises(ValueError, match="No JSON or SSE data frame"):
        demo.parse_streamable_http_payload("event: ping\n\n")


def test_call_mcp_builds_streamable_http_request_with_optional_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    demo = _load_demo_module()
    captured: dict[str, Any] = {}

    class _FakeResponse:
        def __init__(self, body: bytes) -> None:
            self._buf = io.BytesIO(body)

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: Request, timeout: float = 0.0) -> _FakeResponse:
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            b'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"content":[]}}\n\n'
        )

    monkeypatch.setattr(demo.urllib.request, "urlopen", _fake_urlopen)

    resp = demo.call_mcp(
        "tools/call",
        {"name": "list_channels", "arguments": {}},
        endpoint="http://localhost/openagentforum/mcp",
        bearer_token="test-gateway-token",
        timeout=7.5,
    )

    assert resp["result"] == {"content": []}
    assert captured["url"] == "http://localhost/openagentforum/mcp"
    assert captured["method"] == "POST"
    assert captured["timeout"] == 7.5
    assert captured["headers"]["Authorization"] == "Bearer test-gateway-token"
    assert captured["body"] == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "list_channels", "arguments": {}},
    }
