"""Unit tests for the battle.training Streamable HTTP MCP example config and client."""

from __future__ import annotations

import importlib.util
import json
import pathlib
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "cli" / "examples" / "battle-training-mcp-server.json"
DEMO_PATH = REPO_ROOT / "cli" / "examples" / "battle_training_mcp_demo.py"


def _load_demo_module() -> Any:
    spec = importlib.util.spec_from_file_location("battle_training_mcp_demo", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_battle_training_server_config_schema() -> None:
    """Example 3P MCP server config matches MCP Gateway Registry expectations."""
    demo = _load_demo_module()
    cfg = demo.load_server_config(CONFIG_PATH)

    assert cfg["server_name"] == "battle.training Arena MCP Server"
    assert cfg["path"] == "/battle-training"
    assert cfg["proxy_pass_url"] == "https://api.battle.training/mcp"
    assert "streamable-http" in cfg["supported_transports"]
    assert cfg["status"] == "active"
    assert cfg["visibility"] == "public"
    assert isinstance(cfg["tags"], list) and len(cfg["tags"]) >= 3


def test_resolve_endpoint_url_gateway_and_direct() -> None:
    """Endpoint resolver formats both proxied gateway URLs and direct URLs."""
    demo = _load_demo_module()
    cfg = demo.load_server_config(CONFIG_PATH)

    assert (
        demo.resolve_endpoint_url(cfg, gateway_url="http://localhost:8000/")
        == "http://localhost:8000/battle-training/mcp"
    )
    assert (
        demo.resolve_endpoint_url(cfg, gateway_url="http://localhost:8000", direct=True)
        == "https://api.battle.training/mcp"
    )


def test_parse_mcp_response_handles_json_and_sse() -> None:
    """Parser handles both plain application/json and SSE data-frame responses."""
    demo = _load_demo_module()

    plain = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})
    assert demo.parse_mcp_response(plain)["result"]["ok"] is True

    sse = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"get_ladder"}]}}\n\n'
    )
    parsed = demo.parse_mcp_response(sse)
    assert parsed["result"]["tools"][0]["name"] == "get_ladder"


def test_run_demo_with_mock_transport_and_session_header() -> None:
    """Client propagates Mcp-Session-Id and Authorization headers across RPC calls."""
    demo = _load_demo_module()
    seen_calls: list[tuple[str, str, dict[str, str]]] = []

    def fake_transport(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> tuple[int, dict[str, str], str]:
        method = payload["method"]
        seen_calls.append((url, method, dict(headers)))
        if method == "initialize":
            return (
                200,
                {"mcp-session-id": "sess-123"},
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "result": {"protocolVersion": "2025-03-26"},
                    }
                ),
            )
        if method == "tools/list":
            sse_tools = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "result": {"tools": [{"name": "get_ladder"}, {"name": "get_rules"}]},
                }
            )
            return 200, {}, f"event: message\ndata: {sse_tools}\n\n"
        if method == "tools/call":
            return (
                200,
                {},
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": payload["id"],
                        "result": {"content": [{"type": "text", "text": "Season 3 Top 10"}]},
                    }
                ),
            )
        raise AssertionError(f"Unexpected method: {method}")

    result = demo.run_demo(
        config_path=CONFIG_PATH,
        gateway_url="http://localhost:8000",
        bearer_token="tok-abc",
        transport=fake_transport,
    )

    assert result["endpoint"] == "http://localhost:8000/battle-training/mcp"
    assert result["tool_count"] == 2
    assert result["tools"] == ["get_ladder", "get_rules"]
    assert result["ladder_preview"]["content"][0]["text"] == "Season 3 Top 10"
    assert seen_calls[0][2]["Authorization"] == "Bearer tok-abc"
    assert seen_calls[1][2]["Mcp-Session-Id"] == "sess-123"
    assert seen_calls[2][2]["Mcp-Session-Id"] == "sess-123"


def test_client_raises_on_http_error() -> None:
    """Non-2xx HTTP status surfaces a clear RuntimeError."""
    demo = _load_demo_module()

    def failing_transport(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> tuple[int, dict[str, str], str]:
        return 502, {}, "Bad Gateway"

    client = demo.StreamableHttpMcpClient("http://localhost:8000/mcp", transport=failing_transport)
    with pytest.raises(RuntimeError, match="MCP HTTP 502"):
        client.initialize()
