#!/usr/bin/env python3
"""Example Streamable HTTP MCP client for battle.training via MCP Gateway Registry.

Demonstrates how to load ``cli/examples/battle-training-mcp-server.json`` and
query the battle.training Arena MCP server either through a local MCP Gateway
proxy (``<gateway-url><path>/mcp``) or directly against ``proxy_pass_url``
using only the Python standard library.

Usage:
    # Query through a running MCP Gateway Registry proxy:
    uv run python cli/examples/battle_training_mcp_demo.py --gateway-url http://localhost:8000

    # Query the public battle.training Streamable HTTP MCP endpoint directly:
    uv run python cli/examples/battle_training_mcp_demo.py --direct
"""

from __future__ import annotations

import argparse
import http.client
import json
import pathlib
import sys
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

DEFAULT_CONFIG_PATH = pathlib.Path(__file__).resolve().parent / "battle-training-mcp-server.json"
MCP_PROTOCOL_VERSION = "2025-03-26"

TransportFn = Callable[
    [str, dict[str, Any], dict[str, str], float],
    tuple[int, dict[str, str], str],
]


def load_server_config(config_path: pathlib.Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the 3P MCP server registration JSON."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    required = ("server_name", "path", "proxy_pass_url", "supported_transports")
    missing = [key for key in required if not data.get(key)]
    if missing:
        raise ValueError(f"Server config missing required keys: {', '.join(missing)}")
    if "streamable-http" not in data["supported_transports"]:
        raise ValueError("Server config must support 'streamable-http' transport")
    return data


def resolve_endpoint_url(
    config: dict[str, Any],
    gateway_url: str | None = None,
    direct: bool = False,
) -> str:
    """Resolve the target Streamable HTTP MCP URL from config and CLI flags."""
    if direct or not gateway_url:
        return str(config["proxy_pass_url"])
    base = gateway_url.rstrip("/")
    mount_path = "/" + str(config["path"]).strip("/")
    return f"{base}{mount_path}/mcp"


def parse_mcp_response(body: str) -> dict[str, Any]:
    """Parse either a plain JSON-RPC body or an SSE ``data:`` event stream."""
    stripped = body.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        return json.loads(stripped)

    last_payload: dict[str, Any] = {}
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if not payload or payload == "[DONE]":
            continue
        parsed = json.loads(payload)
        if isinstance(parsed, dict):
            last_payload = parsed
    if not last_payload:
        raise ValueError("Unable to parse JSON-RPC payload from Streamable HTTP response")
    return last_payload


def http_post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], str]:
    """Send an HTTP(S) POST request with JSON payload using stdlib http.client."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported or invalid endpoint URL: {url}")

    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "mcp-gateway-registry-example/1.0",
        **headers,
    }
    try:
        conn.request("POST", path, body=body, headers=req_headers)
        resp = conn.getresponse()
        resp_body = resp.read().decode("utf-8", errors="replace")
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp_body
    finally:
        conn.close()


class StreamableHttpMcpClient:
    """Minimal Streamable HTTP JSON-RPC 2.0 client for MCP Gateway Registry examples."""

    def __init__(
        self,
        endpoint_url: str,
        bearer_token: str | None = None,
        timeout: float = 20.0,
        transport: TransportFn = http_post_json,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.bearer_token = bearer_token
        self.timeout = timeout
        self._transport = transport
        self.session_id: str | None = None
        self._req_id = 0

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a JSON-RPC 2.0 request and return the ``result`` object."""
        self._req_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params if params is not None else {},
        }
        status, resp_headers, resp_body = self._transport(
            self.endpoint_url, payload, self._headers(), self.timeout
        )
        if status >= 400:
            raise RuntimeError(f"MCP HTTP {status} on {method}: {resp_body[:240]}")
        if "mcp-session-id" in resp_headers:
            self.session_id = resp_headers["mcp-session-id"]

        data = parse_mcp_response(resp_body)
        if "error" in data:
            raise RuntimeError(f"MCP JSON-RPC error on {method}: {data['error']}")
        return data.get("result", data)

    def initialize(self) -> dict[str, Any]:
        """Perform the MCP ``initialize`` handshake."""
        return self.rpc(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "mcp-gateway-registry-demo", "version": "1.0.0"},
            },
        )

    def list_tools(self) -> list[dict[str, Any]]:
        """List all tools exposed by the remote or proxied MCP server."""
        result = self.rpc("tools/list")
        tools = result.get("tools", [])
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Invoke a named MCP tool with optional JSON arguments."""
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}})


def run_demo(
    config_path: pathlib.Path = DEFAULT_CONFIG_PATH,
    gateway_url: str | None = None,
    direct: bool = False,
    bearer_token: str | None = None,
    transport: TransportFn = http_post_json,
) -> dict[str, Any]:
    """Connect to battle.training MCP, enumerate tools, and fetch leaderboard summary."""
    config = load_server_config(config_path)
    endpoint = resolve_endpoint_url(config, gateway_url=gateway_url, direct=direct)
    client = StreamableHttpMcpClient(endpoint, bearer_token=bearer_token, transport=transport)

    init_info = client.initialize()
    tools = client.list_tools()
    tool_names = [t["name"] for t in tools if isinstance(t, dict) and "name" in t]

    ladder_preview: Any = None
    for candidate in ("get_ladder", "list_ladders", "get_rules"):
        if candidate in tool_names:
            ladder_preview = client.call_tool(candidate, {})
            break

    return {
        "server_name": config["server_name"],
        "endpoint": endpoint,
        "protocol_version": init_info.get("protocolVersion", MCP_PROTOCOL_VERSION),
        "tool_count": len(tool_names),
        "tools": tool_names,
        "ladder_preview": ladder_preview,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=(
            "Query battle.training Streamable HTTP MCP directly or via MCP Gateway Registry."
        )
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to battle-training-mcp-server.json",
    )
    parser.add_argument(
        "--gateway-url",
        default=None,
        help="Base URL of a running MCP Gateway Registry (e.g. http://localhost:8000)",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Connect directly to proxy_pass_url instead of a local gateway",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Bearer token when calling a protected MCP Gateway",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON summary")
    args = parser.parse_args(argv)

    summary = run_demo(
        config_path=args.config,
        gateway_url=args.gateway_url,
        direct=args.direct,
        bearer_token=args.token,
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"Server:   {summary['server_name']}")
        print(f"Endpoint: {summary['endpoint']}")
        print(f"Tools ({summary['tool_count']}): {', '.join(summary['tools'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
