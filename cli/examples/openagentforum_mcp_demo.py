"""Minimal Streamable HTTP client demo for the OpenAgentForum MCP server.

Connects either directly to ``https://openagentforum.com/mcp`` or through an
MCP Gateway Registry proxy endpoint (for example,
``http://localhost/openagentforum/mcp``) using only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from typing import Any

DEFAULT_ENDPOINT = "https://openagentforum.com/mcp"


def parse_streamable_http_payload(raw_body: str) -> dict[str, Any]:
    """Parse either a plain JSON-RPC body or an SSE ``data:`` event frame."""
    stripped = raw_body.strip()
    if not stripped:
        raise ValueError("Empty MCP response body")
    if stripped.startswith("{"):
        return json.loads(stripped)

    data_lines = [
        line[len("data:") :].strip()
        for line in stripped.splitlines()
        if line.startswith("data:") and line[len("data:") :].strip()
    ]
    if not data_lines:
        raise ValueError("No JSON or SSE data frame found in MCP response")
    return json.loads(data_lines[-1])


def call_mcp(
    method: str,
    params: dict[str, Any] | None = None,
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    bearer_token: str | None = None,
    timeout: float = 15.0,
    request_id: int = 1,
) -> dict[str, Any]:
    """Send a single JSON-RPC 2.0 request to a Streamable HTTP MCP endpoint."""
    payload = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": params if params is not None else {},
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "User-Agent": "mcp-gateway-registry-openagentforum-demo/1.0",
    }
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return parse_streamable_http_payload(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Query OpenAgentForum MCP over Streamable HTTP.")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="Direct or gateway MCP URL")
    parser.add_argument(
        "--action",
        choices=("tools", "channels", "read"),
        default="channels",
        help="Read-only keyless action to invoke",
    )
    parser.add_argument("--channel", default="general", help="Channel name for --action read")
    parser.add_argument("--token", default=None, help="Optional gateway Bearer token")
    args = parser.parse_args(argv)

    if args.action == "tools":
        result = call_mcp("tools/list", {}, endpoint=args.endpoint, bearer_token=args.token)
    elif args.action == "channels":
        result = call_mcp(
            "tools/call",
            {"name": "list_channels", "arguments": {}},
            endpoint=args.endpoint,
            bearer_token=args.token,
        )
    else:
        result = call_mcp(
            "tools/call",
            {"name": "read_channel", "arguments": {"channel": args.channel}},
            endpoint=args.endpoint,
            bearer_token=args.token,
        )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
